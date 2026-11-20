import random

import pytest
import yaml

import cost_model
from cost_model import FORMS, CostModel, load_cost_model
from policies.base import Req, make_state


def legacy_prefill_ms(n, c):  # frozen verbatim copy of the old router.py (lines 64-68)
    m = n - c          # 要重新算的 token 数：n 减 c
    floor = 28 + 0.0018 * n      # 下限：28 + 0.0018 × n
    compute = 5 + 0.067 * m + 0.0000036 * (m * c + m*m / 2)    # 计算量：5 + 0.067 × m + 0.0000036 × (m × c + m² / 2)
    return max(floor, compute)       # floor 和 compute 取较大的，用 max()


def _grid():
    ns = [1, 16, 100, 256, 512, 768, 1024, 2048, 2304, 4096, 8192, 8448, 16384, 16640, 32768]
    for n in ns:
        for c in {0, 1, 16, n // 2, n - 256, n - 16, n - 1, n}:
            if 0 <= c <= n:
                yield n, c
    rng = random.Random(0)
    for _ in range(10000):
        n = rng.randint(1, 40000)
        yield n, rng.randint(0, n)


def test_v0_bitwise_equals_legacy():
    cm = load_cost_model("configs/cost_model_v0.yaml")
    for n, c in _grid():
        ref = legacy_prefill_ms(n, c)
        assert cm.prefill_ms(n, c) == ref
        for conc in (1, 7):
            assert cm.prefill_ms(n, c, conc) == ref


@pytest.mark.parametrize("n,c,expected", [
    (1024, 0, 75.49543680000001), (8192, 0, 674.6599552), (16384, 0, 1585.9118208),
    (8448, 0, 699.4796672000001), (8448, 8192, 43.2064), (8192, 8176, 42.745599999999996),
    (768, 512, 29.3824), (16640, 16384, 57.952)])
def test_v0_golden_values(n, c, expected):
    assert load_cost_model().prefill_ms(n, c) == expected


def test_v0_yaml_literal():
    with open(cost_model._resolve("configs/cost_model_v0.yaml")) as f:
        coef = yaml.safe_load(f)["coef"]
    assert coef == {"floor_base": 28, "floor_per_tok": 0.0018, "compute_base": 5,
                    "per_new_tok": 0.067, "attn": 0.0000036}


def _write(tmp_path, text):
    p = tmp_path / "cm.yaml"
    p.write_text(text)
    return str(p)


GOOD_COEF = "coef: {floor_base: 28, floor_per_tok: 0.0018, compute_base: 5, per_new_tok: 0.067, attn: 0.0000036}\n"


def test_loader_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_cost_model(str(tmp_path / "nope.yaml"))
    with pytest.raises(ValueError):
        load_cost_model(_write(tmp_path, "form: nope\n" + GOOD_COEF))
    with pytest.raises(ValueError):
        load_cost_model(_write(tmp_path, "form: piecewise_max_v1\ncoef: {floor_base: 28}\n"))
    with pytest.raises(ValueError):
        load_cost_model(_write(tmp_path, "form: piecewise_max_v1\n"
                               + GOOD_COEF.replace("attn: 0.0000036", "attn: '3.6e-6'")))
    assert load_cost_model(_write(tmp_path, "form: piecewise_max_v1\n" + GOOD_COEF)).prefill_ms(8192, 0) == 674.6599552


def test_new_form_plugs_in(tmp_path):
    class ConcLinear(CostModel):
        REQUIRED = ("base", "conc_slope")

        def prefill_ms(self, n, c, conc=0):
            return self.coef["base"] + self.coef["conc_slope"] * conc

    FORMS["test_conc_linear"] = ConcLinear
    try:
        cm = load_cost_model(_write(tmp_path, "form: test_conc_linear\ncoef: {base: 10, conc_slope: 5}\n"))
        st = make_state(2, cm)
        r = Req("a", "D", 100, 50, "x" * 100)
        assert st.est(r, 0) == 10
        st.dispatch(Req("b", "E", 100, 50, "y" * 100), 0)
        assert st.est(r, 0) == st.pending_ms[0] + 15
    finally:
        del FORMS["test_conc_linear"]


def test_q1_queue_term_and_state(tmp_path):
    v1 = load_cost_model("configs/cost_model_indus_v1.yaml")
    q1 = load_cost_model("configs/cost_model_indus_q1.yaml")
    assert q1.form == "piecewise_max_q1"
    for n, c in [(768, 512), (8448, 8192), (8448, 0), (16640, 0)]:
        assert q1.prefill_ms(n, c) == v1.prefill_ms(n, c)      # own prefill unchanged
    assert v1.queue_ms(123.0, 999, 3) == 123.0                    # default = FIFO pending_ms
    assert q1.queue_ms(123.0, 0, 0) == 0.0
    a, b = q1.coef["q_per_new_tok"], q1.coef["q_per_req"]
    assert q1.queue_ms(123.0, 1000, 2) == pytest.approx(a * 1000 + b * 2)

    st = make_state(2, q1)
    r = Req("a", "D", 8448, 8192, "x" * 8448)
    assert st.est(r, 0) == q1.prefill_ms(8448, 0)                 # empty worker: no queue
    t = st.dispatch(Req("b", "E", 8448, 8192, "y" * 8448), 0)    # cold: 8448 new tokens queued
    want = a * 8448 + b * 1 + q1.prefill_ms(8448, st.matched(r, 0), 1)
    assert st.est(r, 0) == pytest.approx(want)
    assert st.est_vec(r)[0] == pytest.approx(want)
    st.first_token(t)
    assert st.est(r, 0) == q1.prefill_ms(8448, st.matched(r, 0), 1)


def test_q1_missing_queue_coef_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_cost_model(_write(tmp_path, "form: piecewise_max_q1\n" + GOOD_COEF))
