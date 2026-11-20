"""Plan 03 task H: P9 `ours_replicate` — W estimator, cost terms, decision rule, P9 == P7 at theta 0."""
import dataclasses
import json
import math
import random

import pytest

from policies import replication_core as rc

A7_P1 = dict(A=126, B=60, C=36, D=27, E=12, F=9)


def cfg(**kw):
    base = dict(n_workers=3, period_s=30.0, q_cap=4.0, prefill_ms=rc.v0_prefill_ms)
    base.update(kw)
    return rc.PlannerConfig(**base)


def stats_for(counts, c, prefix=8192, q_len=256, prefix_of=None):
    pre = {k: (prefix_of[k] if prefix_of else prefix) for k in counts}
    sum_n = {k: v * (pre[k] + q_len) for k, v in counts.items()}
    return rc.build_stats(counts, sum_n, pre, c.period_s, c)


def by_key(stats):
    return {s.key: s for s in stats}


P8_TABLE = {"A": [0], "B": [1], "C": [2], "D": [2], "E": [1], "F": [2]}
P7_TABLE = {"A": [0, 1], "B": [2], "C": [2], "D": [0], "E": [1], "F": [1]}


def test_wq_values():
    c = cfg()
    st = by_key(stats_for(A7_P1, c))
    na = rc.NonAdmitted()
    assert rc.worker_wq(P8_TABLE, st, na, c) == pytest.approx([4.789, 2.499, 2.499], abs=1e-3)
    assert rc.worker_wq(P7_TABLE, st, na, c) == pytest.approx([3.217, 2.973, 3.466], abs=1e-3)


@pytest.mark.parametrize("k", [1, 2])
@pytest.mark.parametrize("x", [0.05, 0.2, 0.5, 0.8])
def test_isolated_closed_form(k, x):
    c = cfg(n_workers=4, rho_max=0.999)
    s_ms = rc.v0_prefill_ms(8448, 8192)
    lam = x / (s_ms / 1000)
    st = {"b": rc.make_stat("b", lam, 8192, 8448, c)}
    na = rc.NonAdmitted()
    t0 = {"b": list(range(k))}
    t1 = {"b": list(range(k + 1))}
    if x >= k:
        pytest.skip("unstable")
    W0 = rc.key_wait(t0, rc.worker_wq(t0, st, na, c), "b")
    W1 = rc.key_wait(t1, rc.worker_wq(t1, st, na, c), "b")
    lhs = lam * c.period_s * (W0 - W1)
    closed = 1000 * c.period_s * x * x / (2 * (k - x) * (k + 1 - x))   # plan's form is in s
    assert lhs == pytest.approx(closed, rel=1e-9)


def test_wq_overload_branch():
    c = cfg(rho_max=0.95)
    s = 0.0432064
    vals = []
    for i in range(31):
        rho = 0.90 + 0.01 * i
        vals.append(rc.wq_from(rho, rho * s, c))
    assert all(b > a for a, b in zip(vals, vals[1:]))
    lo = rc.wq_from(0.95 - 1e-12, 0.95 * s, c)
    hi = rc.wq_from(0.95, 0.95 * s, c)
    assert lo == pytest.approx(hi, rel=1e-6)
    # C4 example 3: q_cap = 20, λ = 24, k = 1 -> fluid branch, W^1 = 1752.3 ms
    c3 = cfg(q_cap=20.0)
    st = {"b": rc.make_stat("b", 24.0, 8192, 8448, c3)}
    W1 = rc.worker_wq({"b": [0]}, st, rc.NonAdmitted(), c3)[0]
    assert W1 == pytest.approx(1752.3, abs=0.5)
    W2 = rc.key_wait({"b": [0, 1]}, rc.worker_wq({"b": [0, 1]}, st, rc.NonAdmitted(), c3), "b")
    assert W2 == pytest.approx(23.3, abs=0.1)


def _iso_decision(prefix, theta):
    c = cfg(theta=theta)
    st = [rc.make_stat("W", 4.8, prefix, prefix + 256, c)]
    p = rc.plan_period(st, {}, {}, c, rc.decide_k_ours)
    assert len(p.decisions) == 1
    return p, p.decisions[0]


def test_example_isolated():
    p, d = _iso_decision(8192, 1.0)
    assert d["W_before_ms"] == pytest.approx(5.653, abs=1e-3)
    assert d["W_after_ms"] == pytest.approx(2.499, abs=1e-3)
    assert d["lhs_ms"] == pytest.approx(454.1, abs=0.1)
    assert d["rhs_ms"] == pytest.approx(674.7, abs=0.1)
    assert not d["accept"] and d["reason"] == "cost_ge_benefit" and p.k["W"] == 1
    p, d = _iso_decision(8192, 0.5)
    assert d["rhs_ms"] == pytest.approx(337.3, abs=0.1) and d["accept"] and p.k["W"] == 2
    p, d = _iso_decision(512, 1.0)
    assert d["lhs_ms"] == pytest.approx(186.9, abs=0.1)
    assert d["rhs_ms"] == pytest.approx(39.8, abs=0.1)
    assert d["accept"] and d["reason"] == "benefit_gt_cost"


@pytest.mark.parametrize("prefix,lhs,lhs_sys,accept,table", [
    (8192, 213.5, 91.3, False, P8_TABLE),
    (512, 88.2, 36.3, True, P7_TABLE),
])
def test_example_shared(prefix, lhs, lhs_sys, accept, table):
    c = cfg()
    p = rc.plan_period(stats_for(A7_P1, c, prefix=prefix), {}, {}, c, rc.decide_k_ours)
    (d,) = p.decisions
    assert d["key"] == "A" and d["T_before"] == [0] and d["T_after"] == [0, 1]
    assert d["lhs_ms"] == pytest.approx(lhs, abs=0.1)
    assert d["lhs_system_ms"] == pytest.approx(lhs_sys, abs=0.1)
    assert d["accept"] is accept
    assert p.table == table
    if prefix == 8192:
        c5 = cfg(theta=0.5)
        p5 = rc.plan_period(stats_for(A7_P1, c5), {}, {}, c5, rc.decide_k_ours)
        assert p5.decisions[0]["rhs_ms"] == pytest.approx(337.3, abs=0.1)
        assert not p5.decisions[0]["accept"]


def _run_periods(c, seq, decide):
    home, table, out = {}, {}, []
    for counts, pre in seq:
        st = stats_for(counts, c, prefix_of=pre)
        p = rc.plan_period(st, home, table, c, decide)
        rc.adopt(home, p)
        table = p.table
        out.append((p.table, p.k, p.added, p.dropped))
    return out


@pytest.mark.parametrize("R", [2, 3])
def test_degenerate_equals_p7(R):
    """Contract §3: with zero cold-start cost (theta = 0) P9 reproduces P7 exactly."""
    rng = random.Random(1234 + R)
    lens = [512, 2048, 8192, 16384]
    n_k3 = 0
    for trial in range(50):
        mixed = trial % 2 == 1
        nkeys = rng.randint(2, 12)
        pre = {f"k{i}": (rng.choice(lens) if mixed else 8192) for i in range(nkeys)}
        seq = []
        for _ in range(6):
            counts = {k: rng.randint(0, 120) for k in pre}
            if rng.random() < 0.5:
                counts["k0"] = rng.randint(200, 450)     # k_target up to 3
            seq.append((counts, pre))
        budget = rng.choice([1.0, None])
        c7 = cfg(n_workers=R, admit_budget=budget)
        c9 = dataclasses.replace(c7, theta=0.0)
        r7 = _run_periods(c7, seq, rc.decide_k_p7)
        r9 = _run_periods(c9, seq, rc.decide_k_ours)
        assert r7 == r9
        n_k3 += sum(1 for t, k, _, _ in r7 if max(k.values(), default=0) == 3)
    if R == 3:
        assert n_k3 > 0


def test_nonpositive_benefit():
    # b alone on w0 at ρ = 0.5; the only free worker w1 already has other load at ρ = 0.6.
    c = cfg(n_workers=2, q_cap=1.0)
    s_ms = rc.v0_prefill_ms(8448, 8192)
    lam_b = 0.5 / (s_ms / 1000)
    lam_o = 0.6 / (s_ms / 1000)
    st = [rc.make_stat("b", lam_b, 8192, 8448, c, count=1000),
          rc.make_stat("o", lam_o, 8192, 8448, c, count=999)]
    home = {"b": [0], "o": [1]}
    sb = {s.key: s for s in st}
    adm = ["o", "b"]
    kt = {"b": 2, "o": 1}
    w = rc.lpt_weights(sb, adm, c)
    k, dec = rc.decide_k_ours(adm, kt, w, home, sb, c)
    assert k["b"] == 1 and len(dec) == 1
    d = dec[0]
    assert d["W_before_ms"] == pytest.approx(21.6, abs=0.1)
    assert d["W_after_ms"] == pytest.approx(64.8, abs=0.2)
    assert not d["accept"] and d["reason"] == "nonpositive_benefit"
    c0 = dataclasses.replace(c, theta=0.0)
    k0, dec0 = rc.decide_k_ours(adm, kt, w, home, sb, c0)
    assert k0["b"] == 2 and dec0[0]["accept"] and dec0[0]["reason"] == "zero_cost"


def test_existing_replica_not_retested():
    c = cfg()
    st = [rc.make_stat("W", 4.8, 8192, 8448, c)]
    p = rc.plan_period(st, {"W": [2, 0]}, {"W": [2, 0]}, c, rc.decide_k_ours)
    assert p.decisions == [] and p.k["W"] == 2 and p.table["W"] == [2, 0]


def test_stop_after_first_reject():
    c = cfg(q_cap=1.0)
    st = [rc.make_stat("W", 2.5, 8192, 8448, c)]           # u = 2.5 -> k_target 3, LHS(1->2) ~ 104 ms
    p = rc.plan_period(st, {}, {}, c, rc.decide_k_ours)
    assert p.k_target["W"] == 3
    assert len(p.decisions) == 1 and p.k["W"] == 1


def test_cold_cost_modes():
    s = rc.make_stat("x", 1.0, 8192, 8448, cfg())
    assert rc.cold_cost_ms(s, cfg()) == pytest.approx(674.66, abs=0.01)
    assert rc.cold_cost_ms(s, cfg(cold_cost_mode="marginal")) == pytest.approx(656.27, abs=0.01)


def test_che_closed_form():
    tau = rc.che_tau([(1000, 1.0)] * 4, 0.0, 2000)
    assert tau == pytest.approx(math.log(2), rel=1e-9)
    assert math.exp(-1.0 * tau) == pytest.approx(0.5, rel=1e-9)


def test_che_fits():
    c = cfg(kv_capacity_tokens=100000, junk=False)
    st = {k: rc.make_stat(k, 1.0, 8192, 8448, c) for k in ("a", "b", "c")}
    t0 = {"a": [0], "b": [1], "c": [2]}
    t1 = {"a": [0, 1], "b": [1], "c": [2]}
    na = rc.NonAdmitted()
    d0, taus = rc.displacement_D(t0, st, na, c)
    assert d0 == 0 and all(math.isinf(t) for t in taus)
    d1, _ = rc.displacement_D(t1, st, na, c)
    assert max(0.0, d1 - d0) == 0


def _disp_case(counts):
    c = cfg(kv_capacity_tokens=170000)
    st = {"W": rc.make_stat("W", 4.2, 8192, 8448, c)}
    t0 = {"W": [0]}
    i = 0
    for w, n in enumerate(counts):
        for _ in range(n):
            k = f"t{i}"
            i += 1
            st[k] = rc.make_stat(k, 0.16, 8192, 8448, c)
            t0[k] = [w]
    t1 = dict(t0, W=[0, 1])
    na = rc.NonAdmitted()
    return rc.displacement_D(t0, st, na, c), rc.displacement_D(t1, st, na, c)


def test_displacement_reference():
    (d0, ta0), (d1, ta1) = _disp_case((5, 12, 12))
    assert ta0 == pytest.approx([94, 146, 146], abs=1)
    assert ta1 == pytest.approx([163, 62, 146], abs=1)
    assert d0 == pytest.approx(0.0, abs=0.05)
    assert d1 - d0 == pytest.approx(1.9, abs=0.05)
    (d0, ta0), (d1, ta1) = _disp_case((17, 21, 21))
    assert ta0 == pytest.approx([17.5, 15.2, 15.2], abs=0.1)
    assert ta1 == pytest.approx([21.7, 11.7, 15.2], abs=0.1)
    assert d0 == pytest.approx(14874, rel=0.01)
    assert d1 == pytest.approx(17669, rel=0.01)
    assert d1 - d0 == pytest.approx(2795, rel=0.01)


def test_cost_term_switch():
    seen = {}
    for term in ("cold", "displacement", "cold+displacement"):
        c = cfg(cost_term=term, kv_capacity_tokens=170000)
        p = rc.plan_period(stats_for(A7_P1, c), {}, {}, c, rc.decide_k_ours)
        d = p.decisions[0]
        assert d["cost_term"] == term
        seen[term] = (d["cost_ms"], d["cold_ms"], d["disp_ms"])
    cold, disp = seen["cold"][1], seen["cold"][2]
    assert seen["cold"][0] == pytest.approx(cold)
    assert seen["displacement"][0] == pytest.approx(disp)
    assert seen["cold+displacement"][0] == pytest.approx(cold + disp)
    with pytest.raises(ValueError):
        cfg(cost_term="displacement")


def test_decision_log_both_sides():
    for theta in (0.0, 0.5, 1.0):
        for prefix in (512, 8192):
            c = cfg(theta=theta)
            p = rc.plan_period(stats_for(A7_P1, c, prefix=prefix), {}, {}, c, rc.decide_k_ours)
            assert p.decisions
            for d in p.decisions:
                for f in ("lhs_ms", "rhs_ms", "W_before_ms", "W_after_ms", "accept",
                          "lhs_system_ms", "cold_ms", "cost_ms", "theta", "reason"):
                    assert f in d
                assert d["rhs_ms"] == pytest.approx(theta * d["cost_ms"], abs=1e-5)
                json.dumps(d)
