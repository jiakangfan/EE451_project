"""Plan 03 task H: pure planning functions (policies/replication_core.py). No GPU, no HTTP."""
import dataclasses
import random

import pytest

from policies import replication_core as rc

A7_P1 = dict(A=126, B=60, C=36, D=27, E=12, F=9)
A7_P2 = dict(A=96, B=126, C=36, D=27, E=0, F=9, G=12)


def cfg(**kw):
    base = dict(n_workers=3, period_s=30.0, q_cap=4.0, prefill_ms=rc.v0_prefill_ms)
    base.update(kw)
    return rc.PlannerConfig(**base)


def stats_for(counts, c, prefix=8192, q_len=256, elapsed=30.0, prefix_of=None):
    pre = {k: (prefix_of[k] if prefix_of else prefix) for k in counts}
    sum_n = {k: v * (pre[k] + q_len) for k, v in counts.items()}
    return rc.build_stats(counts, sum_n, pre, elapsed, c)


def test_k_target():
    c = cfg()
    us = [0.2, 1.0, 1.0000000001, 1.05, 2.0, 2.3, 7]
    assert [rc.k_target_u(u, c) for u in us] == [1, 1, 1, 2, 2, 3, 3]
    assert [rc.k_target_u(u, cfg(k_max=1)) for u in us] == [1] * 7
    assert [rc.k_target_u(u, cfg(n_workers=2)) for u in us] == [1, 1, 1, 2, 2, 2, 2]


def test_admit_all():
    c = cfg()
    adm, na = rc.admit(stats_for(A7_P1, c), c)
    assert adm == list("ABCDEF") and na == []


def test_admit_budget():
    c = cfg(admit_budget=0.6)
    adm, na = rc.admit(stats_for(A7_P1, c), c)
    assert adm == ["A", "B"]
    assert na == ["C", "D", "E", "F"]


def test_admit_unlimited_and_max_keys():
    c = cfg(admit_budget=None)
    big = {f"k{i}": 300 for i in range(5)}          # Σu = 12.5 > 3
    adm, _ = rc.admit(stats_for(big, c), c)
    assert len(adm) == 5
    c2 = cfg(admit_max_keys=2)
    adm, na = rc.admit(stats_for(A7_P1, c2), c2)
    assert adm == ["A", "B"] and na == ["C", "D", "E", "F"]


def test_admit_first_always():
    c = cfg(admit_budget=1.0)
    st = stats_for({"W": 600}, c)                    # λ = 20, u = 5
    p = rc.plan_period(st, {}, {}, c)
    assert p.admitted == ["W"] and p.k["W"] == 3 and sorted(p.table["W"]) == [0, 1, 2]


@pytest.mark.parametrize("weight", ["lambda", "lambda_s", "u"])
def test_p7_table_period1(weight):
    c = cfg(lpt_weight=weight)
    p = rc.plan_period(stats_for(A7_P1, c), {}, {}, c)
    assert p.table == {"A": [0, 1], "B": [2], "C": [2], "D": [0], "E": [1], "F": [1]}
    assert p.k_target == {"A": 2, "B": 1, "C": 1, "D": 1, "E": 1, "F": 1}
    s_hot = rc.v0_prefill_ms(8448, 8192)
    assert s_hot == pytest.approx(43.2064)
    scale = {"lambda": 1.0, "lambda_s": s_hot, "u": 1 / 4.0}[weight]
    assert p.load == pytest.approx([3.0 * scale, 2.8 * scale, 3.2 * scale], rel=1e-9)
    assert all(a["kind"] == ("replica" if (a["key"] == "A" and a["worker"] == 1) else "primary")
               for a in p.added)


def test_p8_table_period1():
    c = cfg(k_max=1)
    p = rc.plan_period(stats_for(A7_P1, c), {}, {}, c)
    assert p.table == {"A": [0], "B": [1], "C": [2], "D": [2], "E": [1], "F": [2]}


def _period1_home(c):
    p1 = rc.plan_period(stats_for(A7_P1, c), {}, {}, c)
    home = {}
    rc.adopt(home, p1)
    return p1, home


def test_sticky_period2():
    c = cfg(lpt_weight="lambda")
    p1, home = _period1_home(c)
    p2 = rc.plan_period(stats_for(A7_P2, c), home, p1.table, c)
    assert p2.admitted == ["B", "A", "C", "D", "G", "F"]
    assert p2.table == {"B": [2, 1], "A": [0], "C": [2], "D": [0], "G": [1], "F": [1]}
    assert p2.load == pytest.approx([4.1, 2.8, 3.3])
    assert p2.added == [{"key": "B", "worker": 1, "kind": "replica"},
                        {"key": "G", "worker": 1, "kind": "primary"}]
    assert p2.dropped == [{"key": "A", "worker": 1, "reason": "shrink"},
                          {"key": "E", "worker": 1, "reason": "deadmit"}]
    rc.adopt(home, p2)
    assert home["E"] == [1]


def test_nonsticky_period2():
    c = cfg(lpt_weight="lambda")
    p1, home = _period1_home(c)
    c2 = dataclasses.replace(c, sticky=False)
    p2 = rc.plan_period(stats_for(A7_P2, c2), home, p1.table, c2)
    assert p2.table == {"B": [1, 2], "A": [0], "C": [1], "D": [2], "G": [2], "F": [0]}


def _random_counts(rng, nkeys=None):
    nkeys = nkeys or rng.randint(1, 15)
    return {f"k{i}": rng.randint(0, 400) for i in range(nkeys)}


def test_replica_distinct_workers():
    rng = random.Random(1)
    for _ in range(200):
        R = rng.choice([1, 2, 3, 4])
        c = cfg(n_workers=R, admit_budget=rng.choice([None, 1.0, 0.5]))
        counts = _random_counts(rng)
        home = {k: rng.sample(range(R), rng.randint(0, R)) for k in counts if rng.random() < 0.3}
        p = rc.plan_period(stats_for(counts, c), home, {}, c)
        for b, ws in p.table.items():
            assert len(ws) == len(set(ws)) == p.k[b] <= R
            assert all(0 <= w < R for w in ws)


def test_deterministic():
    rng = random.Random(7)
    c = cfg()
    for _ in range(20):
        counts = _random_counts(rng)
        items = list(counts.items())
        rng.shuffle(items)
        shuffled = dict(items)
        p1 = rc.plan_period(stats_for(counts, c), {}, {}, c)
        p2 = rc.plan_period(stats_for(shuffled, c), {}, {}, c)
        assert p1.table == p2.table and p1.admitted == p2.admitted and p1.load == p2.load


def test_q_cap_by_len():
    c = cfg(q_cap_by_len={"512": 10.0, "8192": 4.0, 16384: 2.0})
    pre = {"a": 512, "b": 8192, "c": 16384, "d": 6000, "e": 600}
    counts = {k: 60 for k in pre}                    # λ = 2
    st = {s.key: s for s in stats_for(counts, c, prefix_of=pre)}
    assert st["a"].u == pytest.approx(0.2)
    assert st["b"].u == pytest.approx(0.5)
    assert st["c"].u == pytest.approx(1.0)
    assert st["d"].u == pytest.approx(0.5)           # nearest in log space is 8192
    assert st["e"].u == pytest.approx(0.2)           # nearest in log space is 512
    assert rc.q_cap_for(8192, cfg()) == 4.0          # no table -> scalar


def test_rate_uses_elapsed_and_prefix_fallback():
    c = cfg()
    st = rc.build_stats({"x": 60}, {"x": 60 * 1000}, {"x": 0}, 20.0, c)[0]
    assert st.lam == pytest.approx(3.0)
    assert st.n_prefix == 1000 - 256 and st.n_total == 1000
    assert rc.build_stats({"x": 0}, {}, {}, 30.0, c) == []


def test_config_validation():
    with pytest.raises(ValueError):
        cfg(q_cap=None)
    with pytest.raises(ValueError):
        cfg(cost_term="displacement")                 # needs kv_capacity_tokens
    with pytest.raises(ValueError):
        cfg(lpt_weight="bogus")
