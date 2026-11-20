"""Plan 03 task H: P7 / P8 / P9 policy classes (pick / on_tick) with a State test double."""
import json
import random
import time

import pytest

from policies import REGISTRY, make_policy
from policies import replication_core as rc
from policies.base import PolicyContext, Req
from policies.cacheroute import CacheRoute, CacheRouteAffinity
from policies.ours_replicate import OursReplicate


class V0Cost:
    def prefill_ms(self, n, c, conc=0):
        return rc.v0_prefill_ms(n, c)


class FakeState:
    def __init__(self, R):
        self.n_workers = R
        self.in_flight = [0] * R
        self.pending_ms = [0.0] * R
        self.pending_tok = [0] * R

    def matched(self, req, i):
        return 0

    def est(self, req, i):
        return self.pending_ms[i] + rc.v0_prefill_ms(req.n, 0)


def make(cls=CacheRoute, R=3, q_cap=4.0, period=30.0, params=None, seed=0):
    ctx = PolicyContext(n_workers=R, params=dict(params or {}), cost=V0Cost(),
                        control_period_s=period, q_cap=q_cap, rng=random.Random(seed))
    return cls(ctx)


def req(key, i=0, prefix=8192, q=256):
    return Req(req_id=f"r{i}", key=key, n=prefix + q, prefix_len=prefix, prompt="")


def feed(pol, state, counts, t0, span=30.0):
    """Send counts[key] requests spread evenly in [t0, t0 + span)."""
    seq = [k for k, c in counts.items() for _ in range(c)]
    random.Random(len(seq)).shuffle(seq)
    out = []
    for j, k in enumerate(seq):
        out.append((k, pol.pick(req(k, j), state, t0 + span * j / max(len(seq), 1))))
    return out


A7_P1 = dict(A=126, B=60, C=36, D=27, E=12, F=9)


def test_registered():
    assert REGISTRY["cacheroute"] is CacheRoute
    assert REGISTRY["cacheroute_affinity"] is CacheRouteAffinity
    assert REGISTRY["ours_replicate"] is OursReplicate
    for name in ("cacheroute", "cacheroute_affinity", "ours_replicate"):
        assert "q_cap" in REGISTRY[name].NEEDS
        with pytest.raises(ValueError):
            make_policy(name, n_workers=3, params={}, cost=V0Cost(), q_cap=None)
        p = make_policy(name, n_workers=3, params={"theta": 0.5}, cost=V0Cost(), q_cap="4")
        assert p.name == name


def test_bootstrap_is_p2c():
    st = FakeState(3)
    seqs = []
    for _ in range(2):
        p = make(seed=5)
        seqs.append([p.pick(req(f"k{i % 7}", i), st, 100.0 + i) for i in range(200)])
    assert seqs[0] == seqs[1]
    assert set(seqs[0]) == {0, 1, 2}
    # p2c compares in_flight: with worker 1 strictly less loaded, it must be chosen
    # whenever it is sampled; R = 2 -> always least-loaded.
    st2 = FakeState(2)
    st2.in_flight = [5, 1]
    p = make(R=2)
    assert all(p.pick(req("x", i), st2, 1.0) == 1 for i in range(50))


def test_bootstrap_hash():
    import zlib
    p = make(params={"bootstrap": "hash"})
    st = FakeState(3)
    for k in ("a", "b", "doc-17"):
        assert p.pick(req(k), st, 1.0) == zlib.crc32(k.encode()) % 3


def test_tick_before_first_request():
    p = make()
    assert p.on_tick(FakeState(3), 1000.0) is None and p.period == 0


def test_tick_short_window():
    p = make()
    st = FakeState(3)
    feed(p, st, {"A": 10}, 0.0, span=10.0)
    assert p.on_tick(st, 10.0) is None             # 10 s < 0.5 * 30 s
    assert p.period == 0 and p.counts["A"] == 10
    feed(p, st, {"A": 10}, 10.0, span=10.0)
    row = p.on_tick(st, 20.0)
    assert row is not None and row["keys"][0]["count"] == 20


def test_rate_uses_elapsed():
    p = make()
    st = FakeState(3)
    feed(p, st, {"A": 60}, 0.0, span=20.0)         # first request at t = 0
    row = p.on_tick(st, 20.0)
    assert row["keys"][0]["lam"] == pytest.approx(3.0)
    assert row["elapsed_s"] == pytest.approx(20.0)


def test_routes_within_T():
    p = make(params={"lpt_weight": "lambda"})
    st = FakeState(3)
    feed(p, st, A7_P1, 0.0)
    row = p.on_tick(st, 30.0)
    assert p.table == {"A": [0, 1], "B": [2], "C": [2], "D": [0], "E": [1], "F": [1]}
    assert {k["key"]: k["T"] for k in row["keys"]} == p.table
    rng = random.Random(3)
    for j in range(300):
        st.in_flight = [rng.randint(0, 4) for _ in range(3)]
        k = rng.choice("ABCDEF")
        w = p.pick(req(k, j), st, 31.0 + j * 0.01)
        T = p.table[k]
        assert w in T and st.in_flight[w] == min(st.in_flight[x] for x in T)


def test_rr_tiebreak():
    p = make()
    st = FakeState(3)
    feed(p, st, A7_P1, 0.0)
    p.on_tick(st, 30.0)
    assert p.table["A"] == [0, 1]
    assert [p.pick(req("A", j), st, 31.0) for j in range(6)] == [0, 1, 0, 1, 0, 1]


def test_non_admitted_p2c():
    p = make()
    st = FakeState(3)
    feed(p, st, A7_P1, 0.0)
    p.on_tick(st, 30.0)
    assert "Z" not in p.table
    ws = {p.pick(req("Z", j), st, 31.0) for j in range(100)}
    assert ws == {0, 1, 2}


def test_control_line_schema():
    st = FakeState(3)
    for cls in (CacheRoute, OursReplicate):
        p = make(cls)
        feed(p, st, A7_P1, 0.0)
        row = p.on_tick(st, 30.0)
        json.dumps(row)
        for f in ("type", "ts", "policy", "period", "period_s", "elapsed_s", "n_req", "q_cap",
                  "params", "keys", "not_admitted", "added", "dropped", "load", "wq_ms",
                  "decisions"):
            assert f in row, f
        assert row["type"] == "control" and row["period"] == 1 and row["n_req"] == 270
        for k in row["keys"]:
            for f in ("key", "count", "lam", "n_prefix", "n_total", "u", "k_target", "k", "T",
                      "w_obs_ms"):
                assert f in k
        assert set(row["not_admitted"]) == {"n_keys", "lam_sum", "keys"}
        for a in row["added"]:
            assert set(a) == {"key", "worker", "kind", "matched_est"}
        assert len(row["load"]) == len(row["wq_ms"]) == 3
        if cls is CacheRoute:
            assert row["decisions"] == [] and row["policy"] == "cacheroute"
        else:
            (d,) = row["decisions"]
            assert d["accept"] is False and d["lhs_ms"] == pytest.approx(213.5, abs=0.1)
            assert p.table["A"] == [0]


def _multi_period(cls, params, periods=6, seed=11, R=3):
    rng = random.Random(seed)
    p = make(cls, R=R, params=params)
    st = FakeState(R)
    tables = []
    keys = [f"k{i}" for i in range(8)]
    for t in range(periods):
        counts = {k: rng.randint(0, 60) for k in keys}
        counts["k0"] = rng.randint(100, 300)
        feed(p, st, counts, 30.0 * t)
        p.on_tick(st, 30.0 * (t + 1))
        tables.append({k: list(v) for k, v in p.table.items()})
    return tables


def test_p8_is_p7_with_kmax1():
    for seed in range(5):
        a = _multi_period(CacheRouteAffinity, {}, seed=seed)
        b = _multi_period(CacheRoute, {"k_max": 1}, seed=seed)
        assert a == b
        assert all(len(T) == 1 for tab in a for T in tab.values())


def test_p9_theta0_equals_p7_multi_period():
    for seed in range(5):
        assert (_multi_period(OursReplicate, {"theta": 0}, seed=seed)
                == _multi_period(CacheRoute, {}, seed=seed))


def test_tick_after_load_ends():
    p = make()
    st = FakeState(3)
    feed(p, st, {"A": 30}, 0.0)
    assert p.on_tick(st, 30.0) is not None
    row = p.on_tick(st, 60.0)                       # empty window, old table non-empty
    assert row is not None and row["dropped"][0]["reason"] == "deadmit"
    assert p.on_tick(st, 90.0) is None              # empty window, empty table


def test_param_validation():
    with pytest.raises(ValueError):
        make(params={"idle_metric": "bogus"})
    with pytest.raises(ValueError):
        make(OursReplicate, params={"cost_term": "displacement"})
    p = make(OursReplicate, params={"cost_term": "displacement", "kv_capacity_tokens": 170000})
    assert p.cfg.kv_capacity_tokens == 170000


def test_decision_budget():
    p = make()
    st = FakeState(3)
    counts = {f"k{i}": 30 for i in range(100)}
    feed(p, st, counts, 0.0)
    t0 = time.perf_counter()
    row = p.on_tick(st, 30.0)
    tick_ms = (time.perf_counter() - t0) * 1000
    assert row is not None and tick_ms < 20
    t0 = time.perf_counter()
    for j in range(10000):
        p.pick(req(f"k{j % 100}", j), st, 31.0)
    per_us = (time.perf_counter() - t0) / 10000 * 1e6
    assert per_us < 50


def test_ours_full_routes_by_est():
    from policies.ours_replicate import OursFull
    assert REGISTRY["ours_full"] is OursFull
    assert OursFull.FORCED == {"idle_metric": "est"}
    # fallback / bootstrap = argmin est (P6 rule); P7/P9 keep power-of-two choices
    class St:
        n_workers = 3
        in_flight = [0, 0, 0]
        def est_vec(self, req):
            return [50.0, 10.0, 30.0]
    class Ctx:
        def choose(self, cands):
            return cands[0]
    p = OursFull.__new__(OursFull)
    p.ctx = Ctx()
    assert p._fallback(None, St()) == 1 and p._bootstrap(None, St()) == 1
