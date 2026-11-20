"""Per-policy selection logic and State bookkeeping (no HTTP)."""
import json
import random
import zlib

import pytest

import policies
from policies.base import Req, make_policy, make_state, route_once, split_params

FIRST = {"tie_break": "first"}


def mk(name, n=2, params=None, q_cap=None):
    p = dict(FIRST)
    p.update(params or {})
    return make_policy(name, n_workers=n, params=p, q_cap=q_cap), make_state(n, router_params=split_params(name, p)[0])


def doc_req(key="D", plen=8192, n=8448, rid=None):
    return Req(rid or f"{key}-{random.random()}", key, n, plen, "1" * n)


def warm(state, key, worker, plen=8192, n=8448):
    """Put `key` into the estimator on `worker` and complete that request."""
    t = state.dispatch(doc_req(key, plen, n), worker)
    state.finish(t)


# ---------------- registry / params ----------------

def test_registry_has_lean_policies():
    for name in ["rr", "ll", "cache", "ours", "sglang", "sglang_tuned", "dynamo", "lt", "p2c", "hash"]:
        assert name in policies.REGISTRY
        assert policies.REGISTRY[name].name == name


def test_unknown_param_and_policy_rejected():
    with pytest.raises(ValueError):
        make_policy("rr", n_workers=2, params={"typo": 1})
    with pytest.raises(ValueError):
        make_policy("nope", n_workers=2)
    with pytest.raises(ValueError):
        make_policy("sglang", n_workers=2, params={"balance_abs_threshold": "x"})


def test_other_policy_keys_ignored():
    pol = make_policy("rr", n_workers=2, params={"balance_abs_threshold": 3})
    assert pol.name == "rr"


# ---------------- State bookkeeping ----------------

def test_state_lifecycle_and_snap_zero():
    st = make_state(2)
    r = doc_req()
    t = st.dispatch(r, 0)
    assert st.in_flight == [1, 0] and st.pending_tok[0] == 8448 and st.pending_cnt[0] == 1
    assert st.pending_ms[0] == st.cost.prefill_ms(8448, 0)
    assert st.pending_prefill_tok[0] == 8448
    st.first_token(t)
    st.first_token(t)                       # idempotent
    assert st.pending_ms[0] == 0.0 and st.pending_tok[0] == 0 and st.in_flight[0] == 1
    st.finish(t)
    st.finish(t)                            # idempotent
    assert st.in_flight == [0, 0] and st.active_tok(0) == 0
    t2 = st.dispatch(doc_req(), 1)
    st.finish(t2)                           # finish without first_token releases pending
    assert st.pending_ms[1] == 0.0 and st.pending_cnt[1] == 0


def test_active_tok_dedups_shared_prefix():
    st = make_state(1)
    t1 = st.dispatch(doc_req("D"), 0)
    t2 = st.dispatch(doc_req("D"), 0)
    assert st.active_tok(0) == 8192 + 2 * 256
    assert st.key_active(0, "D")
    st.finish(t1)
    st.finish(t2)
    assert st.active_tok(0) == 0 and not st.key_active(0, "D")


def test_est_equals_pending_plus_prefill_and_policy_is_readonly():
    rng = random.Random(0)
    for name in sorted(policies.REGISTRY):
        pol, st = mk(name, 3, q_cap=1.0)
        for k in range(40):
            r = doc_req(f"D{rng.randrange(5)}")
            before = json.dumps([st.in_flight, st.pending_ms, st.pending_tok, st.in_flight_tok,
                                 [st.cache_size(i) for i in range(3)]])
            st.begin(r)
            w = pol.pick(r, st, float(k))
            after = json.dumps([st.in_flight, st.pending_ms, st.pending_tok, st.in_flight_tok,
                                [st.cache_size(i) for i in range(3)]])
            assert before == after, name
            assert isinstance(w, int) and 0 <= w < 3
            for i in range(3):
                assert st.est(r, i) == st.pending_ms[i] + st.cost.prefill_ms(r.n, st.matched(r, i), st.in_flight[i])
            t = st.dispatch(r, w)
            if rng.random() < 0.5:
                st.finish(t)


# ---------------- P1 / P2 / P3 / P6 / extras ----------------

@pytest.mark.parametrize("n", [2, 3])
def test_rr_cycles(n):
    pol, st = mk("rr", n)
    assert [pol.pick(doc_req(), st, 0) for _ in range(7)] == [i % n for i in range(7)]


def test_ll():
    pol, st = mk("ll", 3)
    st.in_flight[:] = [2, 1, 3]
    assert pol.pick(doc_req(), st, 0) == 1
    st.in_flight[:] = [1, 1, 3]
    assert pol.pick(doc_req(), st, 0) == 0
    rpol = make_policy("ll", n_workers=3, params={"tie_seed": 3})
    got = {rpol.pick(doc_req(), st, 0) for _ in range(300)}
    assert got == {0, 1}


def test_cache():
    pol, st = mk("cache", 3)
    warm(st, "D", 1)
    st.in_flight[:] = [0, 5, 0]
    assert pol.pick(doc_req("D"), st, 0) == 1           # only worker 1 hits, despite load
    warm(st, "D", 2)
    assert pol.pick(doc_req("D"), st, 0) == 2           # equal match -> fewer in_flight
    st.in_flight[:] = [3, 1, 2]
    assert pol.pick(doc_req("COLD"), st, 0) == 1        # all cold -> ll


def test_cache_prefers_longer_partial_match():
    pol, st = mk("cache", 2)
    warm(st, "D", 0, plen=4096, n=4352)
    warm(st, "D", 1, plen=8192, n=8448)
    assert pol.pick(doc_req("D"), st, 0) == 1


def test_ours_threshold():
    pol, st = mk("ours", 2)
    warm(st, "D", 0)
    assert pol.pick(doc_req("D"), st, 0) == 0
    st.pending_ms[:] = [656.0, 0.0]
    assert pol.pick(doc_req("D"), st, 0) == 0
    st.pending_ms[:] = [656.5, 0.0]
    assert pol.pick(doc_req("D"), st, 0) == 1


def test_lt_p2c_hash():
    pol, st = mk("lt", 3)
    st.pending_tok[:] = [5, 2, 9]
    assert pol.pick(doc_req(), st, 0) == 1
    p2c, st1 = mk("p2c", 1)
    assert p2c.pick(doc_req(), st1, 0) == 0
    p2c, st3 = mk("p2c", 3)
    st3.in_flight[:] = [0, 5, 5]
    assert {p2c.pick(doc_req(), st3, 0) for _ in range(50)} <= {0, 1, 2}
    h, st2 = mk("hash", 3)
    r = Req("x", "k", 50, 0, "abc" * 500)
    assert h.pick(r, st2, 0) == zlib.crc32(r.prompt[:1024].encode()) % 3


# ---------------- P4 sglang ----------------

def test_sglang_default_does_not_trigger_imbalance():
    pol, st = mk("sglang", 3)
    warm(st, "D", 2)
    st.in_flight[:] = [0, 5, 20]
    assert pol.pick(doc_req("D"), st, 0) == 2


def test_sglang_tuned_imbalance_strict():
    pol, st = mk("sglang_tuned", 3)
    warm(st, "D", 2)
    st.in_flight[:] = [0, 1, 3]
    assert pol.pick(doc_req("D"), st, 0) == 0
    st.in_flight[:] = [1, 1, 3]                          # diff == 2, not > 2
    assert pol.pick(doc_req("D"), st, 0) == 2


def test_sglang_rel_threshold():
    pol, st = mk("sglang", 2, {"balance_abs_threshold": 2, "balance_rel_threshold": 2.0})
    warm(st, "D", 1)
    st.in_flight[:] = [40, 80]
    assert pol.pick(doc_req("D"), st, 0) == 1           # 80 not > 80
    st.in_flight[:] = [39, 80]
    assert pol.pick(doc_req("D"), st, 0) == 0


def test_sglang_low_match_fallbacks():
    pol, st = mk("sglang", 3)
    warm(st, "BIG", 0, plen=40000, n=50000)
    warm(st, "MID", 2, plen=19744, n=20000)
    warm(st, "S", 1)                                    # cache sizes ~ [50000, 8448, 20000]
    r = Req("q", "COLD", 512, 256, "1" * 512)
    assert pol.pick(r, st, 0) == 1
    warm(st, "COLD", 0, plen=256, n=512)                # rate = 256/512 = 0.5, not > 0.5
    assert pol.pick(r, st, 0) == 1
    pl, st2 = mk("sglang", 3, {"low_match_fallback": "min_load"})
    st2.in_flight[:] = [2, 1, 0]
    assert pl.pick(r, st2, 0) == 2


# ---------------- P5 dynamo ----------------

def _dyn(params=None):
    pol, st = mk("dynamo", 2, params)
    warm(st, "D", 0)
    return pol, st


def test_dynamo_scenarios():
    r = doc_req("D")
    pol, st = _dyn()                                     # A
    assert pol.costs(r, st) == [544.0, 1056.0] and pol.pick(r, st, 0) == 0
    pol, st = _dyn()                                     # B: 2 D requests before first token
    st.dispatch(doc_req("D"), 0)
    st.dispatch(doc_req("D"), 0)
    assert st.pending_prefill_tok[0] == 512 and st.active_tok(0) == 8704
    assert pol.costs(r, st) == [608.0, 1056.0] and pol.pick(r, st, 0) == 0
    pol_req, _ = mk("dynamo", 2, {"prefill_scope": "request"})
    assert pol_req.costs(r, st)[0] == 576.0
    pol_nd, _ = mk("dynamo", 2, {"active_dedup": False})  # B'
    assert pol_nd.costs(r, st) == [1632.0, 1056.0] and pol_nd.pick(r, st, 0) == 1
    pol, st = _dyn()                                     # C: another doc in flight, past first token
    warm(st, "E", 0)
    t = st.dispatch(doc_req("E"), 0)
    st.first_token(t)
    assert pol.costs(r, st) == [1072.0, 1056.0] and pol.pick(r, st, 0) == 1


def test_dynamo_weight_zero_and_rounding():
    pol, st = mk("dynamo", 2, {"overlap_score_weight": 0.0})
    r = doc_req("D")
    assert pol.costs(r, st) == [528.0, 528.0]
    pol, st = mk("dynamo", 2)
    warm(st, "D", 0, plen=8200, n=8456)
    assert st.matched(Req("z", "D", 8456, 8200, ""), 0) == 8192


# ---------------- route_once record ----------------

def test_route_once_record_schema():
    pol, st = mk("ours", 3)
    t, rec = route_once(st, pol, doc_req("D", rid="r1"), 123.5)
    assert set(rec) == {"type", "ts", "req_id", "key", "policy", "worker", "n", "matched", "est",
                        "in_flight", "pending_ms", "decision_us"}
    assert rec["in_flight"] == [0, 0, 0] and rec["ts"] == 123.5 and rec["policy"] == "ours"
    assert st.in_flight[rec["worker"]] == 1
