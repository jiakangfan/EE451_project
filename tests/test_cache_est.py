import os
import random

from policies.base import Req
from policies.cache_est import LruCacheEst, PrefixCacheEst, lcp


def R(key, plen, n, rid=None, prompt=None):
    return Req(rid or f"{key}-{random.random()}", key, n, plen, prompt or "")


def test_lcp_matches_commonprefix():
    rng = random.Random(0)
    cases = [("", ""), ("", "abc"), ("abc", "abc"), ("abc", "abcdef"), ("abd", "abc")]
    for _ in range(2000):
        a = "".join(rng.choices("01", k=rng.randint(0, 40)))
        b = a[:rng.randint(0, len(a))] + "".join(rng.choices("01", k=rng.randint(0, 10)))
        cases.append((a, b))
    for a, b in cases:
        assert lcp(a, b) == len(os.path.commonprefix([a, b]))
    assert lcp((1, 2, 3), (1, 2, 4)) == 2


def test_prefix_est_matches_legacy():
    est = PrefixCacheEst(2)
    rng = random.Random(1)
    docs = ["".join(rng.choices("0123456789", k=200)) for _ in range(5)]
    seen = [[], []]
    for k in range(60):
        p = rng.choice(docs) + "".join(rng.choices("0123456789", k=20))
        w = rng.randrange(2)
        r = Req(str(k), "k", len(p), 200, p)
        for i in range(2):
            legacy = max([len(os.path.commonprefix([s, p])) for s in seen[i]], default=0)
            assert est.match(i, r) == legacy
        est.insert(w, r, est.match(w, r))
        seen[w].append(p)


def test_lru_basic_and_rounding():
    e = LruCacheEst(2, None, 16)
    r = R("D", 8200, 8456)
    assert e.match(0, r) == 0
    e.insert(0, r, 0)
    assert e.match(0, r) == 8192          # rounded down to 16
    assert e.match(1, r) == 0
    assert e.size(0) == 8456 and e.evicted(0) == 0


def test_lru_eviction_order_and_tails():
    e = LruCacheEst(1, 1000, 1)
    a, b, c = R("A", 400, 450, "a"), R("B", 400, 450, "b"), R("C", 400, 450, "c")
    e.insert(0, a, 0)
    e.insert(0, b, 0)
    assert e.size(0) == 900
    e.insert(0, c, 0)                     # needs 350 evicted: A's tail (50) then 300 of A's doc
    assert e.match(0, a) == 100
    assert e.match(0, b) == 400 and e.match(0, c) == 400
    assert e.size(0) == 1000 and e.size(0) + e.evicted(0) == 1350


def test_lru_reaccess_moves_to_mru():
    e = LruCacheEst(1, 900, 1)
    a, b = R("A", 400, 450, "a"), R("B", 400, 450, "b")
    e.insert(0, a, 0)
    e.insert(0, b, 0)
    e.insert(0, R("A", 400, 450, "a2"), 400)   # A becomes MRU; evicts A's old tail only
    assert e.match(0, a) == 400 and e.match(0, b) == 400
    e.insert(0, R("C", 400, 450, "c"), 0)      # evicts B's tail + B (older than A)
    assert e.match(0, a) == 400
    assert e.match(0, b) == 0


def test_lru_oversized_request_keeps_itself():
    e = LruCacheEst(1, 100, 1)
    big = R("X", 500, 600, "x")
    e.insert(0, big, 0)
    assert e.match(0, big) > 0


def test_lru_no_capacity_never_evicts():
    e = LruCacheEst(1, None, 16)
    for k in range(100):
        e.insert(0, R(f"D{k}", 8192, 8448, str(k)), 0)
    assert all(e.match(0, R(f"D{k}", 8192, 8448)) == 8192 for k in range(100))
    assert e.evicted(0) == 0
