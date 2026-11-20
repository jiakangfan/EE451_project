"""Per-worker cache-hit estimators (plan 02 T5).

Both estimators are pure Python and independent of the router, so offline tools can import
them to replay a decision log.

* ``LruCacheEst`` (``cache_model = "lru"``, default): keyed by ``X-Doc-Key``; capacity-bounded
  per worker (``kv_capacity_tokens``; ``None`` = never evict); least-recently-dispatched entry
  evicted first, and a request's non-reusable tail is evicted before its document entry
  (mirrors vLLM freeing a request's blocks in reverse order).  ``match`` rounds down to
  ``kv_block_tokens``.
* ``PrefixCacheEst`` (``cache_model = "prefix"``, legacy): unbounded sorted list of every
  prompt seen per worker; match = longest common prefix with a neighbour (character level).

TODO(verify, plan 02 T5.4): vLLM 0.31.0 block-pool eviction details: (a) free queue still
LRU-by-release-time with tail blocks first, (b) running requests' blocks pinned, (c) reported
capacity = num_gpu_blocks x 16.  This model uses dispatch time as the recency timestamp and does
not model pinning.
"""
from __future__ import annotations

import bisect
from collections import OrderedDict


def lcp(a, b) -> int:
    """Length of the longest common prefix of two str (or two tuples).

    Equivalent to ``len(os.path.commonprefix([a, b]))`` but uses slice comparisons (C memcmp)
    with a binary search instead of a Python per-character loop.
    """
    k = min(len(a), len(b))
    if a[:k] == b[:k]:
        return k
    lo, hi = 0, k  # invariant: a[:lo] == b[:lo], a[:hi] != b[:hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if a[lo:mid] == b[lo:mid]:
            lo = mid
        else:
            hi = mid
    return lo


class CacheEst:
    name = ""

    def match(self, i: int, req) -> int:  # pragma: no cover
        raise NotImplementedError

    def insert(self, i: int, req, matched: int) -> None:  # pragma: no cover
        raise NotImplementedError

    def size(self, i: int) -> int:  # pragma: no cover
        raise NotImplementedError

    def evicted(self, i: int) -> int:
        return 0

    def describe(self) -> dict:
        return {"name": self.name}


class PrefixCacheEst(CacheEst):
    name = "prefix"

    def __init__(self, n_workers: int):
        self._seen = [[] for _ in range(n_workers)]
        self._size = [0] * n_workers
        self._ptype = None

    def _check_type(self, prompt):
        t = type(prompt)
        if self._ptype is None:
            self._ptype = t
        elif t is not self._ptype:
            raise TypeError("PrefixCacheEst: cannot mix str and token-list prompts in one run")

    def match(self, i: int, req) -> int:
        s = self._seen[i]
        if not s:
            return 0
        p = req.prompt
        if type(p) is not type(s[0]):
            return 0
        j = bisect.bisect_left(s, p)
        best = 0
        for k in (j - 1, j):
            if 0 <= k < len(s):
                best = max(best, lcp(s[k], p))
        return best

    def insert(self, i: int, req, matched: int) -> None:
        self._check_type(req.prompt)
        bisect.insort(self._seen[i], req.prompt)
        self._size[i] += max(0, len(req.prompt) - matched)

    def size(self, i: int) -> int:
        return self._size[i]

    def describe(self) -> dict:
        return {"name": self.name}


class LruCacheEst(CacheEst):
    name = "lru"
    _TAIL = "\x00"  # tail entry ids; cannot collide with a header value

    def __init__(self, n_workers: int, capacity_tokens: int | None = None, block_tokens: int = 16):
        if block_tokens < 1:
            raise ValueError("kv_block_tokens must be >= 1")
        self.cap = capacity_tokens
        self.B = int(block_tokens)
        self._d = [OrderedDict() for _ in range(n_workers)]
        self._tot = [0] * n_workers
        self._ev = [0] * n_workers

    def match(self, i: int, req) -> int:
        e = self._d[i].get(req.key)
        if e is None:
            return 0
        m = min(req.prefix_len, e)
        return (m // self.B) * self.B

    def insert(self, i: int, req, matched: int) -> None:
        d = self._d[i]
        sfx = req.n - req.prefix_len
        self._tot[i] += sfx
        if self.cap is not None and sfx > 0:
            d[self._TAIL + req.req_id] = sfx  # older than this request's doc entry -> evicted first
        old = d.pop(req.key, 0)
        new = max(old, req.prefix_len)
        d[req.key] = new  # pop + set = move to MRU end
        self._tot[i] += new - old
        if self.cap is not None:
            while self._tot[i] > self.cap and len(d) > 1:
                k0 = next(iter(d))
                v0 = d[k0]
                need = self._tot[i] - self.cap
                if v0 <= need:
                    del d[k0]
                    self._tot[i] -= v0
                    self._ev[i] += v0
                else:
                    d[k0] = v0 - need  # evict the tail of the entry; keeps its LRU position
                    self._tot[i] -= need
                    self._ev[i] += need

    def size(self, i: int) -> int:
        return self._tot[i]

    def evicted(self, i: int) -> int:
        return self._ev[i]

    def cached_len(self, i: int, key: str) -> int:
        """Estimated cached prefix length of ``key`` on worker i (0 if absent). Read-only."""
        return self._d[i].get(key, 0)

    def describe(self) -> dict:
        return {"name": self.name, "kv_capacity_tokens": self.cap, "kv_block_tokens": self.B}


def make_cache_est(model: str, n_workers: int, capacity_tokens: int | None = None,
                   block_tokens: int = 16) -> CacheEst:
    if model == "lru":
        return LruCacheEst(n_workers, capacity_tokens, block_tokens)
    if model == "prefix":
        return PrefixCacheEst(n_workers)
    raise ValueError(f"cache_model must be 'lru' or 'prefix', got {model!r}")
