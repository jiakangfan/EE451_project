"""P4 SGLang-style cache-aware routing: ``sglang`` and ``sglang_tuned`` (plan 02 T10).

Rule (one decision):
  1. imbalanced  <=>  (max_load - min_load) > balance_abs_threshold
                      AND max_load > balance_rel_threshold * min_load        (both strict)
     -> shortest queue (min in_flight).
  2. balanced and best_match / n > cache_threshold (strict) -> longest match (ties: min in_flight).
  3. otherwise ("min_cache") -> worker with the smallest estimated cache (ties: min in_flight);
     "min_load" alternative selectable via low_match_fallback.

Verified 2026-11-19 against SGLang router v0.4.10 (sgl-router/src/policies/cache_aware.rs and
py_src/sglang_router/launch_router.py):
  * defaults cache_threshold=0.5, balance_abs_threshold=32, balance_rel_threshold=1.0001  [ok]
  * imbalance test is abs AND rel, both strict ">"                                         [ok]
  * low match rate -> tree.get_smallest_tenant() (smallest tree), not least load          [ok]
  * match rate = matched chars / full request chars                                        [ok]
  * load = per-worker pending request count (described in the source; Worker::load() not
    inspected)                                                                             [likely]
Known differences from the official router (state in the slides):
  * SGLang does NOT insert into its tree in the imbalanced branch; our shared estimator is
    updated on every dispatch for all policies (fairness / mirrors what vLLM actually caches).
  * SGLang's approximate radix tree + its own eviction (max_tree_size, eviction_interval) is
    replaced by the shared estimator (cache_model / kv_capacity_tokens).
  * Ties among equally long matches: min in_flight, then the unified tie-break (SGLang's tree
    returns one tenant without defined tie semantics).
  * Newer SGLang (model gateway, 2025+) restructured this policy (token-based pressure guard,
    p2c fallback); we reimplement the v0.4.10 rule.
``sglang_tuned``: balance_abs_threshold must be fixed by a pre-registered rule before E1
(PLAN D7); 2 is the contract's placeholder (configs/policy_params.yaml).
"""
from __future__ import annotations

from .base import Policy, argmin_set, register


@register("sglang")
class SGLang(Policy):
    PARAMS = {
        "cache_threshold": 0.5,
        "balance_abs_threshold": 32,
        "balance_rel_threshold": 1.0001,
        "low_match_fallback": "min_cache",
    }

    def __init__(self, ctx):
        super().__init__(ctx)
        p = self.params
        self.cache_threshold = float(p["cache_threshold"])
        self.abs_t = p["balance_abs_threshold"]
        self.rel_t = float(p["balance_rel_threshold"])
        self.fallback = p["low_match_fallback"]
        if self.fallback not in ("min_cache", "min_load"):
            raise ValueError(f"low_match_fallback must be 'min_cache' or 'min_load', got {self.fallback!r}")

    def _min_load_among(self, cands, load):
        mn = min(load[i] for i in cands)
        return self.ctx.choose([i for i in cands if load[i] == mn])

    def pick(self, req, state, now):
        load = state.in_flight
        mx, mn = max(load), min(load)
        if (mx - mn) > self.abs_t and mx > self.rel_t * mn:
            return self.ctx.choose(argmin_set(load))
        m = state.matched_vec(req)
        best_m = max(m)
        rate = best_m / req.n if req.n > 0 else 0.0
        if rate > self.cache_threshold:
            return self._min_load_among([i for i in range(state.n_workers) if m[i] == best_m], load)
        if self.fallback == "min_cache":
            s = [state.cache_size(i) for i in range(state.n_workers)]
            return self._min_load_among(argmin_set(s), load)
        return self.ctx.choose(argmin_set(load))


@register("sglang_tuned")
class SGLangTuned(SGLang):
    PARAMS = dict(SGLang.PARAMS, balance_abs_threshold=2)
