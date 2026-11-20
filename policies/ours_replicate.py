"""P9 `ours_replicate` (plan 03 task C).

Same pipeline as P7 (admission, k_target, sticky LPT, in-period routing, bootstrap); only the
k_b step differs: every replica P7 would add must pass

    λ_b · T · (W_b^{k} − W_b^{k+1})  >  theta · C

where W is the per-worker M/G/1 (Pollaczek-Khinchine) wait of the whole plan and C is the
cold-start cost prefill_ms(n_b, 0) (cost_term "cold"), the LRU displacement cost
("displacement", needs kv_capacity_tokens), or their sum. theta = 0 reproduces P7 exactly;
theta = 0.5 is the conservative variant. Both sides of every inequality are logged in the
control row's `decisions`.
"""
from __future__ import annotations

from . import replication_core as rc
from .base import argmin_set, register
from .cacheroute import PeriodicReplicationPolicy


@register("ours_replicate")
class OursReplicate(PeriodicReplicationPolicy):
    PARAMS = {**rc.COMMON_DEFAULTS, **rc.P9_DEFAULTS, "kv_capacity_tokens": None}
    decide_k = staticmethod(rc.decide_k_ours)


@register("ours_full")
class OursFull(OursReplicate):
    """Ours-full = P9 replication + P6 routing (2026-11-20).

    Every control period: P9's plan (which keys get how many replicas, where; the replica must
    pass  lambda * T * (W^k - W^{k+1}) > theta * cold cost).  Every request: the cost-model
    estimate est_i = queue wait + own prefill (State.est, i.e. P6's rule) picks the worker --
    inside the key's replica set for planned keys, over all workers for unplanned keys and during
    the bootstrap period (P7/P9 use least in_flight / power-of-two choices there).
    """
    FORCED = {"idle_metric": "est"}

    def _est_argmin(self, req, state) -> int:
        return self.ctx.choose(argmin_set(state.est_vec(req)))

    def _fallback(self, req, state) -> int:
        return self._est_argmin(req, state)

    def _bootstrap(self, req, state) -> int:
        return self._est_argmin(req, state)
