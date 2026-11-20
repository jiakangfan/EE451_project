"""P7 `cacheroute` and P8 `cacheroute_affinity` (plan 03 task B).

Every control period (CONTROL_PERIOD_S, default 30 s) the policy turns the previous window's
per-key counts into rates, admits keys in descending λ_b order under a budget, gives each
admitted key k_b = max(1, ceil(λ_b / q_cap)) replicas (P8: k_b = 1) and places them with
sticky LPT (policies/replication_core.py). Inside a period an admitted key goes to the
least-idle worker of its set T(b) (ties rotate per key); non-admitted keys and the whole
bootstrap period (before the first plan) use power-of-two choices, or crc32(key) % R with
POLICY_PARAMS {"bootstrap": "hash"}.

P9 (`ours_replicate`, policies/ours_replicate.py) is the same class with decide_k swapped.
"""
from __future__ import annotations

import math
import random
import zlib
from collections import defaultdict

from . import replication_core as rc
from .base import Policy, PolicyContext, register

NOT_ADMITTED_LOG_KEYS = 20


def _rnd(x, nd=6):
    if x is None:
        return None
    x = float(x)
    if math.isinf(x) or math.isnan(x):
        return None
    return round(x, nd)


class PeriodicReplicationPolicy(Policy):
    """Shared implementation of P7 / P8 / P9. Subclasses set `decide_k` / FORCED."""

    PARAMS = dict(rc.COMMON_DEFAULTS)
    NEEDS = frozenset({"q_cap"})
    FORCED: dict = {}                     # params pinned by the variant (P8: k_max = 1)
    decide_k = staticmethod(rc.decide_k_p7)

    def __init__(self, ctx: PolicyContext):
        super().__init__(ctx)
        params = {**self.PARAMS, **(ctx.params or {}), **self.FORCED}
        if ctx.q_cap is None:
            raise ValueError(f"policy {self.name or type(self).__name__} requires Q_CAP")
        for key, allowed in (("idle_metric", rc.IDLE_METRICS), ("bootstrap", rc.BOOTSTRAPS),
                             ("lpt_weight", rc.LPT_WEIGHTS)):
            if params[key] not in allowed:
                raise ValueError(f"POLICY_PARAMS[{key!r}] must be one of {allowed}, "
                                 f"got {params[key]!r}")
        if int(params["rate_window_periods"]) < 1:
            raise ValueError("rate_window_periods must be >= 1")
        kv = params.get("kv_capacity_tokens")
        if kv is None:
            kv = (ctx.router_params or {}).get("kv_capacity_tokens")
        cost = ctx.cost

        def prefill_ms(n: int, c: int) -> float:
            return cost.prefill_ms(n, c)

        self.n_workers = int(ctx.n_workers)
        self.period_s = float(ctx.control_period_s)
        self.q_cap = float(ctx.q_cap)
        self.cfg = rc.PlannerConfig.from_params(
            n_workers=self.n_workers, period_s=self.period_s, q_cap=self.q_cap,
            prefill_ms=prefill_ms, params=params, kv_capacity_tokens=kv)
        self.eff_params = dict(params)
        if "kv_capacity_tokens" in self.eff_params or kv is not None:
            self.eff_params["kv_capacity_tokens"] = kv
        self.idle_metric = params["idle_metric"]
        self.bootstrap = params["bootstrap"]
        self.min_period_frac = float(params["min_period_frac"])
        self.rate_window_periods = int(params["rate_window_periods"])
        self.rng = (random.Random(params["seed"]) if params.get("seed") is not None
                    else ctx.rng)

        self.period = 0                     # 0 = bootstrap
        self.table: dict[str, list[int]] | None = None
        self.home: dict[str, list[int]] = {}
        self.window_start: float | None = None
        self.rr_cursor: dict[str, int] = defaultdict(int)
        self.last_prefix: dict[str, int] = {}
        self.last_req: dict = {}
        self.history: list[tuple[dict, dict, float]] = []   # closed windows (counts, sum_n, elapsed)
        self._new_window()

    # ---------------------------------------------------------------- helpers
    def _new_window(self) -> None:
        self.counts: dict[str, int] = defaultdict(int)
        self.sum_n: dict[str, int] = defaultdict(int)
        self.obs_wait_sum: dict[str, float] = defaultdict(float)

    def _idle(self, state, req, w: int):
        if self.idle_metric == "in_flight":
            return state.in_flight[w]
        if self.idle_metric == "pending_ms":
            return round(state.pending_ms[w], 3)
        return round(state.est(req, w), 3)

    def _p2c(self, state) -> int:
        R = self.n_workers
        if R == 1:
            return 0
        a, b = self.rng.sample(range(R), 2)
        return a if state.in_flight[a] <= state.in_flight[b] else b

    def _fallback(self, req, state) -> int:
        """Route a key that has no replica set this period (not admitted)."""
        return self._p2c(state)

    def _bootstrap(self, req, state) -> int:
        if self.bootstrap == "hash":
            return zlib.crc32(req.key.encode()) % self.n_workers
        return self._p2c(state)

    # ---------------------------------------------------------------- Policy API
    def pick(self, req, state, now: float) -> int:
        if self.window_start is None:
            self.window_start = now
        key = req.key
        self.counts[key] += 1
        self.sum_n[key] += req.n
        self.last_prefix[key] = req.prefix_len
        self.last_req[key] = req
        table = self.table
        if table is None:
            i = self._bootstrap(req, state)
        else:
            cands = table.get(key)
            if cands:
                vals = [self._idle(state, req, w) for w in cands]
                m = min(vals)
                tied = [w for w, v in zip(cands, vals) if v == m]      # keeps T(b) order
                i = tied[self.rr_cursor[key] % len(tied)]
                self.rr_cursor[key] += 1
            else:
                i = self._fallback(req, state)
        self.obs_wait_sum[key] += state.pending_ms[i]
        return i

    def on_tick(self, state, now: float) -> dict | None:
        if self.window_start is None:
            return None
        elapsed = now - self.window_start
        if elapsed < self.min_period_frac * self.period_s:
            return None                     # keep counting; plan at the next tick
        n_req = sum(self.counts.values())
        window = (dict(self.counts), dict(self.sum_n), elapsed)
        self.history.append(window)
        self.history = self.history[-self.rate_window_periods:]
        counts, sum_n, el = defaultdict(int), defaultdict(int), 0.0
        for c, s, e in self.history:
            for k, v in c.items():
                counts[k] += v
            for k, v in s.items():
                sum_n[k] += v
            el += e
        obs = {k: v for k, v in self.obs_wait_sum.items()}
        stats = rc.build_stats(counts, sum_n, self.last_prefix, el, self.cfg)
        # w_obs_ms is about the current window only
        cur = dict(self.counts)
        for s in stats:
            s.w_obs_ms = (obs[s.key] / cur[s.key]) if cur.get(s.key) else None
        old_table = self.table or {}
        plan = rc.plan_period(stats, self.home, old_table, self.cfg, type(self).decide_k)
        added = []
        for a in plan.added:
            r = self.last_req.get(a["key"])
            m = None
            if r is not None:
                try:
                    m = int(state.matched(r, a["worker"]))
                except Exception:   # noqa: BLE001 - logging only
                    m = None
            added.append({**a, "matched_est": m})
        # adopt
        self.table = plan.table
        rc.adopt(self.home, plan)
        self.period += 1
        self._new_window()
        self.window_start = now
        if n_req == 0 and not old_table:
            return None
        return self._control_row(now, elapsed, n_req, plan, added)

    # ---------------------------------------------------------------- logging (task D)
    def _control_row(self, now, elapsed, n_req, plan: rc.Plan, added) -> dict:
        st = plan.stats
        keys = []
        for b in plan.admitted:
            s = st[b]
            keys.append({"key": b, "count": s.count, "lam": _rnd(s.lam), "n_prefix": s.n_prefix,
                         "n_total": s.n_total, "u": _rnd(s.u), "k_target": plan.k_target[b],
                         "k": plan.k[b], "T": list(plan.table[b]),
                         "w_obs_ms": _rnd(s.w_obs_ms, 3)})
        na_lam = sum(st[b].lam for b in plan.not_admitted)
        return {
            "type": "control", "ts": now, "policy": self.name,
            "period": self.period, "period_s": self.period_s, "elapsed_s": _rnd(elapsed),
            "n_req": n_req, "q_cap": self.q_cap, "params": dict(self.eff_params),
            "keys": keys,
            "not_admitted": {"n_keys": len(plan.not_admitted), "lam_sum": _rnd(na_lam),
                             "keys": plan.not_admitted[:NOT_ADMITTED_LOG_KEYS]},
            "added": added,
            "dropped": list(plan.dropped),
            "load": [_rnd(x) for x in plan.load],
            "wq_ms": [_rnd(x, 3) for x in plan.wq_ms],
            "decisions": list(plan.decisions),
        }


@register("cacheroute")
class CacheRoute(PeriodicReplicationPolicy):
    """P7: k_b = max(1, ceil(λ_b / q_cap)), capped at k_max and n_workers."""


@register("cacheroute_affinity")
class CacheRouteAffinity(PeriodicReplicationPolicy):
    """P8: same as P7 with k_b forced to 1."""
    FORCED = {"k_max": 1}
