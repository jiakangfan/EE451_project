"""Policy interface shared by the router and every policy module (plan 02 T4, contract §5).

Public interface (other modules rely on this; keep it stable):

    Req(req_id, key, n, prefix_len, prompt)            frozen dataclass
    State                                              one shared instance, owned by router.py
        n_workers, in_flight, pending_ms, pending_tok,     (contract §5)
        pending_cnt, pending_prefill_tok, in_flight_tok,   (plan 02 C2 additions)
        cost (CostModel), cache (CacheEst)
        matched(req, i), est(req, i), matched_vec(req), est_vec(req),
        cache_size(i), active_tok(i), key_active(i, key)   <- read-only, policies may call
        begin(req), dispatch(req, i), first_token(t), finish(t)  <- router.py only
    PolicyContext(n_workers, params, cost, router_params, control_period_s, q_cap, rng, tie_break)
        .choose(cands)    unified tie-break (D2): "random" (seeded) or "first"
    Policy
        name, PARAMS (name -> default), NEEDS (e.g. frozenset({"q_cap"}))
        __init__(ctx); pick(req, state, now) -> int; on_tick(state, now) -> dict | None
    register(name)        class decorator (also accepts a factory ``fn(ctx) -> Policy`` with
                          ``register(name, PARAMS=..., NEEDS=...)(fn)``)
    make_policy(name, n_workers=..., params=..., cost=..., control_period_s=..., q_cap=...)
    make_state(n_workers, cost=None, router_params=None)
    route_once(state, policy, req, now) -> (Ticket, decision_record)

Router guarantees to policies:
  * pick() is called exactly once per routed request and the request is always dispatched to
    the returned worker (so policies may count arrivals inside pick()).
  * pick() and on_tick() run synchronously on the event-loop thread; never interleaved.
  * ``now`` is time.time() (unix seconds) and equals the decision row's ``ts``.
  * on_tick() is called every CONTROL_PERIOD_S starting one period after the FIRST request
    arrives, only if the policy overrides on_tick.  A returned dict is written verbatim as a
    log row (router fills in missing "type"="control", "ts", "policy").
  * Policies must not mutate State.  A bad return value / exception fails the request (500).
"""
from __future__ import annotations

import math
import random
import sys
from dataclasses import dataclass, field
from typing import Callable, Mapping

from .cache_est import CacheEst, make_cache_est

# --------------------------------------------------------------------------------------------
# Req / Ticket
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Req:
    req_id: str
    key: str
    n: int             # len(prompt): characters for digit-string prompts (1 char = 1 token),
                       # or number of token ids for list prompts
    prefix_len: int    # 0 <= prefix_len <= n
    prompt: object     # str, or tuple[int, ...] (token-id prompts, PLAN §6 item 7)


@dataclass(slots=True)
class Ticket:
    worker: int
    key: str
    n: int
    prefix_len: int
    cost: float        # prefill_ms computed at dispatch; subtracted verbatim later
    new_tok: int       # n - matched at dispatch
    released: bool = False
    finished: bool = False


# --------------------------------------------------------------------------------------------
# Router-level reserved keys inside POLICY_PARAMS (plan 02 §3.0, C1)
# --------------------------------------------------------------------------------------------

ROUTER_PARAM_DEFAULTS: dict[str, object] = {
    "cache_model": "lru",          # legacy: "prefix"
    "kv_capacity_tokens": None,    # per-worker capacity for the lru estimator; None = no eviction
    "kv_block_tokens": 16,
    "tie_break": "random",         # legacy: "first"
    "tie_seed": 0,
    "pending_snap_zero": True,     # legacy: False
}


# --------------------------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------------------------


class State:
    def __init__(self, n_workers: int, cost, cache: CacheEst, pending_snap_zero: bool = True):
        if n_workers < 1:
            raise ValueError("n_workers must be >= 1")
        N = n_workers
        self.n_workers = N
        self.in_flight = [0] * N
        self.pending_ms = [0.0] * N
        self.pending_tok = [0] * N
        self.pending_cnt = [0] * N
        self.pending_prefill_tok = [0] * N
        self.in_flight_tok = [0] * N
        self.cost = cost
        self.cache = cache
        self.pending_snap_zero = bool(pending_snap_zero)
        self._active_tok = [0] * N
        self._active_keys: list[dict[str, list]] = [{} for _ in range(N)]  # key -> [refcnt, plen]
        self._memo = None

    # ---- read-only ------------------------------------------------------------------------
    def matched(self, req: Req, i: int) -> int:
        m = self._memo
        if m is not None and m[0] is req:
            return m[1][i]
        return self.cache.match(i, req)

    def wait_ms(self, i: int) -> float:
        """Estimated queue wait on worker i (cost model's queue_ms; default = pending_ms)."""
        q = getattr(self.cost, "queue_ms", None)
        if q is None:
            return self.pending_ms[i]
        return q(self.pending_ms[i], self.pending_prefill_tok[i], self.pending_cnt[i])

    def est(self, req: Req, i: int) -> float:
        m = self._memo
        if m is not None and m[0] is req:
            return m[2][i]
        return self.wait_ms(i) + self.cost.prefill_ms(req.n, self.matched(req, i),
                                                      self.in_flight[i])

    def matched_vec(self, req: Req) -> list[int]:
        m = self._memo
        if m is not None and m[0] is req:
            return list(m[1])
        return [self.cache.match(i, req) for i in range(self.n_workers)]

    def est_vec(self, req: Req) -> list[float]:
        m = self._memo
        if m is not None and m[0] is req:
            return list(m[2])
        mv = self.matched_vec(req)
        return [self.wait_ms(i) + self.cost.prefill_ms(req.n, mv[i], self.in_flight[i])
                for i in range(self.n_workers)]

    def cache_size(self, i: int) -> int:
        return self.cache.size(i)

    def active_tok(self, i: int) -> int:
        """Tokens held by unfinished requests on worker i; a shared key prefix counted once."""
        return self._active_tok[i]

    def key_active(self, i: int, key: str) -> bool:
        return key in self._active_keys[i]

    def snapshot(self) -> dict:
        return {
            "in_flight": list(self.in_flight),
            "pending_ms": [round(x, 3) + 0.0 for x in self.pending_ms],
            "pending_tok": list(self.pending_tok),
            "pending_cnt": list(self.pending_cnt),
            "cache_size": [self.cache.size(i) for i in range(self.n_workers)],
            "cache_evicted": [self.cache.evicted(i) for i in range(self.n_workers)],
        }

    # ---- router.py only -------------------------------------------------------------------
    def begin(self, req: Req) -> None:
        mv = [self.cache.match(i, req) for i in range(self.n_workers)]
        ev = [self.wait_ms(i) + self.cost.prefill_ms(req.n, mv[i], self.in_flight[i])
              for i in range(self.n_workers)]
        self._memo = (req, mv, ev)

    def dispatch(self, req: Req, i: int) -> Ticket:
        c = self.matched(req, i)
        cost = self.cost.prefill_ms(req.n, c, self.in_flight[i])
        self._memo = None
        self.pending_ms[i] += cost
        self.pending_tok[i] += req.n
        self.pending_prefill_tok[i] += req.n - c
        self.pending_cnt[i] += 1
        self.in_flight[i] += 1
        self.in_flight_tok[i] += req.n
        ak = self._active_keys[i]
        ent = ak.get(req.key)
        if ent is None:
            ak[req.key] = [1, req.prefix_len]
            self._active_tok[i] += req.prefix_len
        else:
            ent[0] += 1
        self._active_tok[i] += req.n - req.prefix_len
        self.cache.insert(i, req, c)
        return Ticket(worker=i, key=req.key, n=req.n, prefix_len=req.prefix_len,
                      cost=cost, new_tok=req.n - c)

    def first_token(self, t: Ticket) -> None:
        if t.released:
            return
        self._memo = None
        w = t.worker
        self.pending_ms[w] -= t.cost
        self.pending_tok[w] -= t.n
        self.pending_prefill_tok[w] -= t.new_tok
        self.pending_cnt[w] -= 1
        if self.pending_snap_zero and self.pending_cnt[w] == 0:
            self.pending_ms[w] = 0.0
        t.released = True

    def finish(self, t: Ticket) -> None:
        if t.finished:
            return
        if not t.released:
            self.first_token(t)
        self._memo = None
        w = t.worker
        self.in_flight[w] -= 1
        self.in_flight_tok[w] -= t.n
        ak = self._active_keys[w]
        ent = ak.get(t.key)
        if ent is not None:
            ent[0] -= 1
            if ent[0] <= 0:
                self._active_tok[w] -= ent[1]
                del ak[t.key]
        self._active_tok[w] -= t.n - t.prefix_len
        t.finished = True


def make_state(n_workers: int, cost=None, router_params: Mapping | None = None) -> State:
    """Build a State from router-level params (defaults = ROUTER_PARAM_DEFAULTS)."""
    rp = dict(ROUTER_PARAM_DEFAULTS)
    rp.update(router_params or {})
    if cost is None:
        from cost_model import load_cost_model
        cost = load_cost_model()
    cache = make_cache_est(rp["cache_model"], n_workers, rp["kv_capacity_tokens"],
                           rp["kv_block_tokens"])
    return State(n_workers, cost, cache, rp["pending_snap_zero"])


# --------------------------------------------------------------------------------------------
# PolicyContext / Policy
# --------------------------------------------------------------------------------------------


@dataclass
class PolicyContext:
    n_workers: int
    params: dict = field(default_factory=dict)        # merged defaults + overrides for this policy
    cost: object = None                               # CostModel; ctx.cost.prefill_ms(n, c[, conc])
    router_params: Mapping = field(default_factory=lambda: dict(ROUTER_PARAM_DEFAULTS))
    control_period_s: float = 30.0
    q_cap: float | None = None                        # scalar Q_CAP (req/s)
    rng: random.Random = field(default_factory=lambda: random.Random(0))
    tie_break: str = "random"

    def choose(self, cands: list[int]) -> int:
        """Unified final tie-break among equally good candidates (ascending indices)."""
        if len(cands) == 1 or self.tie_break == "first":
            return cands[0]
        return cands[self.rng.randrange(len(cands))]


class Policy:
    name: str = ""
    PARAMS: dict[str, object] = {}
    NEEDS: frozenset = frozenset()

    def __init__(self, ctx: PolicyContext):
        self.ctx = ctx
        self.params = ctx.params

    def pick(self, req: Req, state: State, now: float) -> int:  # pragma: no cover
        raise NotImplementedError

    def on_tick(self, state: State, now: float) -> dict | None:
        return None


def overrides_on_tick(policy) -> bool:
    return type(policy).on_tick is not Policy.on_tick


def argmin_set(vals) -> list[int]:
    mn = min(vals)
    return [i for i, v in enumerate(vals) if v == mn]


def argmax_set(vals) -> list[int]:
    mx = max(vals)
    return [i for i, v in enumerate(vals) if v == mx]


# --------------------------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------------------------

REGISTRY: dict[str, object] = {}     # name -> Policy subclass or _Factory
IMPORT_ERRORS: dict[str, str] = {}   # module name -> error text (filled by policies.load_all)


class _Factory:
    def __init__(self, name, fn, PARAMS, NEEDS):
        self.name, self.fn = name, fn
        self.PARAMS = dict(PARAMS or {})
        self.NEEDS = frozenset(NEEDS or ())
        self.__module__ = getattr(fn, "__module__", None)
        self.__qualname__ = getattr(fn, "__qualname__", repr(fn))

    def __call__(self, ctx):
        return self.fn(ctx)


def _ident(obj):
    return (getattr(obj, "__module__", None), getattr(obj, "__qualname__", None))


def register(name: str, PARAMS: dict | None = None, NEEDS=None) -> Callable:
    """Register a Policy subclass (sets cls.name = name) or a factory fn(ctx) -> Policy."""
    def deco(obj):
        if isinstance(obj, type) and issubclass(obj, Policy):
            if PARAMS is not None:
                obj.PARAMS = dict(PARAMS)
            if NEEDS is not None:
                obj.NEEDS = frozenset(NEEDS)
            entry = obj
            obj.name = name
        elif callable(obj):
            entry = _Factory(name, obj, PARAMS, NEEDS)
        else:
            raise TypeError(f"register({name!r}): expected a Policy subclass or a callable")
        old = REGISTRY.get(name)
        if old is not None and _ident(old) != _ident(entry):
            raise ValueError(f"policy name {name!r} registered twice ({_ident(old)} vs {_ident(entry)})")
        REGISTRY[name] = entry
        return obj
    return deco


def _type_ok(default, value) -> bool:
    if default is None or value is None:
        return True
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, (int, float)):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(default, str):
        return isinstance(value, str)
    if isinstance(default, (list, tuple)):
        return isinstance(value, (list, tuple))
    if isinstance(default, dict):
        return isinstance(value, dict)
    return True


def _warn(msg: str) -> None:
    print(f"[router] warning: {msg}", file=sys.stderr)


def split_params(name: str, params: Mapping | None) -> tuple[dict, dict]:
    """Validate POLICY_PARAMS for policy ``name``; return (router_params, policy_params)."""
    if name not in REGISTRY:
        msg = f"unknown POLICY {name!r}; available: {sorted(REGISTRY)}"
        if IMPORT_ERRORS:
            msg += f"; policy modules that failed to import: {IMPORT_ERRORS}"
        raise ValueError(msg)
    entry = REGISTRY[name]
    params = dict(params or {})
    own = dict(getattr(entry, "PARAMS", {}) or {})
    allowed = set(ROUTER_PARAM_DEFAULTS)
    for e in REGISTRY.values():
        allowed |= set(getattr(e, "PARAMS", {}) or {})
    unknown = sorted(k for k in params if k not in allowed)
    if unknown:
        raise ValueError(f"POLICY_PARAMS has unknown keys {unknown} (policy {name!r})")
    rp = dict(ROUTER_PARAM_DEFAULTS)
    pp = dict(own)
    for k, v in params.items():
        if k in ROUTER_PARAM_DEFAULTS:
            if not _type_ok(ROUTER_PARAM_DEFAULTS[k], v):
                raise ValueError(f"POLICY_PARAMS[{k!r}]={v!r} has wrong type")
            rp[k] = v
        if k in own:
            if not _type_ok(own[k], v):
                raise ValueError(f"POLICY_PARAMS[{k!r}]={v!r} has wrong type for policy {name!r}")
            pp[k] = v
        elif k not in ROUTER_PARAM_DEFAULTS:
            _warn(f"POLICY_PARAMS key {k!r} belongs to another policy; ignored by {name!r}")
    # a policy that declares a reserved key (e.g. kv_capacity_tokens) sees the router value
    for k in own:
        if k in ROUTER_PARAM_DEFAULTS and k not in params:
            pp[k] = rp[k]
    if rp["cache_model"] not in ("lru", "prefix"):
        raise ValueError(f"cache_model must be 'lru' or 'prefix', got {rp['cache_model']!r}")
    if rp["tie_break"] not in ("random", "first"):
        raise ValueError(f"tie_break must be 'random' or 'first', got {rp['tie_break']!r}")
    return rp, pp


def parse_q_cap(q_cap) -> float | None:
    if q_cap is None or (isinstance(q_cap, str) and not q_cap.strip()):
        return None
    try:
        v = float(q_cap)
    except (TypeError, ValueError):
        raise ValueError(f"Q_CAP must be a number, got {q_cap!r}")
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"Q_CAP must be a positive finite number, got {q_cap!r}")
    return v


def make_policy(name: str, *, n_workers: int, params: Mapping | None = None, cost=None,
                control_period_s: float = 30.0, q_cap=None, rng: random.Random | None = None):
    """Construct a registered policy. ``q_cap`` may be a float or the raw Q_CAP string."""
    rp, pp = split_params(name, params)
    entry = REGISTRY[name]
    qc = parse_q_cap(q_cap)
    if "q_cap" in getattr(entry, "NEEDS", frozenset()) and qc is None:
        raise ValueError(f"policy {name!r} requires Q_CAP")
    if cost is None:
        from cost_model import load_cost_model
        cost = load_cost_model()
    ctx = PolicyContext(n_workers=n_workers, params=pp, cost=cost, router_params=rp,
                        control_period_s=float(control_period_s), q_cap=qc,
                        rng=rng if rng is not None else random.Random(rp["tie_seed"]),
                        tie_break=rp["tie_break"])
    pol = entry(ctx)
    if not getattr(pol, "name", ""):
        pol.name = name
    return pol


# --------------------------------------------------------------------------------------------
# One routing decision (synchronous by construction: no await possible)
# --------------------------------------------------------------------------------------------


def _r3(x: float) -> float:
    return round(x, 3) + 0.0


def route_once(state: State, policy, req: Req, now: float, perf_ns=None):
    """begin + pick + snapshot + dispatch. Returns (ticket, decision_record)."""
    import time
    clock = perf_ns or time.perf_counter_ns
    t0 = clock()
    state.begin(req)
    w = policy.pick(req, state, now)
    if isinstance(w, bool) or not isinstance(w, int) or not (0 <= w < state.n_workers):
        state._memo = None
        raise RuntimeError(f"policy {policy.name!r} returned invalid worker {w!r}")
    matched = state.matched_vec(req)
    est = state.est_vec(req)
    inf = list(state.in_flight)
    pend = list(state.pending_ms)
    ticket = state.dispatch(req, w)
    t1 = clock()
    rec = {"type": "decision", "ts": now, "req_id": req.req_id, "key": req.key,
           "policy": policy.name, "worker": w, "n": req.n, "matched": matched,
           "est": [_r3(x) for x in est], "in_flight": inf,
           "pending_ms": [_r3(x) for x in pend],
           "decision_us": round((t1 - t0) / 1000, 1)}
    return ticket, rec
