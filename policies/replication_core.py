"""Pure planning functions shared by P7 / P8 / P9 and tools/check_kb.py.

Plan 03 task A (rate -> admission -> k_b -> sticky LPT) and task C (P9's waiting-time
estimator W, cold / displacement cost terms, replica decision).

Nothing here reads a clock, an environment variable or a random number generator, so
the router and the offline checker run exactly the same code.

Interpretations (plan 03 §3.0) implemented here, all switchable through POLICY_PARAMS:
  I1 admission budget, I2 q_cap_by_len, I3 LPT weight, I4 per-replica LPT jobs,
  I5 sticky placement, I6 shrink drops the tail, I10 ceil(u - 1e-9),
  I11 P9 only vetoes P7's replicas, I12 M/G/1 estimator, I13 "rhs == 0 or lhs > rhs",
  I14 cold cost = prefill_ms(n_b, 0), I15 per-key LHS (system LHS logged), I16 Che model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Callable, Mapping

EPS_CEIL = 1e-9
DEFAULT_Q_LEN = 256

PrefillFn = Callable[[int, int], float]


def v0_prefill_ms(n: int, c: int) -> float:
    """Reference copy of the contract's cost model (00_contracts §1, coefficients frozen).

    The router injects cost_model.prefill_ms; this copy is used by the unit tests and as
    the fallback in tools/check_kb.py when cost_model.py cannot be loaded.
    """
    m = n - c
    floor = 28 + 0.0018 * n
    compute = 5 + 0.067 * m + 0.0000036 * (m * c + m * m / 2)
    return max(floor, compute)


# --------------------------------------------------------------------------- params

# Task E table. Keys shared by P7 / P8 / P9.
COMMON_DEFAULTS: dict[str, object] = {
    "seed": None,               # None -> use the router's tie_seed rng (ctx.rng)
    "k_max": None,              # None -> n_workers
    "q_cap_by_len": None,       # {"512": x, "8192": y}
    "admit_budget": 1.0,        # None -> unlimited
    "admit_min_count": 1,
    "admit_max_keys": None,
    "rate_window_periods": 1,
    "min_period_frac": 0.5,
    "sticky": True,
    "lpt_weight": "lambda_s",   # lambda_s | lambda | u
    "idle_metric": "in_flight",  # in_flight | pending_ms | est
    "bootstrap": "p2c",         # p2c | hash
}

# P9-only keys. kv_capacity_tokens is a router-level reserved key (plan 02 T4.3) and is
# read from params or ctx.router_params, so it is not listed here.
P9_DEFAULTS: dict[str, object] = {
    "theta": 1.0,
    "cost_term": "cold",        # cold | displacement | cold+displacement
    "cold_cost_mode": "prefix",  # prefix | marginal
    "junk": True,
    "rho_max": 0.95,
}

LPT_WEIGHTS = ("lambda_s", "lambda", "u")
IDLE_METRICS = ("in_flight", "pending_ms", "est")
BOOTSTRAPS = ("p2c", "hash")
COST_TERMS = ("cold", "displacement", "cold+displacement")
COLD_MODES = ("prefix", "marginal")


@dataclass
class PlannerConfig:
    n_workers: int
    period_s: float
    q_cap: float
    prefill_ms: PrefillFn = v0_prefill_ms
    q_cap_by_len: dict[int, float] | None = None
    k_max: int | None = None
    admit_budget: float | None = 1.0
    admit_min_count: int = 1
    admit_max_keys: int | None = None
    sticky: bool = True
    lpt_weight: str = "lambda_s"
    theta: float = 1.0
    cost_term: str = "cold"
    cold_cost_mode: str = "prefix"
    kv_capacity_tokens: float | None = None
    junk: bool = True
    rho_max: float = 0.95
    q_len: int = DEFAULT_Q_LEN

    def __post_init__(self) -> None:
        if self.n_workers < 1:
            raise ValueError("n_workers must be >= 1")
        if not (self.q_cap and self.q_cap > 0):
            raise ValueError("q_cap must be a positive number (Q_CAP is required for P7-P9)")
        if self.period_s <= 0:
            raise ValueError("period_s must be > 0")
        if self.q_cap_by_len:
            self.q_cap_by_len = {int(k): float(v) for k, v in self.q_cap_by_len.items()
                                 if v is not None}
            if any(v <= 0 for v in self.q_cap_by_len.values()):
                raise ValueError("q_cap_by_len values must be > 0")
        else:
            self.q_cap_by_len = None
        if self.lpt_weight not in LPT_WEIGHTS:
            raise ValueError(f"lpt_weight must be one of {LPT_WEIGHTS}")
        if self.cost_term not in COST_TERMS:
            raise ValueError(f"cost_term must be one of {COST_TERMS}")
        if self.cold_cost_mode not in COLD_MODES:
            raise ValueError(f"cold_cost_mode must be one of {COLD_MODES}")
        if "displacement" in self.cost_term and not self.kv_capacity_tokens:
            raise ValueError("cost_term with displacement requires kv_capacity_tokens")
        if not (0 < self.rho_max < 1):
            raise ValueError("rho_max must be in (0, 1)")
        if self.theta < 0:
            raise ValueError("theta must be >= 0")
        if self.k_max is not None and self.k_max < 1:
            raise ValueError("k_max must be >= 1")

    @property
    def k_cap(self) -> int:
        return self.n_workers if self.k_max is None else min(self.k_max, self.n_workers)

    @classmethod
    def from_params(cls, *, n_workers: int, period_s: float, q_cap: float,
                    prefill_ms: PrefillFn, params: Mapping | None = None,
                    kv_capacity_tokens: float | None = None,
                    q_len: int = DEFAULT_Q_LEN) -> "PlannerConfig":
        p = {**COMMON_DEFAULTS, **P9_DEFAULTS, **(params or {})}
        kv = p.get("kv_capacity_tokens", None)
        if kv is None:
            kv = kv_capacity_tokens
        return cls(
            n_workers=int(n_workers), period_s=float(period_s), q_cap=q_cap,
            prefill_ms=prefill_ms, q_cap_by_len=p["q_cap_by_len"],
            k_max=None if p["k_max"] is None else int(p["k_max"]),
            admit_budget=None if p["admit_budget"] is None else float(p["admit_budget"]),
            admit_min_count=int(p["admit_min_count"]),
            admit_max_keys=None if p["admit_max_keys"] is None else int(p["admit_max_keys"]),
            sticky=bool(p["sticky"]), lpt_weight=str(p["lpt_weight"]),
            theta=float(p["theta"]), cost_term=str(p["cost_term"]),
            cold_cost_mode=str(p["cold_cost_mode"]),
            kv_capacity_tokens=None if kv is None else float(kv),
            junk=bool(p["junk"]), rho_max=float(p["rho_max"]), q_len=int(q_len),
        )


# --------------------------------------------------------------------------- stats

@dataclass
class KeyStat:
    key: str
    count: int
    lam: float
    n_prefix: int
    n_total: int
    s_hot_ms: float
    u: float
    w_obs_ms: float | None = None


def q_cap_for(n_prefix: int, cfg: PlannerConfig) -> float:
    """I2: exact match in q_cap_by_len, else the nearest length in log space, else scalar."""
    table = cfg.q_cap_by_len
    if not table:
        return float(cfg.q_cap)
    if n_prefix in table:
        return table[n_prefix]
    if n_prefix <= 0:
        return table[min(table)]
    best = min(table, key=lambda L: (abs(math.log(n_prefix) - math.log(L)), L))
    return table[best]


def make_stat(key: str, lam: float, n_prefix: int, n_total: int, cfg: PlannerConfig,
              count: int | None = None, w_obs_ms: float | None = None) -> KeyStat:
    n_total = int(n_total)
    if not n_prefix:
        n_prefix = max(n_total - cfg.q_len, 0)
    n_prefix = int(min(n_prefix, n_total))
    s_hot = float(cfg.prefill_ms(n_total, n_prefix))
    if count is None:
        count = int(round(lam * cfg.period_s))
    return KeyStat(key=key, count=int(count), lam=float(lam), n_prefix=n_prefix,
                   n_total=n_total, s_hot_ms=s_hot, u=float(lam) / q_cap_for(n_prefix, cfg),
                   w_obs_ms=w_obs_ms)


def build_stats(counts: Mapping[str, int], sum_n: Mapping[str, int],
                last_prefix: Mapping[str, int], elapsed_s: float, cfg: PlannerConfig,
                obs_wait_sum: Mapping[str, float] | None = None) -> list[KeyStat]:
    """A2: one KeyStat per key with count > 0, sorted by key."""
    if elapsed_s <= 0:
        raise ValueError("elapsed_s must be > 0")
    out = []
    for key in sorted(counts):
        c = counts[key]
        if c <= 0:
            continue
        n_total = int(round(sum_n.get(key, 0) / c))
        w_obs = None
        if obs_wait_sum is not None and key in obs_wait_sum:
            w_obs = obs_wait_sum[key] / c
        out.append(make_stat(key, c / elapsed_s, last_prefix.get(key, 0) or 0, n_total, cfg,
                             count=c, w_obs_ms=w_obs))
    return out


# --------------------------------------------------------------------------- admission / k

def admit(stats: list[KeyStat], cfg: PlannerConfig) -> tuple[list[str], list[str]]:
    """A3. Returns (admitted in admission order, not admitted). Prefix rule: after the
    first key that does not fit, nothing else is admitted. The first key always is."""
    cands = sorted((s for s in stats if s.count >= cfg.admit_min_count),
                   key=lambda s: (-s.lam, s.key))
    budget = math.inf if cfg.admit_budget is None else cfg.admit_budget * cfg.n_workers
    admitted: list[str] = []
    cum = 0.0
    for s in cands:
        if admitted and (cum + s.u > budget + 1e-9
                         or (cfg.admit_max_keys is not None
                             and len(admitted) >= cfg.admit_max_keys)):
            break
        admitted.append(s.key)
        cum += s.u
    adm = set(admitted)
    not_admitted = sorted((s for s in stats if s.key not in adm), key=lambda s: (-s.lam, s.key))
    return admitted, [s.key for s in not_admitted]


def k_target_u(u: float, cfg: PlannerConfig) -> int:
    return min(cfg.k_cap, max(1, math.ceil(u - EPS_CEIL)))


def k_target(s: KeyStat, cfg: PlannerConfig) -> int:
    """A4: min(k_max, R, max(1, ceil(u - 1e-9)))."""
    return k_target_u(s.u, cfg)


def lpt_weights(stats_by_key: Mapping[str, KeyStat], keys, cfg: PlannerConfig) -> dict[str, float]:
    out = {}
    for b in keys:
        s = stats_by_key[b]
        if cfg.lpt_weight == "lambda_s":
            out[b] = s.lam * s.s_hot_ms
        elif cfg.lpt_weight == "lambda":
            out[b] = s.lam
        else:
            out[b] = s.u
    return out


def lpt_place(admitted: list[str], k: Mapping[str, int], weight: Mapping[str, float],
              home: Mapping[str, list[int]], cfg: PlannerConfig
              ) -> tuple[dict[str, list[int]], list[float]]:
    """A5: sticky LPT. Each replica is a job of size weight/k; jobs go largest first to the
    least-loaded worker that does not hold the key yet (ties -> lowest index)."""
    R = cfg.n_workers
    table: dict[str, list[int]] = {}
    load = [0.0] * R
    jobs = []
    for b in admitted:
        kb = k[b]
        prev = list(home.get(b, [])) if cfg.sticky else []
        keep = []
        for w in prev:                      # defensive: drop out-of-range / duplicate ids
            if 0 <= w < R and w not in keep:
                keep.append(w)
        keep = keep[:kb]
        table[b] = keep
        size = weight[b] / kb
        for w in keep:
            load[w] += size
        for j in range(kb - len(keep)):
            jobs.append((size, b, j))
    jobs.sort(key=lambda x: (-x[0], x[1], x[2]))
    for size, b, _j in jobs:
        have = table[b]
        w = min((i for i in range(R) if i not in have), key=lambda i: (round(load[i], 9), i))
        have.append(w)
        load[w] += size
    return table, load


# --------------------------------------------------------------------------- W estimator (C1)

@dataclass
class NonAdmitted:
    lam: float = 0.0        # Λ_na
    lam_s: float = 0.0      # Σ λ s   (s in seconds)
    lam_s2: float = 0.0     # Σ λ s²
    lam_N: float = 0.0      # Σ λ N   (tokens/s)


def non_admitted_summary(stats_by_key: Mapping[str, KeyStat], admitted) -> NonAdmitted:
    adm = set(admitted)
    na = NonAdmitted()
    for b in sorted(stats_by_key):
        if b in adm:
            continue
        s = stats_by_key[b]
        sec = s.s_hot_ms / 1000.0
        na.lam += s.lam
        na.lam_s += s.lam * sec
        na.lam_s2 += s.lam * sec * sec
        na.lam_N += s.lam * s.n_total
    return na


def wq_from(rho: float, a: float, cfg: PlannerConfig) -> float:
    """P-K mean wait [ms]; fluid continuation above rho_max (continuous, increasing)."""
    if rho < cfg.rho_max:
        return 1000.0 * a / (2.0 * (1.0 - rho))
    return 1000.0 * (a / (2.0 * (1.0 - cfg.rho_max)) + (rho - cfg.rho_max) * cfg.period_s / 2.0)


def worker_load_terms(table: Mapping[str, list[int]], stats_by_key: Mapping[str, KeyStat],
                      na: NonAdmitted, cfg: PlannerConfig):
    R = cfg.n_workers
    rho = [na.lam_s / R] * R
    a = [na.lam_s2 / R] * R
    arr = [na.lam / R] * R
    for b in sorted(table):
        ws = table[b]
        if not ws:
            continue
        s = stats_by_key[b]
        lw = s.lam / len(ws)
        sec = s.s_hot_ms / 1000.0
        for w in ws:
            rho[w] += lw * sec
            a[w] += lw * sec * sec
            arr[w] += lw
    return rho, a, arr


def worker_wq(table, stats_by_key, na: NonAdmitted, cfg: PlannerConfig) -> list[float]:
    rho, a, _ = worker_load_terms(table, stats_by_key, na, cfg)
    return [wq_from(rho[w], a[w], cfg) for w in range(cfg.n_workers)]


def key_wait(table, wq: list[float], b: str) -> float:
    ws = table[b]
    return sum(wq[w] for w in ws) / len(ws)


def system_wait_rate(table, stats_by_key, na, cfg) -> tuple[float, list[float]]:
    """Σ_w arrivals_w · Wq_w  [ms per second], plus the Wq vector."""
    rho, a, arr = worker_load_terms(table, stats_by_key, na, cfg)
    wq = [wq_from(rho[w], a[w], cfg) for w in range(cfg.n_workers)]
    return sum(arr[w] * wq[w] for w in range(cfg.n_workers)), wq


# --------------------------------------------------------------------------- costs (C2)

def cold_cost_ms(s: KeyStat, cfg: PlannerConfig) -> float:
    if cfg.cold_cost_mode == "prefix":
        return float(cfg.prefill_ms(s.n_prefix, 0))
    return float(cfg.prefill_ms(s.n_total, 0) - cfg.prefill_ms(s.n_total, s.n_prefix))


def che_tau(items: list[tuple[int, float]], junk_rate: float, K: float) -> float:
    """Characteristic time of an LRU cache of K tokens (Che approximation).

    items: (n_b prefix tokens, request rate on this worker). Root of
    f(τ) = Σ n_b (1 - exp(-λ τ)) + junk_rate · τ = K, or +inf if everything fits."""
    reach = sum(n for n, lam in items if lam > 0)
    if junk_rate <= 0 and reach <= K:
        return math.inf

    def f(t: float) -> float:
        return sum(n * (1.0 - math.exp(-lam * t)) for n, lam in items if lam > 0) + junk_rate * t

    hi = 1.0
    while f(hi) < K:
        hi *= 2.0
        if hi > 1e15:
            return math.inf
    lo = 0.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if f(mid) < K:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def displacement_D(table, stats_by_key, na: NonAdmitted, cfg: PlannerConfig
                   ) -> tuple[float, list[float]]:
    """D(P) = Σ_w miss_w [ms per period] and the per-worker τ_w."""
    K = float(cfg.kv_capacity_tokens)
    R = cfg.n_workers
    per_w: list[list[tuple[KeyStat, float]]] = [[] for _ in range(R)]
    for b in sorted(table):
        ws = table[b]
        if not ws:
            continue
        s = stats_by_key[b]
        for w in ws:
            per_w[w].append((s, s.lam / len(ws)))
    total = 0.0
    taus = []
    for w in range(R):
        junk = 0.0
        if cfg.junk:
            junk = sum(lw * (s.n_total - s.n_prefix) for s, lw in per_w[w]) + na.lam_N / R
        tau = che_tau([(s.n_prefix, lw) for s, lw in per_w[w]], junk, K)
        taus.append(tau)
        if math.isinf(tau):
            continue
        miss = 0.0
        for s, lw in per_w[w]:
            delta = cfg.prefill_ms(s.n_total, 0) - cfg.prefill_ms(s.n_total, s.n_prefix)
            miss += lw * math.exp(-lw * tau) * delta
        total += cfg.period_s * miss
    return total, taus


# --------------------------------------------------------------------------- k decisions

def decide_k_p7(admitted, kt, weight, home, stats_by_key, cfg):
    """P7 / P8: k_b = k_target_b (P8 gets k_max = 1 through cfg)."""
    return {b: kt[b] for b in admitted}, []


def _r(x, nd=6):
    if x is None:
        return None
    if isinstance(x, float) and math.isinf(x):
        return None
    return round(float(x), nd)


def decide_k_ours(admitted, kt, weight, home, stats_by_key, cfg):
    """C3: start from the replicas that already exist (warm), then ask the inequality
    λ_b·T·(W^k − W^{k+1}) > θ·C for each replica P7 would add; stop at the first veto."""
    na = non_admitted_summary(stats_by_key, admitted)
    k = {}
    for b in admitted:
        existing = len(home.get(b, [])) if cfg.sticky else 0
        k[b] = min(kt[b], max(1, existing))
    decisions = []
    T = cfg.period_s
    for b in admitted:
        while k[b] < kt[b]:
            t0, _ = lpt_place(admitted, k, weight, home, cfg)
            k1 = dict(k)
            k1[b] += 1
            t1, _ = lpt_place(admitted, k1, weight, home, cfg)
            sys0, wq0 = system_wait_rate(t0, stats_by_key, na, cfg)
            sys1, wq1 = system_wait_rate(t1, stats_by_key, na, cfg)
            W0 = key_wait(t0, wq0, b)
            W1 = key_wait(t1, wq1, b)
            s = stats_by_key[b]
            lhs = s.lam * T * (W0 - W1)
            lhs_sys = T * (sys0 - sys1)
            cold = cold_cost_ms(s, cfg)
            disp = None
            if cfg.kv_capacity_tokens:
                d0, _ = displacement_D(t0, stats_by_key, na, cfg)
                d1, _ = displacement_D(t1, stats_by_key, na, cfg)
                disp = max(0.0, d1 - d0)
            if cfg.cost_term == "cold":
                cost = cold
            elif cfg.cost_term == "displacement":
                cost = disp
            else:
                cost = cold + disp
            rhs = cfg.theta * cost
            if rhs == 0:
                accept, reason = True, "zero_cost"
            elif lhs <= 0:
                accept, reason = False, "nonpositive_benefit"
            elif lhs > rhs:
                accept, reason = True, "benefit_gt_cost"
            else:
                accept, reason = False, "cost_ge_benefit"
            decisions.append({
                "key": b, "k_from": k[b], "k_to": k1[b],
                "T_before": list(t0[b]), "T_after": list(t1[b]),
                "new_workers": [w for w in t1[b] if w not in t0[b]],
                "lam": _r(s.lam), "n_prefix": s.n_prefix,
                "W_before_ms": _r(W0), "W_after_ms": _r(W1),
                "lhs_ms": _r(lhs), "lhs_system_ms": _r(lhs_sys),
                "cold_ms": _r(cold), "disp_ms": _r(disp),
                "cost_term": cfg.cost_term, "cost_ms": _r(cost), "theta": cfg.theta,
                "rhs_ms": _r(rhs), "accept": accept, "reason": reason,
            })
            if accept:
                k = k1
            else:
                break
    return k, decisions


# --------------------------------------------------------------------------- period plan (A6)

@dataclass
class Plan:
    admitted: list[str]
    not_admitted: list[str]
    k_target: dict[str, int]
    k: dict[str, int]
    table: dict[str, list[int]]
    load: list[float]
    added: list[dict] = field(default_factory=list)
    dropped: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    wq_ms: list[float] = field(default_factory=list)
    stats: dict[str, KeyStat] = field(default_factory=dict)


def plan_period(stats: list[KeyStat], home: Mapping[str, list[int]],
                prev_table: Mapping[str, list[int]], cfg: PlannerConfig,
                decide_k=decide_k_p7) -> Plan:
    """A6. Does not modify `home`; the caller sets home[b] = table[b] for admitted keys."""
    stats_by_key = {s.key: s for s in stats}
    admitted, not_admitted = admit(stats, cfg)
    kt = {b: k_target(stats_by_key[b], cfg) for b in admitted}
    weight = lpt_weights(stats_by_key, admitted, cfg)
    k, decisions = decide_k(admitted, kt, weight, home, stats_by_key, cfg)
    table, load = lpt_place(admitted, k, weight, home, cfg)
    added, dropped = [], []
    for b in admitted:
        prev = list(home.get(b, []))
        for w in table[b]:
            if w not in prev:
                kind = "primary" if (not prev and w == table[b][0]) else "replica"
                added.append({"key": b, "worker": w, "kind": kind})
        for w in prev:
            if w not in table[b]:
                dropped.append({"key": b, "worker": w, "reason": "shrink"})
    adm = set(admitted)
    for b in sorted(prev_table):
        if b not in adm:
            for w in prev_table[b]:
                dropped.append({"key": b, "worker": w, "reason": "deadmit"})
    na = non_admitted_summary(stats_by_key, admitted)
    wq = worker_wq(table, stats_by_key, na, cfg)
    return Plan(admitted=admitted, not_admitted=not_admitted, k_target=kt, k=k, table=table,
                load=load, added=added, dropped=dropped, decisions=decisions, wq_ms=wq,
                stats=stats_by_key)


def adopt(home: dict[str, list[int]], plan: Plan) -> None:
    """Update the sticky home map after a plan is adopted (admitted keys only)."""
    for b in plan.admitted:
        home[b] = list(plan.table[b])


def stat_dict(s: KeyStat) -> dict:
    return asdict(s)
