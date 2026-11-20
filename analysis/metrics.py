"""T3-T5: per-run metrics, prediction error (E4), sweep-level max sustainable QPS."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

INF = float("inf")


def pctl(x, p: float) -> float:
    """Nearest-rank percentile (= numpy method='inverted_cdf'); x may contain +inf. NaN if empty."""
    xs = sorted(float(v) for v in x)
    n = len(xs)
    if n == 0:
        return math.nan
    k = min(n, max(1, math.ceil(p * n - 1e-9)))
    return xs[k - 1]


def _mean(x) -> float:
    x = list(x)
    return float(np.mean(x)) if x else math.nan


def _ratio_max_mean(v) -> float:
    v = np.asarray(v, dtype=float)
    s = v.sum()
    return float(v.max() / v.mean()) if len(v) and s > 0 else math.nan


def gap2(est) -> float:
    s = sorted(est)
    return s[1] - s[0] if len(s) >= 2 else math.nan


# ----------------------------------------------------------------------------- control rows

def control_keys(c: dict) -> list[dict]:
    """Admitted keys of a control row. Plan 03 task D uses 'keys'; plan 06 Q1 draft used 'admitted'."""
    ks = c.get("keys")
    if ks is None:
        ks = c.get("admitted") or []
    return [k for k in ks if isinstance(k, dict)]


def control_replicas(c: dict) -> list[dict]:
    """New replicas of a control row: plan 03 'added' with kind == 'replica' (fallback: 'new_replicas')."""
    if "added" in c:
        return [a for a in (c.get("added") or []) if isinstance(a, dict) and a.get("kind") == "replica"]
    return [a for a in (c.get("new_replicas") or []) if isinstance(a, dict)]


def control_decisions(c: dict) -> list[dict]:
    d = c.get("decisions")
    if d is None:
        d = c.get("replicate_checks") or []
    return [x for x in d if isinstance(x, dict)]


def decision_accepted(d: dict) -> bool:
    return bool(d.get("accept", d.get("accepted", False)))


# ----------------------------------------------------------------------------- run metrics

def run_metrics(run, work_model, router_model, slo_ms: float, q_len: int, cold_frac: float = 0.5) -> dict:
    """Computes plan 06 T3 / T4.1 metrics on run.csv / run.aligned (which already carry is_warmup).
    Adds derived columns to run.aligned. Returns the metrics dict."""
    c = run.csv
    al = run.aligned
    R = int(run.cfg.get("n_workers", 3))
    m: dict = {}
    post = c[~c["is_warmup"]]
    n_post = len(post)
    m["n_rows"] = len(c)
    m["n_warmup"] = int(c["is_warmup"].sum())
    m["n_post"] = n_post
    m["n_failed_all"] = int(c["fail"].sum())
    m["n_failed_post"] = int(post["fail"].sum())

    # T3.1 TTFT: failed requests are +inf in percentiles
    y_all = [INF if f else y for f, y in zip(post["fail"], post["ttft_ms"])]
    for p, name in ((0.99, "p99"), (0.95, "p95"), (0.90, "p90"), (0.50, "p50")):
        m[f"{name}_ttft_ms"] = pctl(y_all, p)
    m["mean_ttft_ok_ms"] = _mean(post.loc[~post["fail"], "ttft_ms"])
    m["n_tail"] = n_post - math.ceil(0.99 * n_post) if n_post else 0
    m["slo_viol_rate"] = (sum(1 for v in y_all if v > slo_ms) / n_post) if n_post else math.nan

    # T3.2 KV hit
    pok = post[post["ok"]]
    m["n_usage_missing"] = int(((~post["fail"]) & (~post["usage_ok"])).sum())
    sn = pok["prompt_tokens"].sum()
    m["kv_hit_pct"] = 100.0 * pok["cached_tokens"].sum() / sn if sn > 0 else math.nan
    L = post["prefix_len"].fillna(0)
    m["kv_hit_ceiling_pct"] = 100.0 * L.sum() / (L + q_len).sum() if n_post else math.nan
    Lok = pok["prefix_len"].fillna(0)
    m["kv_hit_prefix_pct"] = (100.0 * np.minimum(pok["cached_tokens"], Lok).sum() / Lok.sum()
                              if Lok.sum() > 0 else math.nan)
    m["cached_all_zero"] = bool(len(c[c["ok"]]) > 0 and (c.loc[c["ok"], "cached_tokens"] == 0).all())

    # ---- router-side (aligned) quantities
    if al is None or al.empty:
        return m
    al["is_warmup"] = al["is_warmup"].astype(bool)
    al["est_chosen"] = [e[w] for e, w in zip(al["est"], al["worker"])]
    al["matched_chosen"] = [mm[w] for mm, w in zip(al["matched"], al["worker"])]
    al["inflight_chosen"] = [x[w] for x, w in zip(al["in_flight"], al["worker"])]
    al["pending_chosen"] = [x[w] for x, w in zip(al["pending_ms"], al["worker"])]
    al["gap2"] = [gap2(e) for e in al["est"]]
    pm = al[~al["is_warmup"]]
    pmok = pm[pm["ok"]]

    # T3.3 imbalance (work = prefill_ms_v0(n, c) with measured c; imputed from router belief otherwise)
    work = np.where(al["ok"], work_model(al["prompt_tokens"].fillna(0), al["cached_tokens"].fillna(0)),
                    work_model(al["n_dec"], al["matched_chosen"]))
    al["work_ms"] = work
    belief = work_model(al["n_dec"], al["matched_chosen"])
    uncached = np.where(al["ok"], al["prompt_tokens"].fillna(0) - al["cached_tokens"].fillna(0),
                        al["n_dec"] - al["matched_chosen"])
    W = np.zeros(R)
    Wtok = np.zeros(R)
    Wcnt = np.zeros(R)
    Wbel = np.zeros(R)
    pmask = (~al["is_warmup"]).to_numpy()
    for w, wk, ut, bl, keep in zip(al["worker"], work, uncached, belief, pmask):
        if keep:
            W[w] += wk
            Wtok[w] += ut
            Wcnt[w] += 1
            Wbel[w] += bl
    m["n_work_imputed"] = int((~pm["ok"]).sum())
    m["imbalance"] = _ratio_max_mean(W)
    m["imbalance_uncached_tok"] = _ratio_max_mean(Wtok)
    m["imbalance_req_count"] = _ratio_max_mean(Wcnt)
    m["imbalance_router_belief"] = _ratio_max_mean(Wbel)
    m["work_ms_per_worker"] = json.dumps([round(float(x), 7) for x in W])
    m["req_per_worker"] = json.dumps([int(x) for x in Wcnt])
    m["dec_per_worker_all"] = json.dumps(np.bincount(al["worker"], minlength=R).tolist())

    # T3.4 cold-start classification (state replayed from the first request; counted on post only)
    cold_stats = classify_cold(al, cold_frac)
    m.update(cold_stats)
    cold_post = al[(~al["is_warmup"]) & al["ok"] & al["is_cold"]]
    m["cold_work_ms"] = float(cold_post["work_ms"].sum())
    m["cold_ttft_sum_ms"] = float(cold_post["ttft_ms"].sum())
    m["cold_zero_count"] = int(((~al["is_warmup"]) & al["ok"] & (al["cached_tokens"] == 0)).sum())
    m["repl_observed"] = int(((~al["is_warmup"]) & al["is_new_placement"]).sum())

    # replication from control rows (P7-P9)
    ts_wu = float(pm["ts"].min()) if len(pm) else INF
    ctrls = run.controls
    post_ctrls = [x for x in ctrls if float(x.get("ts", 0.0)) >= ts_wu]
    m["n_control_rows"] = len(ctrls)
    m["n_control_periods"] = len(post_ctrls)
    if ctrls:
        m["repl_planned"] = int(sum(len(control_replicas(x)) for x in post_ctrls))
        ks = [int(k.get("k", 1)) for x in ctrls for k in control_keys(x)]
        m["max_k"] = max(ks) if ks else 1
        decs = [d for x in ctrls for d in control_decisions(x)]
        if decs:
            m["p9_n_checks"] = len(decs)
            m["p9_reject_frac"] = sum(1 for d in decs if not decision_accepted(d)) / len(decs)
    else:
        m["repl_planned"] = math.nan
        m["max_k"] = math.nan

    # T3.5 routing overhead
    dms = (pm["decision_us"] / 1000.0).tolist()
    m["decision_ms_mean"] = _mean(dms)
    m["decision_ms_p50"] = pctl(dms, 0.50)
    m["decision_ms_p99"] = pctl(dms, 0.99)
    m["decision_ms_max"] = max(dms) if dms else math.nan

    # T4 prediction error
    m.update(prediction_error(al, router_model))

    # lag (load generator keeping up)
    if run.t0_hat is not None:
        al["lag_ms"] = (al["ts"] - al["t"] - run.t0_hat) * 1000.0
        m["lag_ms_p99"] = pctl(al["lag_ms"].tolist(), 0.99)

    # LRU simulation diagnostic (all policies)
    return m


def classify_cold(al: pd.DataFrame, cold_frac: float) -> dict:
    placed: dict = {}
    first_done: dict = {}
    is_cold, is_new, cls = [], [], []
    counts = {"first_touch": 0, "new_placement": 0, "concurrent_miss": 0, "evict_miss": 0, "impossible_hit": 0}
    for r in al.itertuples(index=False):
        key, w = r.key, int(r.worker)
        new_pl = key in placed and w not in placed[key]
        is_new.append(new_pl)
        c_ = None
        if r.ok:
            L = r.prefix_len if r.prefix_len == r.prefix_len else 0.0
            cold = r.cached_tokens < cold_frac * L
            if cold:
                if key not in placed:
                    c_ = "first_touch"
                elif new_pl:
                    c_ = "new_placement"
                elif (key, w) not in first_done or r.ts < first_done[(key, w)]:
                    c_ = "concurrent_miss"
                else:
                    c_ = "evict_miss"
            elif key not in placed or w not in placed[key]:
                c_ = "impossible_hit"
            is_cold.append(bool(cold))
        else:
            is_cold.append(False)
        cls.append(c_)
        if c_ is not None and not r.is_warmup:
            counts[c_] += 1
        placed.setdefault(key, set()).add(w)
        if not r.fail and r.ttft_ms == r.ttft_ms:
            fd = r.ts + r.ttft_ms / 1000.0
            if fd < first_done.get((key, w), INF):
                first_done[(key, w)] = fd
    al["is_cold"] = is_cold
    al["is_new_placement"] = is_new
    al["cold_class"] = cls
    return {
        "cold_count": counts["first_touch"] + counts["new_placement"] + counts["concurrent_miss"]
        + counts["evict_miss"],
        "cold_first_touch": counts["first_touch"],
        "cold_new_placement": counts["new_placement"],
        "cold_concurrent_miss": counts["concurrent_miss"],
        "cold_evict_miss": counts["evict_miss"],
        "impossible_hit": counts["impossible_hit"],
    }


def _err_block(pred, y, gaps, prefix: str) -> dict:
    out = {}
    pred = np.asarray(pred, dtype=float)
    y = np.asarray(y, dtype=float)
    keep = np.isfinite(pred) & np.isfinite(y) & (y > 0)
    pred, y = pred[keep], y[keep]
    if len(y) == 0:
        return out
    e = pred - y
    ae = np.abs(e)
    p90 = pctl(ae.tolist(), 0.90)
    out[f"mape{prefix}_pct"] = float(100.0 * np.mean(ae / y))
    out[f"p90_abs_err{prefix}_ms"] = p90
    out[f"wmape{prefix}_pct"] = float(100.0 * ae.sum() / y.sum())
    out[f"bias{prefix}_ms"] = float(np.mean(e))
    out[f"med_signed_err{prefix}_ms"] = float(np.median(e))
    g = np.asarray(gaps, dtype=float)
    g = g[np.isfinite(g)]
    out[f"noise_frac{prefix}_pct"] = float(100.0 * np.mean(g < p90)) if len(g) else math.nan
    out[f"n_err{prefix}"] = int(len(y))
    return out


def prediction_error(al: pd.DataFrame, router_model) -> dict:
    pm = al[~al["is_warmup"]]
    pmok = pm[pm["ok"]]
    out = {}
    if pmok.empty:
        return out
    out.update(_err_block(pmok["est_chosen"], pmok["ttft_ms"], pm["gap2"], ""))
    g = pm["gap2"].to_numpy(dtype=float)
    out["tie_frac_pct"] = float(100.0 * np.mean(g <= 1e-9)) if len(g) else math.nan
    y = pmok["ttft_ms"].to_numpy(dtype=float)
    ape = np.abs(pmok["est_chosen"].to_numpy(dtype=float) - y) / y
    idle = (pmok["inflight_chosen"] == 0).to_numpy()
    out["mape_idle_pct"] = float(100.0 * ape[idle].mean()) if idle.any() else math.nan
    out["mape_busy_pct"] = float(100.0 * ape[~idle].mean()) if (~idle).any() else math.nan
    cold = pmok["is_cold"].to_numpy(dtype=bool)
    out["mape_cold_pct"] = float(100.0 * ape[cold].mean()) if cold.any() else math.nan
    out["mape_hot_pct"] = float(100.0 * ape[~cold].mean()) if (~cold).any() else math.nan
    mism = (np.abs(pmok["matched_chosen"] - pmok["cached_tokens"]) > 64).to_numpy()
    out["belief_mismatch_pct"] = float(100.0 * mism.mean())
    oracle = pmok["pending_chosen"].to_numpy(dtype=float) + router_model(
        pmok["prompt_tokens"].to_numpy(dtype=float), pmok["cached_tokens"].to_numpy(dtype=float))
    out["mape_oracle_cache_pct"] = float(100.0 * np.mean(np.abs(oracle - y) / y))
    consistent = idle & ~mism
    out["offset_idle_ms"] = (float(np.median(y[consistent] - pmok["est_chosen"].to_numpy(dtype=float)[consistent]))
                             if consistent.sum() >= 30 else math.nan)
    # router-side TTFT from optional type="done" rows (PLAN section 6 item 10)
    if "ttft_router_ms" in pmok and pmok["ttft_router_ms"].notna().any():
        rr = pmok[pmok["ttft_router_ms"].notna() & (pmok["ttft_router_ms"] > 0)]
        if "done_status" in rr:
            st = pd.to_numeric(rr["done_status"], errors="coerce")
            rr = rr[st.isna() | (st == 200)]
        out.update(_err_block(rr["est_chosen"], rr["ttft_router_ms"], pm["gap2"], "_router"))
        out["fwd_overhead_med_ms"] = float(np.median(rr["ttft_ms"] - rr["ttft_router_ms"]))
    return out


# ----------------------------------------------------------------------------- sweep level (T5)

def max_sustainable(rates, p99_lists, slo_ms: float) -> dict:
    """rates: ascending list; p99_lists: per rate, list of per-seed P99 of valid runs (empty = unknown).
    Implements plan 06 T5 (no interpolation; non-monotonic sweeps keep the last all-pass prefix)."""
    m = len(rates)
    status, votes, means = [], [], []
    for vals in p99_lists:
        vals = [float(v) for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
        if not vals:
            status.append("unknown")
            votes.append((0, 0))
            means.append(math.nan)
            continue
        mu = INF if any(math.isinf(v) for v in vals) else float(np.mean(vals))
        means.append(mu)
        status.append("pass" if mu <= slo_ms else "fail")
        votes.append((sum(1 for v in vals if v <= slo_ms), len(vals)))
    j = 0
    while j < m and status[j] == "pass":
        j += 1
    res = {"status": status, "votes": votes, "p99_means": means, "non_monotonic": False,
           "incomplete": False, "unanimous": True, "max_pass_rate": None,
           "interval_lo": None, "interval_hi": None}
    passes = [rates[i] for i in range(m) if status[i] == "pass"]
    res["max_pass_rate"] = passes[-1] if passes else None
    if m == 0 or status[0] == "unknown":
        res.update(max_qps=None, bound="unknown")
        return res
    if j == 0:
        res.update(max_qps=rates[0], bound="lt", interval_hi=rates[0])
    elif j == m:
        res.update(max_qps=rates[-1], bound="ge", interval_lo=rates[-1])
    else:
        res.update(max_qps=rates[j - 1], bound="eq", interval_lo=rates[j - 1], interval_hi=rates[j])
    if j < m:
        if status[j] == "unknown":
            res["incomplete"] = True
        elif any(s == "pass" for s in status[j + 1:]):
            res["non_monotonic"] = True
    for idx in (j - 1, j):
        if 0 <= idx < m and votes[idx][1] and votes[idx][0] not in (0, votes[idx][1]):
            res["unanimous"] = False
    return res
