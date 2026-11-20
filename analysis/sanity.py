"""T7: sanity checks (hard -> run invalid, soft -> warning), LRU simulation and rr theory (C9)."""
from __future__ import annotations

import hashlib
import math
from collections import Counter, OrderedDict

import numpy as np

from analysis.align import PERIODIC, is_synthetic, meta_get
from analysis.metrics import control_keys, pctl

BLOCK = 16


# ----------------------------------------------------------------------------- LRU model

def simulate_lru(trace, capacity, q_len):
    """trace: iterable of (doc, prefix_len) in arrival order for ONE worker.
    Returns predicted cached_tokens per request (plan 06 T7-C9 model: question blocks are appended
    before the document and evicted first; a prefix is evicted from its tail)."""
    cap = math.inf if capacity is None else float(capacity)
    lst: OrderedDict = OrderedDict()   # name -> remaining tokens, oldest first
    total = 0.0
    out = []
    for j, (doc, L) in enumerate(trace):
        name = ("doc", doc)
        if name in lst:
            rem = lst.pop(name)
            total -= rem
            out.append(int(BLOCK * math.floor(rem / BLOCK)))
        else:
            out.append(0)
        if q_len > 0:
            lst[("junk", j)] = float(q_len)
            total += q_len
        if L > 0:
            lst[name] = float(L)
            total += L
        excess = total - cap
        while excess > 1e-9 and lst:
            k0 = next(iter(lst))
            take = min(lst[k0], excess)
            lst[k0] -= take
            total -= take
            excess -= take
            if lst[k0] <= 1e-9:
                del lst[k0]
    return out


def hit_rate_sim(al, capacity, q_len):
    """Replays the actual routing (aligned rows in ts order) per worker; returns token-weighted hit %
    over post & ok rows, with denominator sum(L + Q) as in plan 06 C9."""
    per_w: dict = {}
    idx_w: dict = {}
    for i, r in enumerate(al.itertuples(index=False)):
        L = int(r.prefix_len) if r.prefix_len == r.prefix_len else 0
        per_w.setdefault(r.worker, []).append((r.key, L))
        idx_w.setdefault(r.worker, []).append(i)
    pred = np.zeros(len(al))
    for w, tr in per_w.items():
        for i, c in zip(idx_w[w], simulate_lru(tr, capacity, q_len)):
            pred[i] = c
    mask = ((~al["is_warmup"]) & al["ok"]).to_numpy()
    L = al["prefix_len"].fillna(0).to_numpy(dtype=float)
    den = (L[mask] + q_len).sum()
    return float(100.0 * pred[mask].sum() / den) if den > 0 else math.nan


def rr_theory(keys, prefix_lens, n_workers, capacity, q_len, n_warm):
    """Closed-form rr hit rate (Che approximation with object sizes), empirical key frequencies."""
    from scipy.optimize import brentq

    M = len(keys)
    if M == 0 or M <= n_warm:
        return math.nan
    cnt = Counter(keys)
    Ld = {}
    for k, L in zip(keys, prefix_lens):
        Ld.setdefault(k, float(L))
    docs = sorted(cnt)
    p = np.array([cnt[d] / M for d in docs])
    L = np.array([Ld[d] for d in docs])
    h = BLOCK * np.floor(L / BLOCK)
    if capacity is None:
        tc = math.inf
    else:
        C = float(capacity)
        f = lambda T: float(np.sum(L * (1 - np.exp(-p * T))) + q_len * T - C)  # noqa: E731
        hi = C / q_len if q_len > 0 else 1e9
        if f(hi) <= 0:
            tc = math.inf
        else:
            tc = brentq(f, 0.0, hi)
    j = np.arange(n_warm, M)
    mm = np.floor(j / n_workers)
    if math.isfinite(tc):
        mm = np.minimum(mm, tc)
    num = np.sum(p[None, :] * h[None, :] * (1 - (1 - p[None, :]) ** mm[:, None]))
    den = (M - n_warm) * np.sum(p * (L + q_len))
    return float(100.0 * num / den)


# ----------------------------------------------------------------------------- hashes

def seq_hash(csvdf, with_reqid=False):
    d = csvdf.sort_values(["t", "row_idx"], kind="stable")
    pl = d["prefix_len"].map(lambda v: "" if v != v else str(int(v)))
    parts = [f"{a},{b},{c}" for a, b, c in zip(d["t_raw"], d["key"], pl)]
    if with_reqid:
        parts = [f"{r},{x}" for r, x in zip(d["req_id"], parts)]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def workload_sha(meta):
    return meta_get(meta, "workload_sha256")


# ----------------------------------------------------------------------------- per-run checks

def check_run(run, opts) -> None:
    """Adds invalid reasons / warnings to run. Assumes metrics have been computed if loading succeeded."""
    m = run.metrics
    meta = run.meta
    cfg = run.cfg
    num_req = int(cfg.get("num_req") or 0)
    if run.status != "ok":
        return
    if meta is None:
        run.warn("no_meta")
    else:
        if meta.get("valid") is False:
            run.flag("meta_invalid")
        if meta.get("disturbed") is True:
            run.flag("disturbed")
        if is_synthetic(meta):
            run.warn("synthetic_data")
        lg = meta.get("loadgen") or {}
        if lg and lg.get("valid_loadgen") is False:
            run.warn("loadgen_marked_invalid")
    if run.csv is None or run.dec is None:
        return
    N = len(run.csv)
    if N and m.get("n_post", 0) == 0:
        run.flag("no_post_requests")
    elif N and m.get("n_warmup", 0) > 0.5 * N:
        run.warn("warmup_covers_over_half_of_run")
    # C1 request count
    if num_req and N != num_req:
        run.flag("req_count")
    if num_req and len(run.dec) != num_req:
        run.flag("decision_count")
    # C2 failure rate on all requests
    if N and m.get("n_failed_all", 0) / N >= 0.005:
        run.flag("fail_rate")
    # C3 alignment
    um = run.unmatched
    if um is not None and len(um):
        if (um["side"] == "jsonl_only").any():
            run.flag("jsonl_only")
        co = um[um["side"] == "csv_only"]
        if len(co):
            run.warn("csv_only_rows")
            if (co["failed"] == 0).any():
                run.flag("csv_only_success")
        if um["side"].str.startswith("dup").any():
            run.flag("dup_req_id")
    # C4 values
    c = run.csv
    okc = c[c["ok"]]
    if ((okc["cached_tokens"] < 0) | (okc["cached_tokens"] > okc["prompt_tokens"])).any():
        run.flag("cached_out_of_range")
    if run.dec is not None and len(run.dec):
        pols = set(run.dec["policy_dec"])
        if pols != {run.policy}:
            run.flag("policy_mismatch")
    # C8 impossible hit (synthetic workloads only; trace replay can share system prompts)
    mode = meta_get(meta, "mode", default="synthetic")
    if mode != "trace" and m.get("impossible_hit", 0) > 0:
        run.flag("impossible_hit")
    # C9 rr hit-rate plausibility
    if run.policy == "rr" and mode != "trace" and opts.rr_check != "off" and run.aligned is not None:
        _check_rr(run, opts)
    # C10 P8 k
    if run.policy == "cacheroute_affinity":
        ks = [int(k.get("k", 1)) for x in run.controls for k in control_keys(x)]
        if ks and max(ks) > 1:
            run.flag("p8_k_gt_1")
    # C12 token assumption
    if len(okc):
        q = int(cfg.get("q_len", 256))
        if not (okc["prompt_tokens"] == okc["prefix_len"] + q).all():
            run.warn("token_count_assumption")
    al = run.aligned
    if al is not None and len(al):
        a_ok = al[al["ok"]]
        if len(a_ok) and not (a_ok["n_dec"] == a_ok["prompt_tokens"]).all():
            run.warn("jsonl_n_ne_prompt_tokens")
    # C13 usage completeness
    n_ok_resp = int((~c["fail"]).sum())
    n_miss = int(((~c["fail"]) & (~c["usage_ok"])).sum())
    if n_miss:
        if n_ok_resp and n_miss / n_ok_resp >= 0.005:
            run.flag("usage_missing")
        else:
            run.warn("usage_missing")
    if m.get("cached_all_zero"):
        run.warn("cached_tokens_all_zero")
    # C14 lag
    if m.get("lag_ms_p99", 0) == m.get("lag_ms_p99", 0) and m.get("lag_ms_p99", 0) > 100:
        run.warn("loadgen_lag")
    # C15 decision time
    if m.get("decision_ms_p99", 0) >= 1:
        run.warn("decision_ms_p99_ge_1")
    # C16 rr balance
    if run.policy == "rr" and al is not None and len(al):
        cnt = np.bincount(al["worker"], minlength=int(cfg.get("n_workers", 3)))
        if cnt.max() - cnt.min() > 1:
            run.warn("rr_not_round_robin")
    # C17 replication never triggered
    if run.policy in ("cacheroute", "ours_replicate", "ours_full") and m.get("max_k") == 1:
        run.warn("replication_never_triggered")
    # C18 cold definitions
    cc, cz = m.get("cold_count", 0), m.get("cold_zero_count", 0)
    if cc and abs(cc - cz) / cc > 0.05:
        run.warn("cold_def_disagree")
    # C19 control rows present
    if run.policy in PERIODIC and al is not None and len(al):
        dur = float(c["t"].max() - c["t"].min()) if N else 0.0
        if dur > float(cfg.get("control_period_s", 30)) and not run.controls:
            run.warn("no_control_rows")
    if m.get("n_bad_tail"):
        run.warn("jsonl_truncated_last_line")
    # C5 cross-check with meta's own verdict
    if meta is not None and meta.get("valid") is True and run.invalid:
        run.warn("validity_disagree")


def _check_rr(run, opts):
    m = run.metrics
    al = run.aligned
    q = int(run.cfg.get("q_len", 256))
    cap = (run.cfg.get("calibration") or {}).get("kv_capacity_tokens")
    h_meas = m.get("kv_hit_pct", math.nan)
    h_inf = hit_rate_sim(al, None, q)
    m["H_rr_inf"] = h_inf
    if h_meas == h_meas and h_meas > h_inf + 1.0:
        run.flag("rr_hit_above_upper_bound")
    c = run.csv
    n_warm = int(c["is_warmup"].sum())
    order = c.sort_values(["t", "row_idx"], kind="stable")
    if cap:
        h_sim = hit_rate_sim(al, cap, q)
        m["H_rr_sim"] = h_sim
        m["H_rr_theory"] = rr_theory(order["key"].tolist(), order["prefix_len"].fillna(0).tolist(),
                                     int(run.cfg.get("n_workers", 3)), cap, q, n_warm)
        d = abs(h_meas - h_sim)
        if d > 10:
            (run.flag if opts.rr_check == "strict" else run.warn)("rr_hit_far_from_model")
        elif d > 5:
            run.warn("rr_hit_off_model")
        if h_meas < 0.5 * h_sim:
            run.warn("prefix_caching_maybe_off")
        th = m["H_rr_theory"]
        if th == th and abs(h_sim - th) > 5:
            run.warn("rr_sim_vs_theory_gap")
    else:
        m["H_rr_sim"] = h_inf
        run.warn("rr_check_capacity_unknown")


# ----------------------------------------------------------------------------- group checks

def check_groups(runs, opts) -> list[str]:
    """Cross-run checks: C7 (sequence / workload hash per config x seed), group consistency per config,
    C11 (seed spread). Returns group-level warning strings."""
    gw = []
    by_cs: dict = {}
    by_c: dict = {}
    for r in runs:
        if r.status != "ok" or r.csv is None:
            continue
        by_cs.setdefault((r.config, r.seed), []).append(r)
        by_c.setdefault(r.config, []).append(r)
    for (cname, seed), rs in sorted(by_cs.items()):
        for label, fn, code in (("seq_hash", lambda r: seq_hash(r.csv), "seq_hash_mismatch"),
                                ("workload_sha256", lambda r: workload_sha(r.meta), "workload_sha_mismatch")):
            vals = {r.run_id: fn(r) for r in rs}
            present = {k: v for k, v in vals.items() if v}
            if label == "workload_sha256" and len(present) < len(vals) and present:
                gw.append(f"workload_sha256_missing_in_some_runs:{cname}/seed{seed}")
            if len(set(present.values())) <= 1:
                continue
            cnt = Counter(present.values())
            top = cnt.most_common()
            unique_mode = len(top) == 1 or top[0][1] > top[1][1]
            for r in rs:
                v = present.get(r.run_id)
                if v is None:
                    continue
                if not unique_mode or v != top[0][0]:
                    r.flag(code)
            gw.append(f"{code}:{cname}/seed{seed}")
        rh = {seq_hash(r.csv, True) for r in rs}
        if len(rh) > 1 and len({seq_hash(r.csv) for r in rs}) == 1:
            gw.append(f"reqid_not_deterministic:{cname}/seed{seed}")
    for cname, rs in sorted(by_c.items()):
        groups = {str(r.meta.get("group")) for r in rs if r.meta and r.meta.get("group") is not None}
        if any(not r.meta or r.meta.get("group") is None for r in rs):
            gw.append(f"group_missing_in_meta:{cname}")
        if len(groups) > 1:
            for r in rs:
                r.flag("group_mismatch")
            gw.append(f"group_mismatch:{cname}:{sorted(groups)}")
    # C11 seed spread (warning only, see plan 06 T6)
    by_cp: dict = {}
    for r in runs:
        if r.valid:
            by_cp.setdefault((r.config, r.policy), []).append(r)
    for (cname, pol), rs in sorted(by_cp.items()):
        v = [r.metrics.get("p99_ttft_ms") for r in rs]
        v = [x for x in v if x is not None and math.isfinite(x)]
        if len(v) >= 2 and np.mean(v) > 0:
            spread = (max(v) - min(v)) / np.mean(v)
            if spread > 0.10:
                for r in rs:
                    r.warn("seed_p99_spread")
                gw.append(f"seed_p99_spread:{cname}/{pol}:{spread:.3f}")
    return gw


__all__ = ["simulate_lru", "hit_rate_sim", "rr_theory", "seq_hash", "check_run", "check_groups", "pctl"]
