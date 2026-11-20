"""Orchestration: load every run of an experiment, warm-up, metrics, checks, aggregation (T6), sweeps (T5)."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analysis import _cost
from analysis.align import (PERIODIC, SchemaError, align, assign_warmup, clock_offset, discover_runs,
                            load_csv, load_jsonl, load_meta, meta_get, sweep_key, warmup_count)
from analysis.metrics import control_keys, max_sustainable, run_metrics
from analysis.sanity import check_groups, check_run, hit_rate_sim

DRIFT_KEYS = ("num_req", "warmup_frac", "slo_ms", "n_workers", "q_len", "control_period_s", "prefix_len",
              "zipf_s", "rate", "rate_unit")


@dataclass
class Opts:
    slo_ms: float | None = None
    warmup_frac: float | None = None
    cold_frac: float = 0.5
    work_model: str = _cost.DEFAULT_WORK_MODEL
    rr_check: str = "strict"
    include_invalid: bool = False
    allow_synthetic: bool = False
    warmup_scope: str = "config"      # config | policy
    table_rate: float = 0.75
    noise_floor_pct: float = 10.0
    dump_aligned: bool = False
    strict: bool = False


@dataclass
class Result:
    cfg: dict
    exp: str
    runs: list
    summary: pd.DataFrame
    sweeps: pd.DataFrame
    group_warnings: list = field(default_factory=list)
    global_warnings: list = field(default_factory=list)
    suffix: str = ""

    @property
    def exp_label(self) -> str:
        return self.exp + self.suffix

    @property
    def exp_label_e4(self) -> str:
        return "E4" + self.suffix


# ----------------------------------------------------------------------------- per run

def load_run(run, opts: Opts) -> None:
    if run.status != "ok":
        return
    run.meta = load_meta(run.path("meta")) if os.path.exists(run.path("meta")) else None
    cc = (run.meta or {}).get("config_copy")
    if isinstance(cc, dict):
        # run_one.sh writes {top-level..., "config": {entry}, "calibration_resolved": {...}}; flatten it
        cc = dict(cc)
        if isinstance(cc.get("config"), dict):
            cc.update(cc.pop("config"))
        if isinstance(cc.get("calibration_resolved"), dict):
            cr = {k: v for k, v in cc.pop("calibration_resolved").items() if k != "source"}
            cc.setdefault("calibration", cr)
        for k in DRIFT_KEYS:
            if k in cc and k in run.cfg and cc[k] != run.cfg[k]:
                run.warn(f"config_drift:{k}")
        run.cfg.update({k: v for k, v in cc.items() if k != "name"})
    cal = run.cfg.get("calibration") or {}
    kvt = (run.meta or {}).get("kv_cache_tokens")
    if not cal.get("kv_capacity_tokens") and isinstance(kvt, list) and kvt and all(
            isinstance(x, (int, float)) for x in kvt):
        # measured per-worker capacity of this very run (vLLM cache_config_info) as a fallback for C9
        run.cfg["calibration"] = {**cal, "kv_capacity_tokens": int(min(kvt))}
    mnr = meta_get(run.meta, "num_req")
    if mnr is not None:
        if run.cfg.get("num_req") not in (None, mnr):
            run.warn("config_drift:num_req")
        run.cfg["num_req"] = int(mnr)     # real YAMLs give duration_s; load_gen resolves num_req into meta
    if opts.slo_ms is not None:
        run.cfg["slo_ms"] = opts.slo_ms
    if opts.warmup_frac is not None:
        run.cfg["warmup_frac"] = opts.warmup_frac
    try:
        run.csv = load_csv(run.path("csv"))
    except SchemaError as e:
        run.flag(e.code)
        run.warn(f"csv_error:{e.detail}"[:200])
    except OSError:
        run.flag("missing_csv")
    j = load_jsonl(run.path("jsonl"), int(run.cfg.get("n_workers", 3)))
    for e in j["errors"]:
        run.flag(e)
    for w in j["warnings"]:
        run.warn(w)
    run.dec = j["decisions"]
    run.controls = j["controls"]
    run.dones = j["dones"]
    run.n_bad_tail = j["n_bad_tail"]
    if run.csv is None:
        return
    run.aligned, run.unmatched, _ = align(run.csv, run.dec, run.dones)
    run.t0_hat = clock_offset(run.aligned)
    if len(run.csv):
        cut = float(run.csv["t"].min()) + float(run.cfg.get("control_period_s", 30))
        if run.controls and run.t0_hat is not None:
            cut = max(cut, float(run.controls[0].get("ts", 0.0)) - run.t0_hat)
        run.period_cut_t = cut


def apply_warmup(runs, opts: Opts, cfg: dict) -> None:
    """Plan 06 T2 + PLAN section 6 item 5: first warmup_frac by scheduled time; configs that contain a
    periodic policy (P7-P9) use max(10%, first control period). With warmup_scope='config' (default) the
    extended cut applies to every policy of that config so all policies drop the same req_ids."""
    groups: dict = {}
    for r in runs:
        if r.csv is not None:
            groups.setdefault((r.config, r.seed), []).append(r)
    for _, rs in groups.items():
        cuts = [r.period_cut_t for r in rs if r.period_cut_t is not None
                and (r.policy in PERIODIC or not r.controls)]
        # nominal cut is identical for all runs of the same sequence; control-row cuts only from P7-P9
        cut = max(cuts) if cuts else None
        periodic_cfg = bool(set(rs[0].cfg.get("policies") or cfg.get("policies", [])) & set(PERIODIC))
        for r in rs:
            extend = periodic_cfg and (opts.warmup_scope == "config" or r.policy in PERIODIC)
            n_warm = warmup_count(r.csv, float(r.cfg.get("warmup_frac", 0.1)), cut if extend else None)
            assign_warmup(r.csv, n_warm)
            r.metrics["warmup_extended"] = bool(extend and n_warm > math.floor(
                float(r.cfg.get("warmup_frac", 0.1)) * len(r.csv) + 1e-9))
            wmap = dict(zip(r.csv["req_id"], r.csv["is_warmup"]))
            if r.aligned is not None:
                r.aligned["is_warmup"] = r.aligned["req_id"].map(wmap).fillna(False).astype(bool)
            if r.unmatched is not None:
                r.unmatched["is_warmup"] = r.unmatched["req_id"].map(wmap)


def resolve_rate(run) -> None:
    m, cfg, c = run.metrics, run.cfg, run.csv
    meas = math.nan
    if c is not None and len(c) > 1:
        span = float(c["t"].max() - c["t"].min())
        meas = (len(c) - 1) / span if span > 0 else math.nan
    m["rate_rps_measured"] = meas
    rr = meta_get(run.meta, "rate_rps")
    src = "meta"
    if rr is None and cfg.get("rate_unit") == "rps":
        rr, src = cfg.get("rate"), "yaml_rps"
    if rr is None and isinstance(cfg.get("prefix_len"), int):
        qc = ((cfg.get("calibration") or {}).get("q_cap") or {})
        q = qc.get(cfg["prefix_len"], qc.get(str(cfg["prefix_len"])))
        if q:
            rr, src = float(cfg.get("rate", 0)) * int(cfg.get("n_workers", 3)) * float(q), "calibration"
    if rr is None:
        rr, src = meas, "measured"
    m["rate_rps"] = float(rr) if rr is not None else math.nan
    m["rate_source"] = src
    m["rate_x"] = float(cfg["rate"]) if cfg.get("rate") is not None else math.nan


# ----------------------------------------------------------------------------- experiment

def process_runs(runs, cfg, opts: Opts) -> list[str]:
    work = _cost.load_model(opts.work_model)
    router_model = _cost.load_model(cfg.get("cost_model") or _cost.DEFAULT_WORK_MODEL)
    gwarn = list(dict.fromkeys(work.warnings + router_model.warnings))
    for r in runs:
        load_run(r, opts)
    apply_warmup(runs, opts, cfg)
    for r in runs:
        if r.csv is None:
            continue
        r.metrics.update(run_metrics(r, work, router_model, float(r.cfg.get("slo_ms", 2000)),
                                     int(r.cfg.get("q_len", 256)), opts.cold_frac))
        r.metrics["n_bad_tail"] = r.n_bad_tail
        r.metrics["n_unmatched"] = 0 if r.unmatched is None else len(r.unmatched)
        r.metrics["has_done_rows"] = r.dones is not None
        resolve_rate(r)
        cap = (r.cfg.get("calibration") or {}).get("kv_capacity_tokens")
        if r.aligned is not None and len(r.aligned):
            r.metrics["kv_hit_lru_sim_pct"] = hit_rate_sim(r.aligned, cap, int(r.cfg.get("q_len", 256)))
        check_run(r, opts)
    gwarn += check_groups(runs, opts)
    gwarn += p7_p9_decision_diff(runs)
    return gwarn


def p7_p9_decision_diff(runs) -> list[str]:
    """decision_diff_frac / declined_frac between P7 and P9 of the same (config, seed) (plan 06 T3.4)."""
    idx = {(r.config, r.seed, r.policy): r for r in runs if r.valid}
    for (cname, seed, pol), r9 in list(idx.items()):
        if pol != "ours_replicate":
            continue
        r7 = idx.get((cname, seed, "cacheroute"))
        if r7 is None:
            continue
        k7 = {int(c.get("period", i)): {k["key"]: int(k.get("k", 1)) for k in control_keys(c)}
              for i, c in enumerate(r7.controls)}
        k9 = {int(c.get("period", i)): {k["key"]: int(k.get("k", 1)) for k in control_keys(c)}
              for i, c in enumerate(r9.controls)}
        tot = diff = n2 = dec = 0
        for p in set(k7) & set(k9):
            for key in set(k7[p]) | set(k9[p]):
                a, b = k7[p].get(key, 0), k9[p].get(key, 0)
                tot += 1
                diff += a != b
                if a >= 2:
                    n2 += 1
                    dec += b < a
        if tot:
            r9.metrics["decision_diff_frac"] = diff / tot
        if n2:
            r9.metrics["declined_frac"] = dec / n2
    return []


NON_NUMERIC = {"work_ms_per_worker", "req_per_worker", "dec_per_worker_all", "rate_source", "cached_all_zero",
               "has_done_rows", "warmup_extended"}


def runs_table(runs) -> pd.DataFrame:
    rows = []
    for r in runs:
        row = {"experiment": r.experiment, "config": r.config, "policy": r.policy, "seed": r.seed,
               "status": r.status, "valid": r.valid, "invalid_reasons": ";".join(r.invalid),
               "warnings": ";".join(r.warnings),
               "group": (r.meta or {}).get("group"), "backend": (r.meta or {}).get("backend"),
               "git_commit": (r.meta or {}).get("git_commit"),
               "workload_sha256": meta_get(r.meta, "workload_sha256")}
        row.update(r.metrics)
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate(runs, opts: Opts) -> pd.DataFrame:
    """One row per config x policy; mean and sample std (ddof=1) over valid seeds; inf propagates."""
    by: dict = {}
    for r in runs:
        by.setdefault((r.config, r.policy), []).append(r)
    rows = []
    for (cname, pol), rs in by.items():
        use = [r for r in rs if r.valid or (opts.include_invalid and r.csv is not None)]
        row = {"config": cname, "policy": pol, "n_seeds": len(rs),
               "n_seeds_valid": sum(r.valid for r in rs),
               "n_missing": sum(r.status == "missing" for r in rs),
               "seeds": ",".join(str(r.seed) for r in use)}
        row.update({k: v for k, v in rs[0].cfg.items() if k in ("rate", "rate_unit", "prefix_len", "zipf_s",
                                                                 "whale_share", "num_docs")})
        if isinstance(row.get("prefix_len"), list):
            row["prefix_len"] = json.dumps(row["prefix_len"])
        keys = []
        for r in use:
            for k, v in r.metrics.items():
                if k not in NON_NUMERIC and k not in keys and isinstance(v, (int, float, np.integer, np.floating)) \
                        and not isinstance(v, bool):
                    keys.append(k)
        for k in keys:
            vals = [float(r.metrics[k]) for r in use if k in r.metrics and r.metrics[k] == r.metrics[k]]
            mu, sd = mean_std(vals)
            row[f"{k}_mean"] = mu
            row[f"{k}_std"] = sd
            row[f"{k}_n"] = len(vals)
        rows.append(row)
    return pd.DataFrame(rows)


def mean_std(vals):
    if not vals:
        return math.nan, math.nan
    if any(math.isinf(v) for v in vals):
        return math.inf, math.nan
    mu = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1)) if len(vals) >= 2 else math.nan
    return mu, sd


def sweeps(runs, cfg, opts: Opts) -> pd.DataFrame:
    groups: dict = {}
    for e in cfg["configs"]:
        groups.setdefault(sweep_key({k: v for k, v in e.items()}), []).append(e)
    rows = []
    for gi, (gk, entries) in enumerate(groups.items()):
        entries = sorted(entries, key=lambda e: float(e.get("rate", 0)))
        rates = [float(e.get("rate", 0)) for e in entries]
        names = [e["name"] for e in entries]
        pols = []
        for e in entries:
            pols += [p for p in (e.get("policies") or cfg.get("policies", [])) if p not in pols]
        for pol in pols:
            lists, rps = [], []
            for nm in names:
                rs = [r for r in runs if r.config == nm and r.policy == pol]
                ok = [r for r in rs if r.valid]
                lists.append([r.metrics.get("p99_ttft_ms") for r in ok])
                v = [r.metrics.get("rate_rps") for r in rs if r.metrics.get("rate_rps") == r.metrics.get("rate_rps")
                     and r.metrics.get("rate_rps") is not None]
                rps.append(float(np.mean(v)) if v else math.nan)
            slo = float(entries[0].get("slo_ms", cfg.get("slo_ms", 2000)) if opts.slo_ms is None else opts.slo_ms)
            res = max_sustainable(rates, lists, slo)

            def to_rps(x):
                return rps[rates.index(x)] if x is not None else math.nan
            rows.append({
                "sweep": gi, "sweep_key": gk, "policy": pol, "configs": ",".join(names),
                "rates": json.dumps(rates), "rates_rps": json.dumps([round(x, 4) for x in rps]),
                "max_qps_x": res["max_qps"], "max_qps_rps": to_rps(res["max_qps"]), "bound": res["bound"],
                "non_monotonic": res["non_monotonic"], "incomplete": res["incomplete"],
                "unanimous": res["unanimous"], "max_pass_rate_x": res["max_pass_rate"],
                "max_pass_rate_rps": to_rps(res["max_pass_rate"]),
                "interval_lo_x": res["interval_lo"], "interval_hi_x": res["interval_hi"],
                "status": json.dumps(res["status"]), "votes": json.dumps(res["votes"]),
                "p99_means": json.dumps([None if (isinstance(x, float) and math.isnan(x)) else x
                                         for x in res["p99_means"]]),
                "slo_ms": slo,
                "rate_unit": entries[0].get("rate_unit"),
            })
    return pd.DataFrame(rows)


def run_experiment(cfg: dict, results_root: str, opts: Opts) -> Result:
    runs, warns = discover_runs(cfg, results_root)
    gw = process_runs(runs, cfg, opts)
    summ = aggregate(runs, opts)
    sw = sweeps(runs, cfg, opts)
    return Result(cfg=cfg, exp=cfg["experiment"], runs=runs, summary=summ, sweeps=sw,
                  group_warnings=gw, global_warnings=warns)
