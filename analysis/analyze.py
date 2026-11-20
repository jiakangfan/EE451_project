#!/usr/bin/env python
"""Stage-4 analysis CLI (plan 06 T10, lean scope: no bootstrap CIs, no pooled multi-seed P99).

  python analysis/analyze.py experiment --config configs/E1.yaml [--results-root results] [--out-root results]
  python analysis/analyze.py e4 --config configs/E1.yaml [--policy ours]
  python analysis/analyze.py check-run --csv X.csv --jsonl X.jsonl [--meta X.meta.json]
                                       [--config configs/E1.yaml --config-name NAME]
  python analysis/analyze.py all --configs configs/E0.yaml configs/E1.yaml configs/E2.yaml configs/E3.yaml

Exit codes: 0 done, no invalid run; 1 usage / IO error (or synthetic data refused); 2 done but some runs
invalid; 3 (--strict) done with warnings.
Runs whose meta.json has "backend": "fake" or "synthetic": true are refused unless --allow-synthetic, and
then all outputs go to results_fake/ (never results/) with a SYNTHETIC TEST DATA banner / watermark.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pandas as pd  # noqa: E402

from analysis.align import (PERIODIC, RUN_RE, Run, is_synthetic, load_config, merged_entry,  # noqa: E402
                            meta_get)
from analysis.pipeline import Opts, Result, aggregate, process_runs, run_experiment, runs_table, sweeps  # noqa: E402

FAKE_OUT = "results_fake"


def _opts(a) -> Opts:
    o = Opts(slo_ms=a.slo_ms, warmup_frac=a.warmup_frac, cold_frac=a.cold_frac, work_model=a.work_model,
             rr_check=a.rr_check, include_invalid=a.include_invalid, allow_synthetic=a.allow_synthetic,
             warmup_scope=a.warmup_scope, table_rate=a.table_rate, noise_floor_pct=a.noise_floor_pct,
             dump_aligned=a.dump_aligned, strict=a.strict)
    o.e4_policy = getattr(a, "policy", "ours") or "ours"
    return o


def _suffix(a) -> str:
    s = ""
    if a.slo_ms is not None:
        s += f"__slo{a.slo_ms:g}"
    if a.warmup_frac is not None:
        s += f"__wu{a.warmup_frac:g}"
    return s


def _resolve_out_root(a) -> str | None:
    """Synthetic analyses never write into results/."""
    default = a.out_root is None
    out = a.out_root or "results"
    if a.allow_synthetic:
        if default:
            return os.path.join(_ROOT, FAKE_OUT) if not os.path.isabs(out) else FAKE_OUT
        if os.path.abspath(out) in (os.path.abspath("results"), os.path.join(_ROOT, "results")):
            print("error: --allow-synthetic must not write into results/ (use the default results_fake/ or "
                  "another --out-root)", file=sys.stderr)
            return None
    return out


# ----------------------------------------------------------------------------- outputs

def write_metrics(res: Result, adir: str, opts: Opts):
    os.makedirs(adir, exist_ok=True)
    runs_table(res.runs).to_csv(os.path.join(adir, "runs.csv"), index=False)
    res.summary.to_csv(os.path.join(adir, "summary.csv"), index=False)
    res.sweeps.to_csv(os.path.join(adir, "sweeps.csv"), index=False)
    umd = os.path.join(adir, "unmatched")
    for r in res.runs:
        if r.unmatched is not None and len(r.unmatched):
            os.makedirs(umd, exist_ok=True)
            cols = ["req_id", "side", "t", "ts", "key", "failed", "is_warmup"]
            r.unmatched.reindex(columns=cols).to_csv(
                os.path.join(umd, f"{r.config}__{r.policy}_seed{r.seed}.csv"), index=False)
        if opts.dump_aligned and r.aligned is not None:
            d = os.path.join(adir, "aligned")
            os.makedirs(d, exist_ok=True)
            r.aligned.to_csv(os.path.join(d, f"{r.config}__{r.policy}_seed{r.seed}.csv"), index=False)
    # P9 replicate-check details (E3 branch B boundary analysis)
    rows = []
    for r in res.runs:
        for c in r.controls:
            for d in c.get("decisions") or []:
                if isinstance(d, dict):
                    rows.append({"config": r.config, "policy": r.policy, "seed": r.seed,
                                 "period": c.get("period"), "ts": c.get("ts"),
                                 **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in d.items()}})
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(adir, "replicate_checks.csv"), index=False)


def write_sanity(res: Result, adir: str, synth: bool):
    os.makedirs(adir, exist_ok=True)
    rows = []
    for r in res.runs:
        m = r.metrics
        rows.append({"config": r.config, "policy": r.policy, "seed": r.seed, "status": r.status, "valid": r.valid,
                     "invalid_reasons": ";".join(r.invalid), "warnings": ";".join(r.warnings),
                     "n_rows": m.get("n_rows"), "n_failed_all": m.get("n_failed_all"),
                     "n_unmatched": m.get("n_unmatched"), "impossible_hit": m.get("impossible_hit"),
                     "kv_hit_pct": m.get("kv_hit_pct"), "H_rr_inf": m.get("H_rr_inf"), "H_rr_sim": m.get("H_rr_sim"),
                     "H_rr_theory": m.get("H_rr_theory"), "lag_ms_p99": m.get("lag_ms_p99"),
                     "decision_ms_p99": m.get("decision_ms_p99"), "max_k": m.get("max_k"),
                     "group": (r.meta or {}).get("group"), "backend": (r.meta or {}).get("backend"),
                     "workload_sha256": meta_get(r.meta, "workload_sha256")})
    pd.DataFrame(rows).to_csv(os.path.join(adir, "sanity.csv"), index=False)
    L = []
    if synth:
        L += ["> **SYNTHETIC TEST DATA — 测试数据，不得出现在任何报告中。**", ""]
    L.append(f"# 健全性检查：{res.exp_label}\n")
    bad = [r for r in res.runs if r.status == "ok" and not r.valid]
    miss = [r for r in res.runs if r.status == "missing"]
    L.append(f"有效 {sum(r.valid for r in res.runs)}，无效 {len(bad)}，缺失 {len(miss)}（共 {len(res.runs)}）。\n")
    if bad:
        L.append("## 无效 run（不进聚合）\n")
        L += [f"- `{r.run_id}`：{', '.join(r.invalid)}" for r in bad]
        L.append("")
    if miss:
        L.append(f"## 缺失 run（{len(miss)} 个）\n")
        by_seed = {}
        for r in res.runs:
            by_seed.setdefault(r.seed, []).append(r)
        whole = sorted(s for s, rs in by_seed.items() if all(r.status == "missing" for r in rs))
        if whole:
            L.append(f"- seed {', '.join(map(str, whole))}：全部缺失")
        L += [f"- `{r.run_id}`" for r in miss if r.seed not in whole]
        L.append("")
    w = [r for r in res.runs if r.warnings]
    if w:
        L.append("## 警告\n")
        L += [f"- `{r.run_id}`：{', '.join(r.warnings)}" for r in w]
        L.append("")
    if res.group_warnings or res.global_warnings:
        L.append("## 跨 run / 全局警告\n")
        L += [f"- {x}" for x in res.group_warnings + res.global_warnings]
        L.append("")
    with open(os.path.join(adir, "sanity.md"), "w") as f:
        f.write("\n".join(L) + "\n")


def _exit_code(res: Result, strict: bool) -> int:
    if any(r.status == "ok" and not r.valid for r in res.runs):
        return 2
    if strict and (any(r.warnings for r in res.runs) or res.group_warnings or res.global_warnings):
        return 3
    return 0


def cmd_experiment(a, only_e4=False) -> int:
    try:
        cfg = load_config(a.config)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if only_e4 and cfg["experiment"] != "E1":
        print("warning: e4 is defined on E1 logs; continuing with " + cfg["experiment"], file=sys.stderr)
    out_root = _resolve_out_root(a)
    if out_root is None:
        return 1
    opts = _opts(a)
    res = run_experiment(cfg, a.results_root, opts)
    res.suffix = _suffix(a)
    synth_runs = [r for r in res.runs if r.status == "ok" and is_synthetic(r.meta)]
    if synth_runs and not opts.allow_synthetic:
        print("error: refusing to analyse synthetic / fake-backend runs (meta.json 'synthetic': true or "
              "'backend': 'fake'); pass --allow-synthetic (outputs then go to results_fake/):", file=sys.stderr)
        for r in synth_runs[:20]:
            print(f"  {r.run_id}", file=sys.stderr)
        return 1
    synth = bool(synth_runs)
    if not any(r.status == "ok" for r in res.runs):
        print(f"warning: no run found under {a.results_root}/{cfg['experiment']}/", file=sys.stderr)
    steps = set(a.steps.split(","))
    adir = os.path.join(out_root, "analysis", res.exp_label)
    if "metrics" in steps:
        write_metrics(res, adir, opts)
    if "sanity" in steps:
        write_sanity(res, adir, synth)
    from analysis import tables
    if "tables" in steps:
        if only_e4:
            btxt = tables.table_e4(tables.View(res, opts), os.path.join(out_root, "tables"), synth, opts.e4_policy)
        else:
            btxt = tables.write_all(res, opts, out_root, synth)
        if btxt:
            os.makedirs(adir, exist_ok=True)
            with open(os.path.join(adir, "branches.md"), "w") as f:
                if synth:
                    f.write(tables.SYNTH_BANNER + "\n\n")
                f.write(f"# 分支判定：{res.exp_label}\n\n这只是按团队判据做的机械归类，落在哪个分支仍需团队确认（约定 §6.7）。\n\n")
                f.write(btxt)
    if "figures" in steps:
        from analysis import figures
        if only_e4:
            v = tables.View(res, opts)
            for sid, entries in v.sweep_groups():
                sfx = "" if len(v.sweep_groups()) == 1 else f"_g{sid}"
                d = os.path.join(out_root, "figures")
                figures.e4_scatter(v, entries, os.path.join(d, f"{res.exp_label_e4}_pred_vs_measured{sfx}.png"),
                                   synth, opts.e4_policy)
                figures.e4_error_vs_rate(v, entries, os.path.join(d, f"{res.exp_label_e4}_error_vs_rate{sfx}.png"),
                                         synth, opts.e4_policy)
        else:
            figures.write_all(res, opts, out_root, synth)
    nv = sum(r.valid for r in res.runs)
    ni = sum(r.status == "ok" and not r.valid for r in res.runs)
    nm = sum(r.status == "missing" for r in res.runs)
    print(f"{res.exp_label}: {nv} valid, {ni} invalid, {nm} missing -> {out_root}/", file=sys.stderr)
    return _exit_code(res, opts.strict)


def cmd_check_run(a) -> int:
    opts = _opts(a)
    meta = None
    if a.meta and os.path.exists(a.meta):
        with open(a.meta) as f:
            meta = json.load(f)
    fn = os.path.basename(a.csv)
    mm = RUN_RE.match(fn)
    policy = (meta or {}).get("policy") or (mm.group("policy") if mm else None)
    seed = (meta or {}).get("seed", int(mm.group("seed")) if mm else 0)
    if a.config:
        try:
            cfg = load_config(a.config)
        except (OSError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        entry = next((e for e in cfg["configs"] if e["name"] == a.config_name), None)
        if entry is None:
            print(f"error: config name {a.config_name!r} not in {a.config}", file=sys.stderr)
            return 1
        rcfg = merged_entry(cfg, entry)
    else:
        cfg = {"experiment": (meta or {}).get("experiment", "check"), "configs": [], "policies": []}
        rcfg = dict((meta or {}).get("config_copy") or {})
        rcfg.setdefault("n_workers", (meta or {}).get("n_workers") or _infer_workers(a.jsonl) or 3)
    if policy is None:
        policy = _infer_policy(a.jsonl) or "unknown"
    cfg["policies"] = [policy]
    run = Run(cfg["experiment"], rcfg.get("name", a.config_name or "run"), policy, int(seed), "", rcfg,
              paths={"csv": a.csv, "jsonl": a.jsonl, "meta": a.meta or ""})
    if not os.path.exists(a.csv):
        print(f"error: {a.csv} not found", file=sys.stderr)
        return 1
    if not rcfg.get("num_req") and meta_get(meta, "num_req") is None:
        run.warn("num_req_unknown_count_check_skipped")
    process_runs([run], cfg, opts)
    out = {"run": run.run_id, "valid": run.valid, "invalid_reasons": run.invalid, "warnings": run.warnings,
           "synthetic": is_synthetic(run.meta),
           "metrics": {k: (None if isinstance(v, float) and math.isnan(v) else
                           ("inf" if isinstance(v, float) and math.isinf(v) else v))
                       for k, v in run.metrics.items()}}
    print(json.dumps(out, indent=1, default=str))
    return 0 if run.valid else 2


def _infer_workers(jsonl):
    try:
        with open(jsonl) as f:
            for ln in f:
                o = json.loads(ln)
                if o.get("type", "decision") == "decision" and "est" in o:
                    return len(o["est"])
    except (OSError, ValueError):
        pass
    return None


def _infer_policy(jsonl):
    try:
        with open(jsonl) as f:
            for ln in f:
                o = json.loads(ln)
                if o.get("policy"):
                    return str(o["policy"])
    except (OSError, ValueError):
        pass
    return None


def cmd_all(a) -> int:
    worst = 0
    for c in a.configs:
        a.config = c
        rc = cmd_experiment(a)
        if rc == 1:
            return 1
        worst = max(worst, rc)
    return worst


def _default_results_root(a):
    if getattr(a, "results_root", None) is None:
        a.results_root = "results_fake" if getattr(a, "allow_synthetic", False) else "results"
    return a


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--results-root", default=None,
                        help="default results/ (results_fake/ with --allow-synthetic)")
        sp.add_argument("--out-root", default=None, help="default results/ (results_fake/ with --allow-synthetic)")
        sp.add_argument("--steps", default="metrics,sanity,tables,figures")
        sp.add_argument("--table-rate", type=float, default=0.75)
        sp.add_argument("--slo-ms", type=float, default=None)
        sp.add_argument("--warmup-frac", type=float, default=None)
        sp.add_argument("--warmup-scope", choices=["config", "policy"], default="config",
                        help="apply the P7-P9 first-control-period warm-up to all policies of the config "
                             "(default, keeps identical req_id sets) or only to P7-P9 runs")
        sp.add_argument("--cold-frac", type=float, default=0.5)
        sp.add_argument("--work-model", default="configs/cost_model_v0.yaml")
        sp.add_argument("--rr-check", choices=["strict", "warn", "off"], default="strict")
        sp.add_argument("--noise-floor-pct", type=float, default=10.0,
                        help="single-seed noise scale for branch labels (lean scope replaces bootstrap)")
        sp.add_argument("--include-invalid", action="store_true")
        sp.add_argument("--allow-synthetic", action="store_true")
        sp.add_argument("--dump-aligned", action="store_true")
        sp.add_argument("--strict", action="store_true")

    e = sub.add_parser("experiment")
    e.add_argument("--config", required=True)
    common(e)
    e4 = sub.add_parser("e4")
    e4.add_argument("--config", required=True)
    e4.add_argument("--policy", default="ours")
    common(e4)
    c = sub.add_parser("check-run")
    c.add_argument("--csv", required=True)
    c.add_argument("--jsonl", required=True)
    c.add_argument("--meta", default=None)
    c.add_argument("--config", default=None)
    c.add_argument("--config-name", default=None)
    common(c)
    al = sub.add_parser("all")
    al.add_argument("--configs", nargs="+", required=True)
    common(al)
    return p


def main(argv=None) -> int:
    a = _default_results_root(build_parser().parse_args(argv))
    if a.cmd == "experiment":
        return cmd_experiment(a)
    if a.cmd == "e4":
        return cmd_experiment(a, only_e4=True)
    if a.cmd == "check-run":
        return cmd_check_run(a)
    if a.cmd == "all":
        return cmd_all(a)
    return 1


if __name__ == "__main__":
    sys.exit(main())
