#!/usr/bin/env python3
"""Helpers for scripts/run_one.sh: resolve one run, then judge it and write meta.json.

    runmeta.py prepare  --config C --name N --policy P --seed S --group G --backend vllm|fake
                        --out-root R [--policy-params JSON] [--cost-model PATH] [--allow-uncalibrated]
                        [--force] --out RUN_DIR/prep.json
        Prints shell assignments (eval-able).  Exit 2 on any configuration error.
        SKIP=1 when a valid result already exists (and no --force).
    runmeta.py finalize --run-dir RUN_DIR
        Reads the run directory, judges validity, writes meta.json (keeps load_gen's `loadgen` key),
        archives any previous result triple into <out-root>/_attempts/, moves csv, jsonl, then
        meta.json (last) into <out-root>/<exp>/<config>/<policy>_seed<k>.*.
        Exit 0 valid, 20 invalid, 21 disturbed.
    runmeta.py codehash --config C --name N --policy P --seed S --backend B   (prints result_code_hash)

meta.json keys written here: everything except `loadgen` (PLAN section 6 item 4).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

REPLICATION_POLICIES = {"cacheroute", "cacheroute_affinity", "ours_replicate", "ours_full"}
UNCALIBRATED_OK = {"E0", "SMOKE", "ITF", "SELFTEST"}
CODE_FILES = ["router.py", "cost_model.py", "load_gen.py"]


def sha256_file(p: str) -> str | None:
    try:
        with open(p, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


def _rel(p: str) -> str:
    return os.path.relpath(os.path.abspath(p), REPO)


def code_hash(config_copy: dict, cost_model_path: str, policy_params: dict, backend: str) -> str:
    h = hashlib.sha256()
    files = CODE_FILES + sorted(_rel(p) for p in glob.glob(os.path.join(REPO, "policies", "*.py")))
    for rel in files:
        h.update(rel.encode() + b"\0" + (sha256_file(os.path.join(REPO, rel)) or "missing").encode() + b"\0")
    h.update(json.dumps(config_copy, sort_keys=True, default=str).encode())
    h.update((sha256_file(os.path.join(REPO, cost_model_path)) or "missing").encode())
    h.update(json.dumps(policy_params, sort_keys=True).encode())
    if backend == "vllm":
        h.update((sha256_file(os.path.join(REPO, "env", "vllm_flags.env")) or "missing").encode())
    h.update(backend.encode())
    return h.hexdigest()


def resolve(a) -> dict:
    """Shared by prepare/codehash.  Raises SystemExit(2) with a message on configuration errors."""
    import load_gen
    import yaml
    try:
        exp = load_gen.load_experiment(a.config)
        item = exp.config(a.name)
    except load_gen.ConfigError as e:
        raise SystemExit(f"config error: {e}")
    cal = exp.calibration
    cost_model = a.cost_model or exp.cost_model or "configs/cost_model_v0.yaml"
    if not os.path.exists(os.path.join(REPO, cost_model)):
        raise SystemExit(f"cost model file not found: {cost_model}")
    params: dict = {}
    if cal.get("kv_capacity_tokens") is not None:
        params["kv_capacity_tokens"] = int(cal["kv_capacity_tokens"])
    params["tie_seed"] = int(a.seed)
    if a.policy in REPLICATION_POLICIES:
        params["seed"] = int(a.seed)
        qbl = {str(L): v for L, v in (cal.get("q_cap") or {}).items() if v is not None}
        if qbl:
            params["q_cap_by_len"] = qbl
    pp_file = os.path.join(REPO, "configs", "policy_params.yaml")
    if os.path.exists(pp_file):
        with open(pp_file) as f:
            pp = yaml.safe_load(f) or {}
        entry = pp.get(a.policy) or {}
        nulls = [k for k, v in entry.items() if v is None]
        if nulls:
            raise SystemExit(f"configs/policy_params.yaml: {a.policy} has unset (null) params {nulls}; "
                             "fix them before running this policy")
        params.update(entry)
    if getattr(a, "policy_params", None):
        try:
            extra = json.loads(a.policy_params)
        except json.JSONDecodeError as e:
            raise SystemExit(f"--policy-params is not JSON: {e}")
        if not isinstance(extra, dict):
            raise SystemExit("--policy-params must be a JSON object")
        params.update(extra)
    top = {k: v for k, v in exp.raw.items() if k not in ("configs", "policies", "seeds", "calibration")}
    overrides = json.loads(a.overrides) if getattr(a, "overrides", None) else {}
    if overrides:
        top["loadgen_overrides"] = overrides
    config_copy = {**top, "config": item, "calibration_resolved": {
        "source": _rel(cal.get("source") or a.config), "kv_capacity_tokens": cal.get("kv_capacity_tokens"),
        "q_cap": {str(k): v for k, v in (cal.get("q_cap") or {}).items()}}}
    return {"exp": exp, "item": item, "experiment": exp.experiment, "n_workers": exp.n_workers,
            "control_period_s": exp.control_period_s, "cost_model": cost_model, "policy_params": params,
            "config_copy": config_copy, "policies": exp.policies_for(a.name),
            "kv_capacity_tokens": cal.get("kv_capacity_tokens"),
            "result_code_hash": code_hash(config_copy, cost_model, params, a.backend)}


def result_base(out_root: str, experiment: str, name: str, policy: str, seed: int) -> str:
    return os.path.join(out_root, experiment, name, f"{policy}_seed{seed}")


def cmd_prepare(a) -> int:
    try:
        r = resolve(a)
    except SystemExit as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    exp = r["experiment"]
    if not exp:
        print("ERROR: YAML has no `experiment` field", file=sys.stderr)
        return 2
    if a.backend == "vllm" and r["kv_capacity_tokens"] is None and exp not in UNCALIBRATED_OK \
            and not a.allow_uncalibrated:
        print(f"ERROR: {exp}: calibration.kv_capacity_tokens is null (run E0 + writeback first, "
              "or pass --allow-uncalibrated)", file=sys.stderr)
        return 2
    if a.policy not in r["policies"]:
        print(f"WARN: policy {a.policy} is not in this config's policy list {r['policies']}", file=sys.stderr)
    # all policies/seeds of one config must run in one group (contract 6a)
    cfg_dir = os.path.join(a.out_root, exp, a.name)
    for mp in glob.glob(os.path.join(cfg_dir, "*.meta.json")):
        try:
            with open(mp) as f:
                m = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if m.get("valid") and m.get("group") not in (None, a.group):
            print(f"ERROR: {exp}/{a.name} already has valid results from group {m.get('group')} "
                  f"({os.path.basename(mp)}); all policies of a config must run in one group", file=sys.stderr)
            return 2
    base = result_base(a.out_root, exp, a.name, a.policy, a.seed)
    skip = 0
    stale = 0
    if os.path.exists(base + ".meta.json") and not a.force:
        try:
            with open(base + ".meta.json") as f:
                old = json.load(f)
            if old.get("valid"):
                skip = 1
                stale = int(old.get("result_code_hash") != r["result_code_hash"])
        except (OSError, json.JSONDecodeError):
            pass
    prep = {k: v for k, v in r.items() if k not in ("exp", "item")}
    prep.update(config_file=_rel(a.config), config_sha256=sha256_file(a.config), config_name=a.name,
                policy=a.policy, seed=int(a.seed), group=a.group, backend=a.backend,
                out_root=os.path.abspath(a.out_root), result_base=os.path.abspath(base),
                model=r["exp"].model)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(prep, f, indent=1, default=str)
    out = {"EXPERIMENT": exp, "N_WORKERS": r["n_workers"], "CONTROL_PERIOD_S": r["control_period_s"],
           "COST_MODEL_PATH": r["cost_model"], "POLICY_PARAMS_JSON": json.dumps(r["policy_params"], sort_keys=True),
           "RESULT_BASE": os.path.abspath(base), "RESULT_CODE_HASH": r["result_code_hash"],
           "SKIP": skip, "STALE": stale}
    for k, v in out.items():
        print(f"{k}={shlex.quote(str(v))}")
    return 0


def cmd_codehash(a) -> int:
    try:
        r = resolve(a)
    except SystemExit as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    print(r["result_code_hash"])
    return 0


# ------------------------------------------------------------------------------------- finalize

def _load(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return default


def _facts(p) -> dict:
    out = {}
    try:
        with open(p) as f:
            for ln in f:
                if "\t" in ln:
                    k, v = ln.rstrip("\n").split("\t", 1)
                    out[k] = v
    except OSError:
        pass
    return out


def _find(obj, key):
    """First value for `key` anywhere in a nested dict/list."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find(v, key)
            if r is not None:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = _find(v, key)
            if r is not None:
                return r
    return None


def _snap_summary(s: dict | None) -> dict | None:
    if not s:
        return None
    keep = ("ts", "target_gpus", "gpus", "compute_apps", "uptime", "loadavg", "disk_free_gb",
            "nvidia_smi_error", "nvidia_smi_text")
    return {k: s[k] for k in keep if k in s}


def _git(*args) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def _worker_metrics(run_dir: str) -> dict:
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "worker_metrics_end_*.txt"))):
        port = os.path.basename(p)[len("worker_metrics_end_"):-4]
        vals = {}
        with open(p, errors="replace") as f:
            for ln in f:
                if ln.startswith(("vllm:prefix_cache_", "vllm:gpu_prefix_cache_")) and "_total" in ln:
                    parts = ln.split()
                    try:
                        vals[parts[0]] = float(parts[-1])
                    except (ValueError, IndexError):
                        pass
        out[port] = vals
    return out


def cmd_finalize(a) -> int:
    rd = a.run_dir
    prep = _load(os.path.join(rd, "prep.json"), {})
    plan = _load(os.path.join(rd, "plan.json"), {}) or {}
    meta = _load(os.path.join(rd, "meta.json"), {}) or {}
    facts = _facts(os.path.join(rd, "facts.tsv"))
    info0 = _load(os.path.join(rd, "router_info_start.json"))
    info1 = _load(os.path.join(rd, "router_info_end.json"))
    kv = _load(os.path.join(rd, "kv_capacity.json"))
    pre = _load(os.path.join(rd, "pre.json"))
    post = _load(os.path.join(rd, "post.json"))
    foreign = _load(os.path.join(rd, "foreign_load.json"), []) or []
    backend = prep.get("backend", facts.get("backend", "vllm"))

    invalid, disturbed = [], []
    lg = meta.get("loadgen")
    lg_exit = int(facts.get("loadgen_exit", "-1"))
    num_req = plan.get("num_req") or _find(lg, "num_req")
    if not lg:
        invalid.append("no_loadgen_meta")
    else:
        if not lg.get("valid_loadgen"):
            invalid.append("loadgen_invalid")
    if lg_exit != 0:
        invalid.append(f"loadgen_exit_{lg_exit}")

    csv_p, jl_p = os.path.join(rd, "run.csv"), os.path.join(rd, "router.jsonl")
    csv_rows = None
    if os.path.exists(csv_p):
        with open(csv_p) as f:
            csv_rows = max(0, sum(1 for _ in f) - 1)
    dec = ctl = 0
    if os.path.exists(jl_p):
        with open(jl_p) as f:
            for ln in f:
                try:
                    t = json.loads(ln).get("type")
                except json.JSONDecodeError:
                    continue
                dec += t == "decision"
                ctl += t == "control"
    if csv_rows is None:
        invalid.append("no_csv")
    elif num_req is not None and csv_rows != int(num_req):
        invalid.append(f"csv_rows_{csv_rows}_ne_num_req_{num_req}")
    if num_req is not None and dec != int(num_req):
        invalid.append(f"decision_lines_{dec}_ne_num_req_{num_req}")

    if info1 is None:
        invalid.append("no_router_info_end")
    else:
        counters = info1.get("counters") or info1
        for k in ("tick_errors", "policy_errors", "missing_req_id", "missing_doc_key",
                  "missing_prefix_len", "bad_prefix_len"):
            v = counters.get(k, _find(info1, k))
            if v:
                invalid.append(f"router_{k}={v}")
        inf = _find(info1.get("state", info1), "in_flight")
        if isinstance(inf, list) and any(inf):
            invalid.append(f"router_in_flight_not_zero={inf}")
    if info0 and info0.get("policy") not in (None, prep.get("policy")):
        invalid.append(f"router_policy_{info0.get('policy')}_ne_{prep.get('policy')}")

    if facts.get("workers_alive_end", "1") != "1":
        invalid.append("worker_died_during_run")
    if facts.get("gpu_release_rc", "0") not in ("0", ""):
        invalid.append("gpu_not_released")

    kv_list = None
    if backend == "vllm":
        if not kv:
            invalid.append("no_kv_capacity")
        else:
            kv_list = [w.get("kv_capacity_tokens") for w in kv.get("workers", [])]
            if kv.get("kv_spread_frac") and kv["kv_spread_frac"] > 0.01:
                invalid.append("kv_capacity_mismatch")
            cal_kv = prep.get("kv_capacity_tokens")
            if cal_kv and kv.get("kv_capacity_tokens_min") and \
                    abs(kv["kv_capacity_tokens_min"] - cal_kv) / cal_kv > 0.02:
                invalid.append("kv_capacity_drift")
            if kv.get("problems"):
                invalid.append("vllm_effective_config")

    # disturbed: foreign GPU processes during the load phase, or a CPU load jump
    if foreign:
        disturbed.append("foreign_gpu_process:" + ",".join(f"gpu{x.get('gpu_index')}/pid{x.get('pid')}"
                                                          for x in foreign))
    if post and post.get("compute_apps") and pre and post.get("gpus"):
        uu = {g["uuid"] for g in post["gpus"] if g["index"] in (post.get("target_gpus") or [])}
        left = [x for x in post["compute_apps"] if x.get("gpu_uuid") in uu]
        if left and facts.get("gpu_release_rc", "0") == "0":
            disturbed.append("foreign_gpu_process_post")
    try:
        l_pre = float(pre["loadavg"][0]); l_post = float(post["loadavg"][0])
        lim = max(float(os.environ.get("LOAD1_WARN", "16")), 2 * l_pre)
        if l_post > lim:
            disturbed.append(f"cpu_load:{l_pre}->{l_post}")
    except (TypeError, KeyError, IndexError, ValueError):
        pass

    is_disturbed = bool(disturbed)
    if is_disturbed:
        invalid.extend(f"disturbed:{d}" for d in disturbed)
    valid = not invalid

    def fnum(k):
        try:
            return float(facts[k])
        except (KeyError, ValueError):
            return None

    timing = {k: fnum(k) for k in ("t_start", "t_workers_up", "t_router_up", "t_load_start",
                                     "t_load_end", "t_stopped")}
    if timing["t_start"] and timing["t_stopped"] and timing["t_load_start"] and timing["t_load_end"]:
        timing["t_over_s"] = round((timing["t_stopped"] - timing["t_start"])
                                   - (timing["t_load_end"] - timing["t_load_start"]), 1)
    timing["worker_startup_s"] = [int(x) for x in facts.get("worker_startup_s", "").split(",") if x]

    base = prep.get("result_base")
    att_root = None
    attempt = 1
    if base:
        out_root = prep["out_root"]
        rel = os.path.relpath(base, out_root)
        att_root = os.path.join(out_root, "_attempts", rel)
        attempt = len(glob.glob(os.path.join(att_root, "*"))) + 1 + int(os.path.exists(base + ".meta.json"))

    cm = prep.get("cost_model")
    vllm_version = None
    if backend == "vllm":
        try:
            from importlib.metadata import version
            vllm_version = version("vllm")
        except Exception:  # noqa: BLE001 - recorded as unknown
            vllm_version = None
    meta.update({
        "format": "run-1",
        "experiment": prep.get("experiment"), "config_name": prep.get("config_name"),
        "policy": prep.get("policy"), "label": prep.get("policy"), "seed": prep.get("seed"),
        "attempt": attempt, "backend": backend,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty_files": [ln for ln in _git("status", "--porcelain").splitlines() if ln.strip()],
        "result_code_hash": prep.get("result_code_hash"),
        "config_file": prep.get("config_file"), "config_sha256": prep.get("config_sha256"),
        "config_copy": prep.get("config_copy"),
        "rate_rps": plan.get("rate_rps"), "q_cap_eff": plan.get("q_cap_eff"),
        "workload_sha256": plan.get("workload_sha256") or (lg or {}).get("workload_sha256"),
        "num_req": num_req, "expected_duration_s": plan.get("expected_duration_s"),
        "group": prep.get("group"), "n_workers": prep.get("n_workers"),
        "gpus": [int(x) for x in facts.get("gpus", "").split(",") if x != ""],
        "ports": [int(x) for x in facts.get("ports", "").split(",") if x != ""],
        "router_port": int(facts["router_port"]) if facts.get("router_port") else None,
        "model": prep.get("model"),
        "model_revision": facts.get("model_revision"),
        "vllm_cmd_example": facts.get("vllm_cmd"),
        "vllm_flags_sha256": sha256_file(os.path.join(REPO, "env", "vllm_flags.env")),
        "vllm_version": vllm_version,
        "env_versions_sha256": sha256_file(os.path.join(REPO, "env", "versions.txt")),
        "kv_capacity": kv, "kv_cache_tokens": kv_list,
        "cost_model": {"path": cm, "sha256": sha256_file(os.path.join(REPO, cm)) if cm else None,
                       "router_reported": (info0 or {}).get("cost_model")},
        "policy_params": prep.get("policy_params"), "q_cap_env": facts.get("q_cap_env") or None,
        "control_period_s": prep.get("control_period_s"),
        "timing": timing,
        "snapshots": {"pre": _snap_summary(pre), "post": _snap_summary(post)},
        "foreign_gpu_during_load": foreign,
        "router_info_start": info0,
        "router_info_end": info1,
        "worker_metrics_end": _worker_metrics(rd),
        "counts": {"csv_rows": csv_rows, "decision_lines": dec, "control_lines": ctl},
        "loadgen_exit": lg_exit,
        "check_run": {"rc": facts.get("check_run_rc"), "advisory": True},
        "warmup_requests": facts.get("warmup"),
        "run_dir": os.path.relpath(rd, REPO),
        "valid": valid, "invalid_reasons": invalid,
        "disturbed": is_disturbed, "disturbed_reasons": disturbed,
        "finalized_at": time.time(),
    })
    tmp = os.path.join(rd, "meta.json.tmp")
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=1, default=str)
    os.replace(tmp, os.path.join(rd, "meta.json"))

    if base and not a.no_place:
        os.makedirs(os.path.dirname(base), exist_ok=True)
        old = [base + s for s in (".csv", ".jsonl", ".meta.json") if os.path.exists(base + s)]
        if old:
            dst = os.path.join(att_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
            os.makedirs(dst, exist_ok=True)
            # meta first: a result without meta.json counts as "not finished"
            for s in (".meta.json", ".csv", ".jsonl"):
                if os.path.exists(base + s):
                    shutil.move(base + s, os.path.join(dst, os.path.basename(base) + s))
        if os.path.exists(csv_p):
            os.replace(csv_p, base + ".csv")
        if os.path.exists(jl_p):
            os.replace(jl_p, base + ".jsonl")
        os.replace(os.path.join(rd, "meta.json"), base + ".meta.json")
        shutil.copy(base + ".meta.json", os.path.join(rd, "meta.final.json"))
    print(f"valid={str(valid).lower()} disturbed={str(is_disturbed).lower()} "
          f"reasons={';'.join(invalid) or '-'} -> {base}.*")
    return 0 if valid else (21 if is_disturbed else 20)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for nm in ("prepare", "codehash"):
        p = sub.add_parser(nm)
        p.add_argument("--config", required=True); p.add_argument("--name", required=True)
        p.add_argument("--policy", required=True); p.add_argument("--seed", type=int, required=True)
        p.add_argument("--backend", default="vllm", choices=["vllm", "fake"])
        p.add_argument("--policy-params"); p.add_argument("--cost-model")
        p.add_argument("--overrides", help="JSON of load_gen overrides (rate, rate_unit, num_req, duration_s)")
        if nm == "prepare":
            p.add_argument("--group", required=True, choices=["A", "B"])
            p.add_argument("--out-root", required=True); p.add_argument("--out")
            p.add_argument("--allow-uncalibrated", action="store_true"); p.add_argument("--force", action="store_true")
    p = sub.add_parser("finalize"); p.add_argument("--run-dir", required=True)
    p.add_argument("--no-place", action="store_true")
    a = ap.parse_args(argv)
    return {"prepare": cmd_prepare, "codehash": cmd_codehash, "finalize": cmd_finalize}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
