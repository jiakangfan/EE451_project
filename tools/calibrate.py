#!/usr/bin/env python3
"""E0 calibration helpers (plan 05 T6, lean version; CPU only, never touches a GPU).

    calibrate.py kv --worker gpu=0,port=8001,log=L,metrics=M [--worker ...] [--out J]
                    [--expect-gmu 0.92] [--expect-revision SHA]
        Parse each worker's KV capacity (/metrics `vllm:cache_config_info` labels, startup log as
        fallback), max_num_batched_tokens and snapshot dir.  Exit 1 if an expectation is violated.
    calibrate.py kv-summary --meta 'results/**/*.meta.json' [--out results/E0/kv_capacity.json]
        Collect `kv_capacity` from finished runs' meta.json; print min / spread.
    calibrate.py p99 --csv run.csv [--warmup-frac 0.1]
    calibrate.py qcap-next --config configs/E0.yaml --length 8192 [--family qcap_len]
                    [--results results/E0] [--apply]
        One step of the adaptive q_cap sweep.  Prints exactly one line:
            run <config-name>  |  done q_cap=<x> bound=eq|ge [non_monotonic]  |  ask <reason>
        With --apply, a new level (halving / 1.5x extension / geometric bisection) is appended to
        the YAML (format-preserving, one flow-style line copied from a sibling level).
    calibrate.py qcap-summary --config configs/E0.yaml [--results results/E0] [--out results/E0/qcap_summary.json]
    calibrate.py writeback --config configs/E0.yaml [--kv C] [--qcap 8192=12.5,512=30] [--summary S]
                    [--e0-num-docs] [--apply]
        Write calibration values into the YAML's `calibration:` block (only configs/E0.yaml holds one,
        PLAN 6-6).  --e0-num-docs also sets num_docs of qcap_len* (0.5*C/(L+256)) and qcapfull_len*
        (1.5*C/(L+256)) levels.  Without --apply: prints old -> new only.

q_cap[L] = highest rate whose P99 TTFT <= slo_ms with every lower tested level also passing.
P99 = nearest rank, first warmup_frac of requests (in req order) dropped, failed requests = +inf.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import glob
import json
import math
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------------------- kv

RE_KV_LOG = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens")
RE_BLOCKS_LOG = re.compile(r"(?:num_gpu_blocks|# GPU blocks)[=:\s]+(\d+)")
RE_MNBT = re.compile(r"max_num_batched_tokens['\"]?\s*[=:]\s*(\d+)")
RE_SNAPSHOT = re.compile(r"snapshots/([0-9a-f]{40})")
RE_MAXCONC = re.compile(r"Maximum concurrency for ([\d,]+) tokens per request:\s*([\d.]+)x")
RE_CCI = re.compile(r"^vllm:cache_config_info\{(.*)\}\s+\S+", re.M)
RE_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')


def parse_metrics_cache_info(text: str) -> dict:
    m = RE_CCI.search(text or "")
    return dict(RE_LABEL.findall(m.group(1))) if m else {}


def parse_worker(log_text: str, metrics_text: str) -> dict:
    out: dict = {"source": None}
    cci = parse_metrics_cache_info(metrics_text)
    if cci:
        out["cache_config_info"] = cci
    kv_m = None
    if cci.get("kv_cache_size_tokens", "").isdigit():
        kv_m = int(cci["kv_cache_size_tokens"])
    elif cci.get("num_gpu_blocks", "").isdigit():
        kv_m = int(cci["num_gpu_blocks"]) * int(cci.get("block_size") or 16)
    kv_l = None
    m = RE_KV_LOG.search(log_text or "")
    if m:
        kv_l = int(m.group(1).replace(",", ""))
    if kv_m is not None:
        out.update(kv_capacity_tokens=kv_m, source="metrics")
    elif kv_l is not None:
        out.update(kv_capacity_tokens=kv_l, source="log")
    else:
        mb = RE_BLOCKS_LOG.search(log_text or "")
        mc = RE_MAXCONC.search(log_text or "")
        if mb:
            out.update(kv_capacity_tokens=int(mb.group(1)) * 16, source="log_blocks_x16")
        elif mc:
            out.update(kv_capacity_tokens=int(float(mc.group(2)) * int(mc.group(1).replace(",", ""))),
                       source="concurrency_estimate")
        else:
            out["kv_capacity_tokens"] = None
    out["kv_from_log"] = kv_l
    out["kv_from_metrics"] = kv_m
    mn = RE_MNBT.findall(log_text or "")
    out["max_num_batched_tokens"] = int(mn[-1]) if mn else None
    sn = RE_SNAPSHOT.findall(log_text or "")
    out["snapshot"] = sn[-1] if sn else None
    out["gpu_memory_utilization"] = _float(cci.get("gpu_memory_utilization"))
    epc = cci.get("enable_prefix_caching")
    out["enable_prefix_caching"] = None if epc is None else epc.lower() in ("true", "1")
    out["block_size"] = int(cci["block_size"]) if cci.get("block_size", "").isdigit() else None
    return out


def _float(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _read(p):
    try:
        with open(p, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def cmd_kv(a) -> int:
    workers, problems, warnings = [], [], []
    for spec in a.worker:
        kv = dict(x.split("=", 1) for x in spec.split(","))
        w = parse_worker(_read(kv.get("log", "")), _read(kv.get("metrics", "")))
        w.update(gpu=kv.get("gpu"), port=kv.get("port"), log=kv.get("log"))
        workers.append(w)
        tag = f"GPU {w['gpu']} port {w['port']}"
        if w["kv_capacity_tokens"] is None:  # parse problem, not a misconfiguration: warn only
            warnings.append(f"{tag}: KV capacity not found in /metrics or log (fix the regex in tools/calibrate.py)")
        if a.expect_gmu is not None and w["gpu_memory_utilization"] is not None \
                and abs(w["gpu_memory_utilization"] - a.expect_gmu) > 1e-6:
            problems.append(f"{tag}: gpu_memory_utilization={w['gpu_memory_utilization']} != {a.expect_gmu}")
        if w["enable_prefix_caching"] is False:
            problems.append(f"{tag}: enable_prefix_caching is false")
        if a.expect_revision and w["snapshot"] and w["snapshot"] != a.expect_revision:
            problems.append(f"{tag}: snapshot {w['snapshot']} != {a.expect_revision}")
    kvs = [w["kv_capacity_tokens"] for w in workers if w["kv_capacity_tokens"]]
    out = {"workers": workers, "kv_capacity_tokens_min": min(kvs) if kvs else None,
           "kv_spread_frac": (max(kvs) - min(kvs)) / min(kvs) if kvs else None,
           "max_num_batched_tokens": sorted({w["max_num_batched_tokens"] for w in workers
                                             if w["max_num_batched_tokens"]}),
           "problems": problems, "warnings": warnings}
    s = json.dumps(out, indent=1)
    if a.out:
        _atomic_write(a.out, s)
    print(f"KV capacity: {[w['kv_capacity_tokens'] for w in workers]} "
          f"(source {[w['source'] for w in workers]}), max_num_batched_tokens={out['max_num_batched_tokens']}")
    for p in warnings:
        print(f"WARN: {p}")
    for p in problems:
        print(f"PROBLEM: {p}")
    return 1 if problems else 0


def cmd_kv_summary(a) -> int:
    rows = []
    for p in sorted(glob.glob(a.meta, recursive=True)):
        try:
            with open(p) as f:
                m = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if m.get("backend") != "vllm":
            continue
        for w in (m.get("kv_capacity") or {}).get("workers", []):
            rows.append({"meta": p, "group": m.get("group"), "gpu": w.get("gpu"),
                         "kv_capacity_tokens": w.get("kv_capacity_tokens"), "source": w.get("source"),
                         "max_num_batched_tokens": w.get("max_num_batched_tokens")})
    kvs = [r["kv_capacity_tokens"] for r in rows if r["kv_capacity_tokens"]]
    out = {"rows": rows, "min": min(kvs) if kvs else None, "max": max(kvs) if kvs else None,
           "spread_frac": (max(kvs) - min(kvs)) / min(kvs) if kvs else None,
           "per_gpu": {str(g): sorted({r["kv_capacity_tokens"] for r in rows if r["gpu"] == g})
                       for g in sorted({r["gpu"] for r in rows}, key=str)}}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1))
    if a.out:
        _atomic_write(a.out, json.dumps(out, indent=1))
    return 0 if kvs else 1


# ---------------------------------------------------------------------------------------- p99

def nearest_rank(vals: list[float], q: float) -> float:
    if not vals:
        return math.nan
    s = sorted(vals)
    k = max(1, math.ceil(q * len(s)))
    return s[k - 1]


def run_percentiles(csv_path: str, warmup_frac: float = 0.10) -> dict:
    rows = []
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            rows.append(r)

    def order(r):
        rid = r.get("req_id", "")
        m = re.search(r"(\d+)$", rid)
        return (float(r.get("t") or 0), int(m.group(1)) if m else 0)

    rows.sort(key=order)
    skip = math.ceil(warmup_frac * len(rows))
    vals = []
    for r in rows[skip:]:
        failed = str(r.get("failed", "0")).strip() not in ("0", "", "False", "false")
        v = r.get("ttft_ms")
        vals.append(math.inf if failed or v in (None, "") else float(v))
    return {"n": len(rows), "n_measured": len(vals), "p50": nearest_rank(vals, 0.50),
            "p99": nearest_rank(vals, 0.99), "n_failed": sum(1 for v in vals if v == math.inf)}


def cmd_p99(a) -> int:
    print(json.dumps(run_percentiles(a.csv, a.warmup_frac)))
    return 0


# ---------------------------------------------------------------------------------------- yaml helpers

def _load_yaml(path):
    import yaml
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _atomic_write(path, text):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write(text if text.endswith("\n") else text + "\n")
    os.replace(tmp, path)


def len_label(L: int) -> str:
    return f"len{L // 1024}k" if L >= 1024 and L % 1024 == 0 else f"len{L}"


def level_name(base: str, rate: float) -> str:
    r = round(rate, 1)
    whole = int(r)
    dec = int(round((r - whole) * 10))
    return f"{base}{whole:03d}p{dec}"


# ---------------------------------------------------------------------------------------- qcap sweep

def level_status(results_dir: str, name: str, slo_ms: float, warmup: float, policy="rr", seed=0) -> dict:
    meta_p = os.path.join(results_dir, name, f"{policy}_seed{seed}.meta.json")
    csv_p = os.path.join(results_dir, name, f"{policy}_seed{seed}.csv")
    att_root = os.path.join(os.path.dirname(os.path.abspath(results_dir)), "_attempts",
                            os.path.basename(os.path.abspath(results_dir)), name, f"{policy}_seed{seed}")
    n_old = len(glob.glob(os.path.join(att_root, "*")))
    if not os.path.exists(meta_p):
        return {"status": "none", "attempts": n_old}
    with open(meta_p) as f:
        meta = json.load(f)
    if not meta.get("valid"):
        return {"status": "invalid2" if n_old >= 1 else "invalid", "attempts": n_old + 1,
                "reasons": meta.get("invalid_reasons")}
    pc = run_percentiles(csv_p, warmup)
    return {"status": "pass" if pc["p99"] <= slo_ms else "fail", "p99": pc["p99"], "p50": pc["p50"],
            "attempts": n_old + 1}


def decide(levels: list[dict], counts: dict, max_halve=3, max_extend=2, max_bisect=2) -> dict:
    """Pure decision function.  levels: ascending by rate, each {name, rate, status[, p99]}.
    counts: {"halve": int, "extend": int, "bisect": int} appended so far.
    Returns {"action": "run", "name"} | {"action": "append", "rate", "kind"} | {"action": "done", ...} |
    {"action": "ask", "reason"}."""
    if not levels:
        return {"action": "ask", "reason": "no levels for this length"}
    bad = [lv["name"] for lv in levels if lv["status"] == "invalid2"]
    if bad:
        return {"action": "ask", "reason": f"level {bad[0]} invalid twice"}
    r_p = r_f = None
    for lv in levels:
        st = lv["status"]
        if st in ("none", "invalid"):
            if r_f is None:
                return {"action": "run", "name": lv["name"]}
            continue
        if st == "pass" and r_f is None:
            r_p = lv
        elif st == "fail" and r_f is None:
            r_f = lv
    if r_f is None:
        if counts.get("extend", 0) < max_extend:
            return {"action": "append", "rate": round(1.5 * r_p["rate"], 1), "kind": "extend"}
        return {"action": "done", "q_cap": r_p["rate"], "bound": "ge"}
    if r_p is None:
        if counts.get("halve", 0) < max_halve:
            return {"action": "append", "rate": round(levels[0]["rate"] / 2, 1), "kind": "halve"}
        return {"action": "ask", "reason": f"lowest level {levels[0]['name']} still above SLO after "
                                           f"{max_halve} halvings"}
    non_mono = any(lv["status"] == "pass" and lv["rate"] > r_f["rate"] for lv in levels)
    done = {"action": "done", "q_cap": r_p["rate"], "bound": "eq", "non_monotonic": non_mono}
    if r_f["rate"] / r_p["rate"] < 1.10 or counts.get("bisect", 0) >= max_bisect:
        return done
    r_m = round(math.sqrt(r_p["rate"] * r_f["rate"]), 1)
    if r_m <= r_p["rate"] or r_m >= r_f["rate"]:
        return done
    return {"action": "append", "rate": r_m, "kind": "bisect"}


def family_levels(cfg: dict, L: int, family: str) -> list[dict]:
    out = []
    for c in cfg.get("configs") or []:
        name = str(c.get("name", ""))
        if re.match(rf"^{re.escape(family)}{re.escape(len_label(L)[3:])}_rps", name) and c.get("prefix_len") == L:
            out.append({"name": name, "rate": float(c["rate"])})
    return sorted(out, key=lambda x: x["rate"])


def append_level(path: str, template_name: str, new_name: str, rate: float) -> None:
    """Insert a copy of the template's flow-style line right after the last line of its family."""
    with open(path + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        with open(path) as f:
            lines = f.read().split("\n")
        base = template_name.rsplit("_rps", 1)[0] + "_rps"
        tmpl_i, last_i = None, None
        for i, ln in enumerate(lines):
            m = re.match(r"^\s*-\s*\{\s*name:\s*([^,\s}]+)", ln)
            if not m:
                continue
            if m.group(1) == new_name:
                return  # already there
            if m.group(1) == template_name:
                tmpl_i = i
            if m.group(1).startswith(base):
                last_i = i
        if tmpl_i is None:
            raise SystemExit(f"cannot find flow-style line for {template_name} in {path}")
        new = re.sub(r"(name:\s*)[^,\s}]+", r"\g<1>" + new_name, lines[tmpl_i], count=1)
        new = re.sub(r"(rate:\s*)[0-9.]+", r"\g<1>" + (f"{rate:g}"), new, count=1)
        new = re.sub(r"(num_req:\s*)\d+", lambda m: m.group(1) + str(50 * math.ceil(max(1000, rate * 180) / 50)),
                     new, count=1)
        lines.insert(last_i + 1, new)
        _atomic_write(path, "\n".join(lines).rstrip("\n"))


def sweep_state(results_dir: str, L: int, family: str) -> tuple[str, dict]:
    p = os.path.join(results_dir, f"qcap_state_{family}{len_label(L)[3:]}.json")
    if os.path.exists(p):
        with open(p) as f:
            return p, json.load(f)
    return p, {"halve": 0, "extend": 0, "bisect": 0, "appended": []}


def cmd_qcap_next(a) -> int:
    cfg = _load_yaml(a.config)
    slo, warm = float(cfg.get("slo_ms", 2000)), float(cfg.get("warmup_frac", 0.10))
    for _ in range(4):  # an append is followed by a re-evaluation (the new level is then "none" -> run)
        levels = family_levels(cfg, a.length, a.family)
        for lv in levels:
            lv.update(level_status(a.results, lv["name"], slo, warm))
        st_path, counts = sweep_state(a.results, a.length, a.family)
        d = decide(levels, counts)
        if d["action"] == "run":
            print(f"run {d['name']}")
            return 0
        if d["action"] == "done":
            print(f"done q_cap={d['q_cap']:g} bound={d['bound']}" + (" non_monotonic" if d.get("non_monotonic") else ""))
            return 0
        if d["action"] == "ask":
            print(f"ask {d['reason']}")
            return 0
        tmpl = levels[0]["name"]
        base = tmpl.rsplit("_rps", 1)[0] + "_rps"
        new_name = level_name(base, d["rate"])
        if not a.apply:
            print(f"run {new_name}  # would append {d['kind']} level rate={d['rate']:g} (use --apply)")
            return 0
        append_level(a.config, tmpl, new_name, d["rate"])
        counts[d["kind"]] = counts.get(d["kind"], 0) + 1
        counts.setdefault("appended", []).append({"name": new_name, "rate": d["rate"], "kind": d["kind"]})
        os.makedirs(a.results, exist_ok=True)
        _atomic_write(st_path, json.dumps(counts, indent=1))
        cfg = _load_yaml(a.config)
    print("ask qcap-next did not converge")
    return 0


def cmd_qcap_summary(a) -> int:
    cfg = _load_yaml(a.config)
    slo, warm = float(cfg.get("slo_ms", 2000)), float(cfg.get("warmup_frac", 0.10))
    out = {"slo_ms": slo, "lengths": {}}
    lens = sorted({int(c["prefix_len"]) for c in cfg.get("configs") or [] if isinstance(c.get("prefix_len"), int)})
    for family in ("qcap_len", "qcapfull_len"):
        for L in lens:
            levels = family_levels(cfg, L, family)
            if not levels:
                continue
            for lv in levels:
                lv.update(level_status(a.results, lv["name"], slo, warm))
            _, counts = sweep_state(a.results, L, family)
            d = decide(levels, {"halve": 99, "extend": 99, "bisect": 99})
            entry = {"levels": levels, "decision": d,
                     "q_cap": d.get("q_cap") if d["action"] == "done" else None,
                     "bound": d.get("bound"), "non_monotonic": d.get("non_monotonic", False)}
            out["lengths"].setdefault(family, {})[str(L)] = entry
            print(f"{family}{len_label(L)[3:]}: q_cap={entry['q_cap']} bound={entry['bound']}  "
                  + "  ".join(f"{lv['rate']:g}:{lv['status']}"
                              + (f"({lv['p99']:.0f}ms)" if lv.get('p99') not in (None, math.inf) else "")
                              for lv in levels))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        _atomic_write(a.out, json.dumps(out, indent=1, default=str))
    return 0


# ---------------------------------------------------------------------------------------- writeback

def _replace_value(line: str, key: str, value: str) -> str:
    m = re.match(rf"^(\s*{key}:\s*)([^#]*?)(\s*#.*)?$", line)
    if not m:
        raise SystemExit(f"cannot parse line for {key}: {line!r}")
    return m.group(1) + value + (m.group(3) or "")


def cmd_writeback(a) -> int:
    with open(a.config) as f:
        lines = f.read().split("\n")
    cfg = _load_yaml(a.config)
    cal = cfg.get("calibration")
    if not isinstance(cal, dict):
        raise SystemExit(f"{a.config} has no inline calibration block (only configs/E0.yaml holds one)")
    kv = a.kv
    qcap = {int(k): v for k, v in (cal.get("q_cap") or {}).items()}
    if a.summary:
        with open(a.summary) as f:
            s = json.load(f)
        for L, e in (s.get("lengths", {}).get("qcap_len") or {}).items():
            if e.get("q_cap") is not None:
                qcap[int(L)] = float(e["q_cap"])
    if a.qcap:
        for kvp in a.qcap.split(","):
            k, v = kvp.split("=")
            qcap[int(k)] = float(v)
    changes = []
    in_cal = False
    for i, ln in enumerate(lines):
        if re.match(r"^calibration:\s*(#.*)?$", ln):
            in_cal = True
            continue
        if in_cal and ln and not ln.startswith((" ", "\t")):
            in_cal = False
        if not in_cal:
            continue
        if re.match(r"^\s+kv_capacity_tokens:", ln) and kv is not None:
            new = _replace_value(ln, "kv_capacity_tokens", str(int(kv)))
        elif re.match(r"^\s+q_cap:", ln) and (a.qcap or a.summary):
            flow = "{" + ", ".join(f"{L}: {'null' if v is None else f'{v:g}'}" for L, v in sorted(qcap.items())) + "}"
            new = _replace_value(ln, "q_cap", flow)
        else:
            continue
        if new != ln:
            changes.append((i, ln, new))
    if a.e0_num_docs:
        C = kv if kv is not None else cal.get("kv_capacity_tokens")
        if not C:
            raise SystemExit("--e0-num-docs needs --kv or a filled kv_capacity_tokens")
        for i, ln in enumerate(lines):
            m = re.match(r"^\s*-\s*\{\s*name:\s*(qcap_len|qcapfull_len)[^,]*,.*prefix_len:\s*(\d+)", ln)
            if not m:
                continue
            frac = 0.5 if m.group(1) == "qcap_len" else 1.5
            nd = round(frac * C / (int(m.group(2)) + 256))
            new = re.sub(r"(num_docs:\s*)\d+", lambda mm: mm.group(1) + str(nd), ln, count=1)
            if new != ln:
                changes.append((i, ln, new))
    for i, old, new in changes:
        print(f"- {old.strip()}\n+ {new.strip()}")
    if not changes:
        print("no changes")
    if a.apply and changes:
        for i, _, new in changes:
            lines[i] = new
        _atomic_write(a.config, "\n".join(lines).rstrip("\n"))
        print(f"wrote {a.config}")
    elif changes:
        print("(dry run; add --apply to write)")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("kv"); p.add_argument("--worker", action="append", required=True)
    p.add_argument("--out"); p.add_argument("--expect-gmu", type=float); p.add_argument("--expect-revision")
    p = sub.add_parser("kv-summary"); p.add_argument("--meta", required=True); p.add_argument("--out")
    p = sub.add_parser("p99"); p.add_argument("--csv", required=True); p.add_argument("--warmup-frac", type=float, default=0.10)
    for nm in ("qcap-next", "qcap-summary"):
        p = sub.add_parser(nm); p.add_argument("--config", default="configs/E0.yaml")
        p.add_argument("--results", default="results/E0")
        if nm == "qcap-next":
            p.add_argument("--length", type=int, required=True); p.add_argument("--family", default="qcap_len")
            p.add_argument("--apply", action="store_true")
        else:
            p.add_argument("--out", default="results/E0/qcap_summary.json")
    p = sub.add_parser("writeback"); p.add_argument("--config", default="configs/E0.yaml")
    p.add_argument("--kv", type=int); p.add_argument("--qcap"); p.add_argument("--summary")
    p.add_argument("--e0-num-docs", action="store_true"); p.add_argument("--apply", action="store_true")
    a = ap.parse_args(argv)
    return {"kv": cmd_kv, "kv-summary": cmd_kv_summary, "p99": cmd_p99, "qcap-next": cmd_qcap_next,
            "qcap-summary": cmd_qcap_summary, "writeback": cmd_writeback}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
