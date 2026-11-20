"""T1-T2: discover runs, load CSV / JSONL / meta.json, align on req_id, warm-up removal."""
from __future__ import annotations

import csv
import json
import math
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml

CSV_COLS = ["req_id", "t", "key", "prefix_len", "ttft_ms", "prompt_tokens", "cached_tokens", "failed"]
DEC_FIELDS = ["ts", "req_id", "key", "policy", "worker", "n", "matched", "est",
              "in_flight", "pending_ms", "decision_us"]
DEC_LIST_FIELDS = ["matched", "est", "in_flight", "pending_ms"]
PERIODIC = ("cacheroute", "cacheroute_affinity", "ours_replicate", "ours_full")
RUN_RE = re.compile(r"^(?P<policy>.+)_seed(?P<seed>\d+)\.csv$")
# Fields of a config entry that do not define a "sweep group" (plan 06 T5).
# duration_s replaces num_req in the real YAMLs; expect_replication differs between rate levels of one sweep.
SWEEP_EXCLUDE = ("name", "rate", "num_req", "duration_s", "expect_replication", "policies", "seeds")


class SchemaError(Exception):
    def __init__(self, code: str, detail: str = ""):
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail


@dataclass
class Run:
    experiment: str
    config: str
    policy: str
    seed: int
    base: str                      # path without extension
    cfg: dict                      # merged effective config (top level + entry [+ meta config_copy])
    status: str = "ok"             # ok | missing
    meta: dict | None = None
    csv: pd.DataFrame | None = None
    dec: pd.DataFrame | None = None
    controls: list = field(default_factory=list)
    dones: pd.DataFrame | None = None
    n_bad_tail: int = 0
    aligned: pd.DataFrame | None = None
    unmatched: pd.DataFrame | None = None
    invalid: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    t0_hat: float | None = None
    period_cut_t: float | None = None   # own estimate of the end of the first control period (plan time)
    paths: dict = field(default_factory=dict)   # optional explicit {csv, jsonl, meta} (check-run)

    def path(self, kind: str) -> str:
        if kind in self.paths and self.paths[kind]:
            return self.paths[kind]
        return self.base + {"csv": ".csv", "jsonl": ".jsonl", "meta": ".meta.json"}[kind]

    @property
    def run_id(self) -> str:
        return f"{self.config}/{self.policy}_seed{self.seed}"

    @property
    def valid(self) -> bool:
        return self.status == "ok" and not self.invalid

    def flag(self, code: str):
        if code not in self.invalid:
            self.invalid.append(code)

    def warn(self, code: str):
        if code not in self.warnings:
            self.warnings.append(code)


# ----------------------------------------------------------------------------- config

def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or "configs" not in cfg:
        raise ValueError(f"{path}: not an experiment YAML (no 'configs' list)")
    cfg.setdefault("experiment", os.path.splitext(os.path.basename(path))[0])
    cfg.setdefault("warmup_frac", 0.10)
    cfg.setdefault("slo_ms", 2000)
    cfg.setdefault("q_len", 256)
    cfg.setdefault("n_workers", 3)
    cfg.setdefault("control_period_s", 30)
    cfg.setdefault("policies", [])
    cfg.setdefault("seeds", [0])
    cfg["_path"] = path
    if not cfg.get("calibration") and cfg.get("calibration_from"):
        # PLAN section 6 item 6: calibration is kept only in configs/E0.yaml; others reference it
        ref = cfg["calibration_from"]
        cands = [ref, os.path.join(os.path.dirname(os.path.abspath(path)), os.path.basename(ref)),
                 os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ref)]
        for c in cands:
            if os.path.exists(c):
                with open(c) as f:
                    cfg["calibration"] = (yaml.safe_load(f) or {}).get("calibration") or {}
                break
    return cfg


def entry_policies(cfg: dict, entry: dict) -> list:
    return list(entry.get("policies") or cfg.get("policies") or [])


def entry_seeds(cfg: dict, entry: dict) -> list:
    return list(entry.get("seeds") or cfg.get("seeds") or [0])


TOP_KEYS = ("experiment", "model", "n_workers", "slo_ms", "warmup_frac", "q_len", "control_period_s",
            "cost_model", "calibration")


def merged_entry(cfg: dict, entry: dict) -> dict:
    out = {k: cfg[k] for k in TOP_KEYS if k in cfg}
    out.update(entry)
    return out


def sweep_key(entry: dict) -> str:
    return json.dumps({k: v for k, v in entry.items() if k not in SWEEP_EXCLUDE}, sort_keys=True, default=str)


# ----------------------------------------------------------------------------- discovery

def discover_runs(cfg: dict, results_root: str) -> tuple[list[Run], list[str]]:
    """Expected runs from the YAML matrix; returns (runs, warnings about stray files)."""
    exp = cfg["experiment"]
    runs, warns = [], []
    names = set()
    for entry in cfg["configs"]:
        name = entry["name"]
        names.add(name)
        d = os.path.join(results_root, exp, name)
        expected = set()
        for pol in entry_policies(cfg, entry):
            for seed in entry_seeds(cfg, entry):
                base = os.path.join(d, f"{pol}_seed{int(seed)}")
                expected.add(os.path.basename(base) + ".csv")
                r = Run(exp, name, pol, int(seed), base, merged_entry(cfg, entry))
                if not os.path.exists(base + ".csv"):
                    r.status = "missing"
                runs.append(r)
        if os.path.isdir(d):
            for fn in sorted(os.listdir(d)):
                if RUN_RE.match(fn) and fn not in expected:
                    warns.append(f"stray_file_not_in_matrix:{exp}/{name}/{fn}")
    ed = os.path.join(results_root, exp)
    if os.path.isdir(ed):
        for sub in sorted(os.listdir(ed)):
            if os.path.isdir(os.path.join(ed, sub)) and sub not in names:
                warns.append(f"stray_config_dir_not_in_matrix:{exp}/{sub}")
    return runs, warns


# ----------------------------------------------------------------------------- loaders

def _to_float(s: str) -> float:
    s = (s or "").strip()
    if s == "" or s.lower() in ("nan", "none", "null"):
        return math.nan
    return float(s)


def load_csv(path: str) -> pd.DataFrame:
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise SchemaError("bad_csv_schema", "empty file")
    header = [h.strip() for h in rows[0]]
    missing = [c for c in CSV_COLS if c not in header]
    if missing:
        raise SchemaError("bad_csv_schema", f"missing columns {missing}; header={header}")
    idx = {c: header.index(c) for c in header}
    recs = []
    for ri, row in enumerate(rows[1:]):
        if not row or all(not x.strip() for x in row):
            continue
        row = row + [""] * (len(header) - len(row))
        g = lambda c: row[idx[c]].strip()  # noqa: E731
        try:
            failed_s = g("failed").lower()
            failed = 1 if failed_s in ("1", "true", "1.0") else 0
            recs.append({
                "row_idx": ri,
                "req_id": g("req_id"),
                "t_raw": g("t"),
                "t": _to_float(g("t")),
                "key": g("key"),
                "prefix_len": _to_float(g("prefix_len")),
                "ttft_ms": _to_float(g("ttft_ms")),
                "prompt_tokens": _to_float(g("prompt_tokens")),
                "cached_tokens": _to_float(g("cached_tokens")),
                "failed_col": failed,
                **({"send_lag_ms": _to_float(g("send_lag_ms"))} if "send_lag_ms" in idx else {}),
            })
        except ValueError as e:
            raise SchemaError("bad_csv_schema", f"row {ri + 2}: {e}")
    df = pd.DataFrame(recs)
    if df.empty:
        df = pd.DataFrame(columns=["row_idx", "req_id", "t_raw", "t", "key", "prefix_len", "ttft_ms",
                                   "prompt_tokens", "cached_tokens", "failed_col"])
    # failed = CSV failed==1, or failed==0 but no TTFT (plan 06 section 3.0)
    df["fail"] = (df["failed_col"] == 1) | df["ttft_ms"].isna()
    df["usage_ok"] = df["prompt_tokens"].notna() & df["cached_tokens"].notna()
    df["ok"] = (~df["fail"]) & df["usage_ok"]
    return df


def load_jsonl(path: str, n_workers: int | None = None) -> dict:
    """Returns {decisions: DataFrame, controls: [dict], dones: DataFrame|None, extras: [dict],
    n_bad_tail: int, errors: [codes], warnings: [codes]}."""
    out = {"decisions": None, "controls": [], "dones": None, "extras": [], "n_bad_tail": 0,
           "errors": [], "warnings": []}
    if not path or not os.path.exists(path):
        out["errors"].append("missing_jsonl")
        out["decisions"] = pd.DataFrame(columns=DEC_FIELDS)
        return out
    with open(path) as f:
        lines = f.read().split("\n")
    nonempty = [(i, ln) for i, ln in enumerate(lines) if ln.strip()]
    decs, dones = [], []
    for j, (i, ln) in enumerate(nonempty):
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError:
            if j == len(nonempty) - 1:
                out["n_bad_tail"] += 1
                out["warnings"].append("jsonl_truncated_last_line")
                continue
            out["errors"].append("corrupt_jsonl")
            continue
        if not isinstance(obj, dict):
            out["errors"].append("corrupt_jsonl")
            continue
        typ = obj.get("type", "decision" if "worker" in obj and "est" in obj else None)
        if typ == "decision":
            decs.append(obj)
        elif typ == "control":
            out["controls"].append(obj)
        elif typ == "done":
            dones.append(obj)
        else:
            out["extras"].append(obj)
    bad = False
    rows = []
    for o in decs:
        miss = [k for k in DEC_FIELDS if k not in o]
        if miss:
            bad = True
            continue
        R = n_workers or len(o["est"])
        try:
            lens_ok = all(isinstance(o[k], list) and len(o[k]) == R for k in DEC_LIST_FIELDS)
            w = int(o["worker"])
        except (TypeError, ValueError):
            lens_ok, w = False, -1
        if not lens_ok or not (0 <= w < R):
            bad = True
            continue
        rows.append({
            "req_id": str(o["req_id"]), "ts": float(o["ts"]), "key_dec": str(o["key"]),
            "policy_dec": str(o["policy"]), "worker": w, "n_dec": float(o["n"]),
            "matched": [float(x) for x in o["matched"]], "est": [float(x) for x in o["est"]],
            "in_flight": [float(x) for x in o["in_flight"]],
            "pending_ms": [float(x) for x in o["pending_ms"]],
            "decision_us": float(o["decision_us"]),
        })
    if bad:
        out["errors"].append("bad_jsonl_schema")
    out["decisions"] = pd.DataFrame(rows, columns=["req_id", "ts", "key_dec", "policy_dec", "worker", "n_dec",
                                                   "matched", "est", "in_flight", "pending_ms", "decision_us"])
    if dones:
        dd = []
        for o in dones:
            if "req_id" in o and "ttft_router_ms" in o:
                v = o.get("ttft_router_ms")
                dd.append({"req_id": str(o["req_id"]),
                           "ttft_router_ms": float(v) if v is not None else math.nan,
                           "done_status": o.get("status")})
        if dd:
            ddf = pd.DataFrame(dd)
            if ddf["req_id"].duplicated().any():
                out["warnings"].append("dup_done_rows")
                ddf = ddf.drop_duplicates("req_id", keep="first")
            out["dones"] = ddf
    out["controls"].sort(key=lambda c: float(c.get("ts", 0.0)))
    return out


def load_meta(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def meta_get(meta: dict | None, *keys, default=None):
    """First present key among top-level meta, meta['loadgen'], meta['loadgen']['resolved']."""
    if not meta:
        return default
    for k in keys:
        for d in (meta, meta.get("loadgen") or {}, (meta.get("loadgen") or {}).get("resolved") or {}):
            if isinstance(d, dict) and d.get(k) is not None:
                return d[k]
    return default


def is_synthetic(meta: dict | None) -> bool:
    if not meta:
        return False
    return bool(meta.get("synthetic")) or str(meta.get("backend", "")).lower() == "fake"


# ----------------------------------------------------------------------------- alignment

def align(csvdf: pd.DataFrame, dec: pd.DataFrame, dones: pd.DataFrame | None = None):
    """Outer join on req_id. Returns (aligned, unmatched, dup_flag). Duplicates go to unmatched."""
    um = []
    dup = False
    c_dup = csvdf["req_id"].duplicated(keep=False)
    d_dup = dec["req_id"].duplicated(keep=False)
    if c_dup.any():
        dup = True
        for _, r in csvdf[c_dup].iterrows():
            um.append({"req_id": r.req_id, "side": "dup_csv", "t": r.t, "ts": math.nan, "key": r.key,
                       "failed": int(r.fail)})
    if d_dup.any():
        dup = True
        for _, r in dec[d_dup].iterrows():
            um.append({"req_id": r.req_id, "side": "dup_jsonl", "t": math.nan, "ts": r.ts, "key": r.key_dec,
                       "failed": math.nan})
    c = csvdf[~c_dup]
    d = dec[~d_dup]
    m = c.merge(d, on="req_id", how="outer", indicator=True)
    for _, r in m[m["_merge"] == "left_only"].iterrows():
        um.append({"req_id": r.req_id, "side": "csv_only", "t": r.t, "ts": math.nan, "key": r.key,
                   "failed": int(r.fail)})
    for _, r in m[m["_merge"] == "right_only"].iterrows():
        um.append({"req_id": r.req_id, "side": "jsonl_only", "t": math.nan, "ts": r.ts, "key": r.key_dec,
                   "failed": math.nan})
    al = m[m["_merge"] == "both"].drop(columns=["_merge"]).copy()
    al["worker"] = al["worker"].astype(int)
    for col in ("ok", "fail", "usage_ok", "is_warmup"):
        if col in al:
            al[col] = al[col].astype(bool)
    if dones is not None and not dones.empty:
        al = al.merge(dones, on="req_id", how="left")
    else:
        al["ttft_router_ms"] = math.nan
    al = al.sort_values(["ts", "row_idx"], kind="stable").reset_index(drop=True)
    unmatched = pd.DataFrame(um, columns=["req_id", "side", "t", "ts", "key", "failed"])
    return al, unmatched, dup


def warmup_count(csvdf: pd.DataFrame, warmup_frac: float, period_cut_t: float | None = None) -> int:
    n = len(csvdf)
    n_warm = int(math.floor(warmup_frac * n + 1e-9))
    if period_cut_t is not None and n:
        n_warm = max(n_warm, int((csvdf["t"] < period_cut_t - 1e-12).sum()))
    return min(n_warm, n)


def assign_warmup(csvdf: pd.DataFrame, n_warm: int) -> pd.DataFrame:
    """Marks the first n_warm requests by scheduled send time (stable on CSV row index)."""
    order = csvdf.sort_values(["t", "row_idx"], kind="stable").index
    csvdf["is_warmup"] = False
    csvdf.loc[order[:n_warm], "is_warmup"] = True
    return csvdf


def clock_offset(al: pd.DataFrame) -> float | None:
    if al.empty:
        return None
    v = (al["ts"] - al["t"]).to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    return float(v.min()) if len(v) else None
