"""Synthetic open-loop load generator for the EE451 KV-cache-aware router (plan 04, T1-T7).

Usage (see `python load_gen.py -h`):

    python load_gen.py run  --config configs/E1.yaml --name len8k_s0.8_r0.75 --seed 0 \
                            --out results/E1/len8k_s0.8_r0.75/ours_seed0.csv \
                            --meta results/E1/len8k_s0.8_r0.75/ours_seed0.meta.json \
                            [--url http://127.0.0.1:8000/v1/completions] [overrides]
    python load_gen.py plan --config configs/E1.yaml --name len8k_s0.8_r0.75 --seed 0 --json
    python load_gen.py plan --config configs/E2.yaml --all [--q-cap 4]
    python load_gen.py list --config configs/E1.yaml --field configs|policies|seeds [--name N]

The policy name is never an input: the request sequence depends only on (config, seed).

=====================================================================================
EXACT DEFINITION OF THE WORKLOAD (cross-check target for tools/check_kb.py)
=====================================================================================
Notation: D = num_docs, s = zipf_s, q = q_len, N = num_req. Documents are indexed d = 0..D-1.

1. Popularity is defined over *ranks* i = 0..D-1 (rank 0 = hottest). `Resolved.probs[i]` is the
   share of rank i. Without drift, rank i IS document i for the whole run.

   Whales: `whales: [{share: w_0, prefix_len: L_0?}, ...]` (W entries) or the shorthand
   `whale_share: w` (== whales: [{share: w}] when w > 0; w = 0 means "no whale").
     - ranks 0..W-1 are the whales:            p_i = w_i
     - ranks W..D-1 share the rest by Zipf(s): p_{W+j} = (1 - sum(w)) * (j+1)^(-s) / sum_{k=1..D-W} k^(-s)
       for j = 0..D-W-1.  s = 0 gives a uniform split.  W = 0 gives plain Zipf over all D docs.
     - Every whale must be at least as hot as rank W (the hottest non-whale), sum(w) < 1, D > W.
   (W = 1 reproduces plan 04 exactly: p_0 = w, p_i = (1-w) i^-s / sum_{j=1..D-1} j^-s.)

2. Prefix length is a fixed property of each document (not of the rank):
     doc_len[d] = lens[d mod len(lens)]   where lens = prefix_len (int -> [int], list -> list)
     except whale documents with an explicit `prefix_len`: doc_len[i] = whales[i].prefix_len.
   Request token count = doc_len[d] + q (1 digit = 1 token).

3. Hotspot drift (default OFF; `drift_period_s: 0` or absent).  With drift_period_s = P > 0
   the mapping rank -> document changes every P seconds of *scheduled* time, measured from the
   first request: epoch(r) = floor((t[r] - t[0]) / P).  perm_0 = identity.  For e >= 1, perm_e is
   derived from perm_{e-1} with the RNG stream (5, e):
     - rotating ranks R = whale ranks (0..W-1), or [0] when there are no whales;
     - for each r in R in order: candidates = documents not currently at a rotating rank, with the
       same doc_len as perm[r] when drift_same_len (default true); prefer candidates that were never
       at a rotating rank before (fall back to all candidates when exhausted); pick
       pool[floor(u * len(pool))] with one u from the stream; swap it with perm[r] (the old hot
       document takes the new document's old rank);
     - drift_mode "all" additionally reshuffles every non-rotating rank (Fisher-Yates driven by the
       same stream, within each prefix-length class when drift_same_len, classes in ascending
       length order, positions in ascending rank order).  drift_mode "hot" (default) does not.
   Request r goes to document key_idx[r] = perm_{epoch(r)}[rank_idx[r]].  Shares per rank (and per
   prefix length when drift_same_len) are unchanged by drift; per-document shares are not.
   NOTE: epochs are in seconds, so with drift on, changing only `rate` changes the key sequence.

4. Random streams (numpy PCG64(SeedSequence(entropy=seed, spawn_key=...)), only Generator.random()):
     (1, d)        document d's digits: floor(10u), doc_len[d] values
     (2,)          arrivals: t = cumsum(-ln(1-u)) / rate_rps  (t[0] is the first gap, not 0)
     (3, attempt)  ranks: rank = searchsorted(cumsum(probs), u, side="right"), cdf[-1] forced to 1.0
     (4,)          question digits, N*q values filled row by row
     (5, e)        drift epoch e (only when drift is on)
   Deterministic redraw: attempt = 0, 1, ... up to 16; the first attempt whose realised share of
   every checked rank is within 2 percentage points of its configured share is used.  Checked
   ranks: all whale ranks; else rank 0 when p_0 > p_1; else (uniform, s = 0) the realised largest
   rank count is compared with 1/D.  Realised shares are computed on ranks (= documents without drift).

5. Rates: rate_unit "rps" -> rate_rps = rate.  "x_total_qcap" -> rate_rps = rate * n_workers * q_cap_eff
   with q_cap_eff = 1 / sum_L (share_L / q_cap[L]) (traffic-weighted harmonic mean; share_L = sum of
   probs of documents with doc_len == L; single length -> q_cap[L]).  Calibration is read from the
   experiment's inline `calibration` block or from `calibration_from: configs/E0.yaml`.

6. Request count: `num_req: N`, or `duration_s: D_s` -> N = ceil50(max(min_num_req, rate_rps * D_s)),
   min_num_req default 1000 (per-config or top-level).  Giving both in a config is an error.

7. Identifiers: key = f"d{d:04d}", req_id = f"s{seed}-{r:06d}" (r = arrival order).  Request body
   bytes = '{"model":<json model>,"prompt":"' + doc digits + question digits +
   '","max_tokens":1,"stream":true,"stream_options":{"include_usage":true}}'.  Headers: X-Doc-Key,
   X-Req-Id, X-Prefix-Len (= doc_len[d], without the question).
   workload_sha256 = sha256("loadgen-seq-v1\\n" + for each r:
       f"{req_id}\\t{t:.6f}\\t{key}\\t{prefix_len}\\t{sha256(body).hexdigest()}\\n").
   The config name is NOT hashed (identical configs under different names hash identically).
=====================================================================================
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import math
import os
import platform
import signal
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import yaml

FORMAT = "loadgen-1"
HASH_TAG = b"loadgen-seq-v1\n"
DEFAULT_URL = "http://localhost:8000/v1/completions"
REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
CSV_COLUMNS = ["req_id", "t", "key", "prefix_len", "ttft_ms", "prompt_tokens", "cached_tokens", "failed"]
CSV_HEADER = ",".join(CSV_COLUMNS)
TOP_SHARE_TOL = 0.02          # 2 percentage points
MAX_ATTEMPTS = 16
LATE_MS = 50.0                # a request is "late" when sent > 50 ms after its scheduled time
LATE_FRAC_MAX = 0.01
FAIL_FRAC_MAX = 0.005
DEFAULT_MIN_NUM_REQ = 1000
FAIL_REASONS = ["timeout", "http_4xx", "http_5xx", "transport", "bad_chunk", "stream_error",
                "no_first_token", "no_usage", "shed", "aborted"]
BODY_TAIL = b'","max_tokens":1,"stream":true,"stream_options":{"include_usage":true}}'

KNOWN_TOP = {"experiment", "model", "n_workers", "slo_ms", "warmup_frac", "q_len", "control_period_s",
             "cost_model", "configs", "policies", "seeds", "calibration", "calibration_from",
             "min_num_req", "description"}
KNOWN_CFG = {"name", "num_docs", "prefix_len", "zipf_s", "whale_share", "whales", "rate", "rate_unit",
             "num_req", "duration_s", "min_num_req", "drift_period_s", "drift_mode", "drift_same_len",
             "expect_replication", "policies", "working_set_target", "note"}


class ConfigError(ValueError):
    """Bad configuration or failed self-check. The CLI maps it to exit code 2."""


def _warn(msg: str) -> None:
    print(f"[load_gen] WARNING: {msg}", file=sys.stderr, flush=True)


def _rng(seed: int, *key: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=seed, spawn_key=tuple(key))))


def _digit_bytes(u: np.ndarray) -> np.ndarray:
    return (np.minimum(np.floor(u * 10.0), 9).astype(np.uint8) + 48)


def _ceil50(x: float) -> int:
    return int(50 * math.ceil(x / 50.0 - 1e-9))


# ----------------------------------------------------------------------------------------------
# T1: experiment loading and resolution
# ----------------------------------------------------------------------------------------------

@dataclass
class Experiment:
    path: str
    raw: dict
    experiment: str
    model: str
    n_workers: int
    slo_ms: float
    warmup_frac: float
    q_len: int
    control_period_s: float
    cost_model: str | None
    configs: list
    policies: list
    seeds: list
    calibration: dict          # {"kv_capacity_tokens": int|None, "q_cap": {int: float|None}, "source": str}
    min_num_req: int

    def config(self, name: str) -> dict:
        for c in self.configs:
            if c.get("name") == name:
                return c
        raise ConfigError(f"config '{name}' not found in {self.path} "
                          f"(have: {', '.join(str(c.get('name')) for c in self.configs)})")

    def config_names(self) -> list:
        return [c["name"] for c in self.configs]

    def policies_for(self, name: str) -> list:
        """Per-config `policies:` override, else the file-level list."""
        return list(self.config(name).get("policies") or self.policies)


def _resolve_path(p: str, base_file: str | None = None) -> str:
    if os.path.isabs(p):
        return p
    cands = [os.path.abspath(p), os.path.join(REPO_ROOT, p)]
    if base_file:
        cands.append(os.path.join(os.path.dirname(os.path.abspath(base_file)), p))
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[1]


def _norm_calibration(cal: dict | None, source: str) -> dict:
    cal = dict(cal or {})
    qc = {}
    for k, v in (cal.get("q_cap") or {}).items():
        qc[int(k)] = None if v is None else float(v)
    kv = cal.get("kv_capacity_tokens")
    return {"kv_capacity_tokens": None if kv is None else int(kv), "q_cap": qc, "source": source}


def _load_calibration(raw: dict, path: str, depth: int = 0) -> dict:
    if "calibration" in raw and raw["calibration"] is not None:
        return _norm_calibration(raw["calibration"], path)
    ref = raw.get("calibration_from")
    if ref:
        if depth > 3:
            raise ConfigError("calibration_from chain too deep")
        rp = _resolve_path(ref, path)
        if not os.path.exists(rp):
            raise ConfigError(f"{path}: calibration_from '{ref}' not found")
        try:
            with open(rp) as f:
                other = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError) as e:
            raise ConfigError(f"cannot read calibration file {rp}: {e}") from e
        cal = _load_calibration(other, rp, depth + 1)
        return cal
    return _norm_calibration(None, path)


def load_experiment(path: str) -> Experiment:
    """Read an experiment YAML (contract section 4, plus whales / drift / duration_s extensions)."""
    try:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"cannot read {path}: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    for k in raw:
        if k not in KNOWN_TOP:
            _warn(f"{path}: unknown top-level field '{k}'")
    configs = raw.get("configs") or []
    if not isinstance(configs, list) or not configs:
        raise ConfigError(f"{path}: 'configs' must be a non-empty list")
    names = set()
    for c in configs:
        if not isinstance(c, dict) or "name" not in c:
            raise ConfigError(f"{path}: every config needs a 'name'")
        if c["name"] in names:
            raise ConfigError(f"{path}: duplicate config name '{c['name']}'")
        names.add(c["name"])
        for k in c:
            if k not in KNOWN_CFG:
                _warn(f"{path}: config '{c['name']}': unknown field '{k}'")
    return Experiment(
        path=path, raw=raw,
        experiment=str(raw.get("experiment", "")),
        model=str(raw.get("model", "Qwen/Qwen3-8B")),
        n_workers=int(raw.get("n_workers", 3)),
        slo_ms=float(raw.get("slo_ms", 2000)),
        warmup_frac=float(raw.get("warmup_frac", 0.10)),
        q_len=int(raw.get("q_len", 256)),
        control_period_s=float(raw.get("control_period_s", 30)),
        cost_model=raw.get("cost_model"),
        configs=configs,
        policies=list(raw.get("policies") or []),
        seeds=[int(s) for s in (raw.get("seeds") or [0])],
        calibration=_load_calibration(raw, path),
        min_num_req=int(raw.get("min_num_req", DEFAULT_MIN_NUM_REQ)),
    )


@dataclass
class Resolved:
    name: str
    model: str
    q_len: int
    n_workers: int
    num_docs: int
    lens: list
    doc_len: list               # length num_docs, fixed per document
    zipf_s: float
    whale_share: float          # total share of all whales (0 = none)
    whales: list                # [{"doc": i, "share": w, "prefix_len": L}]
    probs: list                 # share per popularity rank (== per document when drift is off)
    rate: float
    rate_unit: str
    q_cap_eff: float | None
    q_cap_by_len: dict          # {L: q_cap} for the lengths present (None where not calibrated)
    rate_rps: float
    num_req: int
    duration_s: float | None
    min_num_req: int
    expected_duration_s: float  # analytic num_req / rate_rps
    len_share: dict             # {L: configured request share}
    working_set_tokens: int
    working_set_x_single: float | None
    working_set_target: float | None
    kv_capacity_tokens: int | None
    drift: dict                 # {"period_s": float, "mode": str, "same_len": bool, "rotating_ranks": [...]}
    expect_replication: bool | None
    policies: list
    checked_ranks: list | None  # ranks checked by the 2 pp rule; None = uniform tie mode
    warnings: list = field(default_factory=list)

    def to_meta(self) -> dict:
        return {
            "num_docs": self.num_docs, "lens": self.lens, "zipf_s": self.zipf_s,
            "whale_share": self.whale_share, "whales": self.whales,
            "rate": self.rate, "rate_unit": self.rate_unit, "n_workers": self.n_workers,
            "q_cap_eff": self.q_cap_eff, "q_cap_by_len": {str(k): v for k, v in self.q_cap_by_len.items()},
            "rate_rps": self.rate_rps, "num_req": self.num_req, "duration_s": self.duration_s,
            "q_len": self.q_len, "model": self.model,
            "len_share": {str(k): v for k, v in self.len_share.items()},
            "working_set_tokens": self.working_set_tokens,
            "working_set_x_single": self.working_set_x_single,
            "kv_capacity_tokens": self.kv_capacity_tokens,
            "drift": self.drift, "expect_replication": self.expect_replication,
            "expected_duration_s": self.expected_duration_s,
        }


def popularity(num_docs: int, zipf_s: float, whale_shares: list) -> np.ndarray:
    """Share per rank (section 1 of the module docstring)."""
    W = len(whale_shares)
    rest = num_docs - W
    p = np.zeros(num_docs, dtype=np.float64)
    p[:W] = whale_shares
    if rest > 0:
        j = np.arange(1, rest + 1, dtype=np.float64)
        z = j ** (-float(zipf_s))
        p[W:] = (1.0 - float(sum(whale_shares))) * z / z.sum()
    return p


def _parse_whales(cfg: dict, name: str) -> list:
    ws = cfg.get("whale_share")
    wl = cfg.get("whales")
    if wl and ws:
        raise ConfigError(f"{name}: give either whale_share or whales, not both")
    out = []
    if wl:
        if not isinstance(wl, list):
            raise ConfigError(f"{name}: whales must be a list of {{share, prefix_len}}")
        for w in wl:
            if not isinstance(w, dict) or "share" not in w:
                raise ConfigError(f"{name}: each whale needs a 'share'")
            pl = w.get("prefix_len")
            out.append({"share": float(w["share"]), "prefix_len": None if pl is None else int(pl)})
    elif ws:
        out.append({"share": float(ws), "prefix_len": None})
    for w in out:
        if not (0.0 < w["share"] < 1.0):
            raise ConfigError(f"{name}: whale share must be in (0, 1), got {w['share']}")
        if w["prefix_len"] is not None and w["prefix_len"] < 1:
            raise ConfigError(f"{name}: whale prefix_len must be >= 1")
    return out


def _parse_qcap_override(q_cap) -> dict | float | None:
    if q_cap is None or isinstance(q_cap, (int, float)):
        return q_cap
    if isinstance(q_cap, dict):
        return {int(k): (None if v is None else float(v)) for k, v in q_cap.items()}
    if isinstance(q_cap, str):
        q_cap = q_cap.strip()
        if q_cap.startswith("{"):
            return _parse_qcap_override(json.loads(q_cap))
        return float(q_cap)
    raise ConfigError(f"bad q_cap override {q_cap!r}")


def resolve(exp: Experiment, name: str, *, rate=None, rate_unit=None, num_req=None, duration_s=None,
            n_workers=None, q_cap=None) -> Resolved:
    """Resolve one config item into concrete numbers. `q_cap` may be a scalar (all lengths) or a
    {len: value} dict; it overrides the calibration (local testing / pre-E0 checks only).
    Raises ConfigError (exit code 2 on the CLI)."""
    cfg = exp.config(name)
    warns = []
    q_len = exp.q_len
    R = int(n_workers if n_workers is not None else exp.n_workers)
    if R < 1:
        raise ConfigError(f"{name}: n_workers must be >= 1")

    D = cfg.get("num_docs")
    if D is None or int(D) < 1:
        raise ConfigError(f"{name}: num_docs must be >= 1")
    D = int(D)
    pl = cfg.get("prefix_len")
    if pl is None:
        raise ConfigError(f"{name}: prefix_len missing")
    lens = [int(x) for x in (pl if isinstance(pl, list) else [pl])]
    if not lens or min(lens) < 1:
        raise ConfigError(f"{name}: prefix_len values must be >= 1")
    s = float(cfg.get("zipf_s", 0.0))
    if s < 0:
        raise ConfigError(f"{name}: zipf_s must be >= 0")

    whales = _parse_whales(cfg, name)
    W = len(whales)
    wsum = sum(w["share"] for w in whales)
    if W:
        if D <= W:
            raise ConfigError(f"{name}: num_docs ({D}) must exceed the number of whales ({W})")
        if wsum >= 1.0:
            raise ConfigError(f"{name}: whale shares sum to {wsum} >= 1")
    probs = popularity(D, s, [w["share"] for w in whales])
    if W:
        head = probs[W]
        for i, w in enumerate(whales):
            if w["share"] < head - 1e-12:
                raise ConfigError(f"{name}: whale {i} (share {w['share']}) is not the hottest key; "
                                  f"the hottest non-whale doc has share {head:.4f}")

    doc_len = [lens[d % len(lens)] for d in range(D)]
    for i, w in enumerate(whales):
        if w["prefix_len"] is not None:
            doc_len[i] = w["prefix_len"]
        w_out = w
        w_out["doc"] = i
        w_out["prefix_len"] = doc_len[i]
    all_lens = sorted(set(doc_len))
    for L in all_lens:
        if L % 16:
            warns.append(f"{name}: prefix length {L} is not a multiple of 16 (vLLM block size)")
    if len(lens) > 1 and D % len(lens):
        warns.append(f"{name}: num_docs {D} is not a multiple of len(prefix_len) = {len(lens)}")

    len_share = {L: 0.0 for L in all_lens}
    for d in range(D):
        len_share[doc_len[d]] += float(probs[d])

    # q_cap
    cal = exp.calibration
    qc = dict(cal["q_cap"])
    ov = _parse_qcap_override(q_cap)
    if isinstance(ov, dict):
        qc.update(ov)
    elif ov is not None:
        qc = {L: float(ov) for L in set(qc) | set(all_lens)}
    q_cap_by_len = {L: qc.get(L) for L in all_lens}
    missing = [L for L in all_lens if len_share[L] > 0 and not q_cap_by_len[L]]
    if missing:
        q_cap_eff = None
    else:
        q_cap_eff = 1.0 / sum(len_share[L] / q_cap_by_len[L] for L in all_lens if len_share[L] > 0)

    rate_v = float(rate if rate is not None else cfg.get("rate", 0))
    unit = str(rate_unit if rate_unit is not None else cfg.get("rate_unit", "rps"))
    if unit == "rps":
        rate_rps = rate_v
    elif unit == "x_total_qcap":
        if q_cap_eff is None:
            raise ConfigError(f"{name}: calibration.q_cap is null for prefix length(s) {missing} "
                              f"(E0 not backfilled yet; use --q-cap X for local testing)")
        rate_rps = rate_v * R * q_cap_eff
    else:
        raise ConfigError(f"{name}: unknown rate_unit '{unit}' (rps | x_total_qcap)")
    if not rate_rps > 0:
        raise ConfigError(f"{name}: rate_rps must be > 0 (got {rate_rps})")

    min_req = int(cfg.get("min_num_req", exp.min_num_req))
    if num_req is not None:
        N, dur = int(num_req), None
    elif duration_s is not None:
        dur = float(duration_s)
        N = _ceil50(max(min_req, rate_rps * dur))
    else:
        has_n, has_d = cfg.get("num_req") is not None, cfg.get("duration_s") is not None
        if has_n and has_d:
            raise ConfigError(f"{name}: give num_req or duration_s, not both")
        if has_n:
            N, dur = int(cfg["num_req"]), None
        elif has_d:
            dur = float(cfg["duration_s"])
            N = _ceil50(max(min_req, rate_rps * dur))
        else:
            raise ConfigError(f"{name}: need num_req or duration_s")
    if N < 1:
        raise ConfigError(f"{name}: num_req must be >= 1")

    # drift
    period = float(cfg.get("drift_period_s") or 0.0)
    if period < 0:
        raise ConfigError(f"{name}: drift_period_s must be >= 0")
    mode = str(cfg.get("drift_mode", "hot"))
    if mode not in ("hot", "all"):
        raise ConfigError(f"{name}: drift_mode must be 'hot' or 'all'")
    same_len = bool(cfg.get("drift_same_len", True))
    rot = list(range(W)) if W else [0]
    if period > 0:
        for r in rot:
            cands = [d for d in range(D) if d not in rot and (not same_len or doc_len[d] == doc_len[r])]
            if not cands:
                raise ConfigError(f"{name}: drift needs another document of length {doc_len[r]} "
                                  f"to rotate rank {r} into")
        if not same_len and len(all_lens) > 1:
            warns.append(f"{name}: drift_same_len=false with mixed lengths: per-length shares and "
                         f"q_cap_eff hold only for the first epoch")
    drift = {"period_s": period, "mode": mode, "same_len": same_len,
             "rotating_ranks": rot} if period > 0 else {"period_s": 0.0}

    kv = cal["kv_capacity_tokens"]
    ws_tokens = int(sum(doc_len) + D * q_len)
    ws_x = ws_tokens / kv if kv else None
    ws_target = cfg.get("working_set_target")
    if ws_target is not None and ws_x is not None and abs(ws_x / float(ws_target) - 1) > 0.10:
        warns.append(f"{name}: working set is {ws_x:.2f} x single-GPU KV capacity, target "
                     f"{ws_target} (num_docs probably not backfilled from E0)")

    if W:
        checked = list(range(W))
    elif D == 1 or probs[0] > probs[1] * (1 + 1e-9):
        checked = [0]
    else:
        checked = None
    er = cfg.get("expect_replication")

    return Resolved(
        name=name, model=exp.model, q_len=q_len, n_workers=R, num_docs=D, lens=lens, doc_len=doc_len,
        zipf_s=s, whale_share=wsum, whales=whales, probs=[float(x) for x in probs],
        rate=rate_v, rate_unit=unit, q_cap_eff=q_cap_eff, q_cap_by_len=q_cap_by_len, rate_rps=rate_rps,
        num_req=N, duration_s=dur, min_num_req=min_req, expected_duration_s=N / rate_rps,
        len_share=len_share, working_set_tokens=ws_tokens, working_set_x_single=ws_x,
        working_set_target=None if ws_target is None else float(ws_target), kv_capacity_tokens=kv,
        drift=drift, expect_replication=None if er is None else bool(er),
        policies=exp.policies_for(name), checked_ranks=checked, warnings=warns,
    )


# ----------------------------------------------------------------------------------------------
# T2: workload generation
# ----------------------------------------------------------------------------------------------

@dataclass
class Workload:
    seed: int
    t: np.ndarray               # float64[N], scheduled send time (s) relative to start
    rank_idx: np.ndarray        # int64[N], popularity rank drawn for each request
    key_idx: np.ndarray         # int64[N], document actually requested (== rank_idx without drift)
    prefix_len: np.ndarray      # int64[N], doc_len[key_idx]
    req_id: list
    key: list
    key_stream_attempt: int
    top_check: dict
    epoch: np.ndarray | None    # int64[N] drift epoch per request (None when drift is off)
    perms: np.ndarray | None    # int64[n_epochs, D]: perms[e][rank] = document (None when off)
    body_head: bytes = b""
    doc_bytes: list | None = None   # list[bytes] per document (materialize=True)
    qmat: np.ndarray | None = None  # uint8[N, q_len] ASCII digits (materialize=True)

    @property
    def docs(self) -> list:
        return [b.decode("ascii") for b in self.doc_bytes] if self.doc_bytes is not None else None

    def q(self, r: int) -> str:
        return self.qmat[r].tobytes().decode("ascii")

    def prompt(self, r: int) -> str:
        return self.doc_bytes[int(self.key_idx[r])].decode("ascii") + self.q(r)

    def body(self, r: int) -> bytes:
        return self.body_head + self.doc_bytes[int(self.key_idx[r])] + self.qmat[r].tobytes() + BODY_TAIL

    def headers(self, r: int) -> dict:
        return {"Content-Type": "application/json", "X-Doc-Key": self.key[r],
                "X-Req-Id": self.req_id[r], "X-Prefix-Len": str(int(self.prefix_len[r]))}


def body_head(model: str) -> bytes:
    return b'{"model":' + json.dumps(model).encode() + b',"prompt":"'


def _top_check(res: Resolved, rank: np.ndarray) -> dict:
    N = len(rank)
    counts = np.bincount(rank, minlength=res.num_docs)
    real = counts / N
    out = []
    if res.checked_ranks is None:
        r = int(np.argmax(counts))
        out.append({"rank": r, "cfg": 1.0 / res.num_docs, "real": float(real[r])})
    else:
        for r in res.checked_ranks:
            out.append({"rank": r, "cfg": res.probs[r], "real": float(real[r])})
    for o in out:
        o["diff_pp"] = 100.0 * (o["real"] - o["cfg"])
    ok = all(abs(o["real"] - o["cfg"]) <= TOP_SHARE_TOL + 1e-12 for o in out)
    top = max(out, key=lambda o: o["cfg"])
    return {"checked": out, "top_rank": top["rank"], "top_share_cfg": top["cfg"],
            "top_share_real": top["real"], "top_share_diff_pp": top["diff_pp"], "pass": bool(ok)}


def drift_perms(res: Resolved, seed: int, n_epochs: int) -> np.ndarray:
    """perms[e][rank] = document during drift epoch e (section 3 of the module docstring)."""
    D = res.num_docs
    perm = np.arange(D, dtype=np.int64)
    out = [perm.copy()]
    if res.drift.get("period_s", 0) <= 0:
        return np.array(out * max(1, n_epochs))
    rot = res.drift["rotating_ranks"]
    same = res.drift["same_len"]
    dl = res.doc_len
    ever_hot = set(int(perm[r]) for r in rot)
    for e in range(1, n_epochs):
        rng = _rng(seed, 5, e)
        perm = perm.copy()
        for r in rot:
            cur = int(perm[r])
            holders = set(int(perm[x]) for x in rot)
            cand = [d for d in range(D) if d not in holders and (not same or dl[d] == dl[cur])]
            fresh = [d for d in cand if d not in ever_hot]
            pool = fresh or cand
            u = float(rng.random())
            if not pool:
                continue
            d = pool[min(int(u * len(pool)), len(pool) - 1)]
            j = int(np.nonzero(perm == d)[0][0])
            perm[r], perm[j] = perm[j], perm[r]
            ever_hot.add(d)
        if res.drift["mode"] == "all":
            rest = [i for i in range(D) if i not in rot]
            classes = {}
            for i in rest:
                L = dl[int(perm[i])] if same else 0
                classes.setdefault(L, []).append(i)
            for L in sorted(classes):
                pos = classes[L]
                vals = [int(perm[i]) for i in pos]
                for k in range(len(vals) - 1, 0, -1):     # Fisher-Yates
                    j = min(int(float(rng.random()) * (k + 1)), k)
                    vals[k], vals[j] = vals[j], vals[k]
                for i, v in zip(pos, vals):
                    perm[i] = v
        out.append(perm.copy())
    return np.array(out)


def build_workload(res: Resolved, seed: int, *, materialize: bool = True) -> Workload:
    """Generate the request sequence for (config, seed). Pure function of (res, seed).
    materialize=False skips document / question digits (fast; for check_kb)."""
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool) or seed < 0:
        raise ConfigError(f"seed must be a non-negative integer, got {seed!r}")
    seed = int(seed)
    N, D = res.num_req, res.num_docs

    u = _rng(seed, 2).random(N)
    t = np.cumsum(-np.log1p(-u)) / res.rate_rps

    cdf = np.cumsum(np.asarray(res.probs, dtype=np.float64))
    cdf[-1] = 1.0
    chk, rank, attempt = None, None, 0
    for attempt in range(MAX_ATTEMPTS):
        uk = _rng(seed, 3, attempt).random(N)
        rank = np.minimum(np.searchsorted(cdf, uk, side="right"), D - 1).astype(np.int64)
        chk = _top_check(res, rank)
        if chk["pass"]:
            break
    else:
        raise ConfigError(f"{res.name} seed {seed}: hottest-key share off by "
                          f"{chk['top_share_diff_pp']:.2f} pp after {MAX_ATTEMPTS} redraws "
                          f"(num_req={N} too small?)")

    epoch = perms = None
    if res.drift.get("period_s", 0) > 0:
        epoch = np.floor((t - t[0]) / res.drift["period_s"]).astype(np.int64)
        perms = drift_perms(res, seed, int(epoch[-1]) + 1)
        key_idx = perms[epoch, rank]
    else:
        key_idx = rank.copy()

    dl = np.asarray(res.doc_len, dtype=np.int64)
    wl = Workload(
        seed=seed, t=t, rank_idx=rank, key_idx=key_idx, prefix_len=dl[key_idx],
        req_id=[f"s{seed}-{r:06d}" for r in range(N)],
        key=[f"d{int(d):04d}" for d in key_idx],
        key_stream_attempt=attempt, top_check=chk, epoch=epoch, perms=perms,
        body_head=body_head(res.model),
    )
    if materialize:
        wl.doc_bytes = [_digit_bytes(_rng(seed, 1, d).random(res.doc_len[d])).tobytes() for d in range(D)]
        if res.q_len > 0:
            wl.qmat = _digit_bytes(_rng(seed, 4).random(N * res.q_len)).reshape(N, res.q_len)
        else:
            wl.qmat = np.zeros((N, 0), dtype=np.uint8)
    return wl


# ----------------------------------------------------------------------------------------------
# T3: hash, T4: self-check
# ----------------------------------------------------------------------------------------------

def workload_sha256(res: Resolved, wl: Workload) -> str:
    if wl.doc_bytes is None:
        raise ValueError("workload_sha256 needs a materialized workload")
    h = hashlib.sha256(HASH_TAG)
    for r in range(len(wl.t)):
        bh = hashlib.sha256(wl.body(r)).hexdigest()
        h.update(f"{wl.req_id[r]}\t{wl.t[r]:.6f}\t{wl.key[r]}\t{int(wl.prefix_len[r])}\t{bh}\n".encode())
    return h.hexdigest()


def selfcheck(res: Resolved, wl: Workload, *, verbose: bool = True) -> dict:
    N = len(wl.t)
    chk = wl.top_check
    # prefix length is a fixed property of each document
    expect = [res.lens[d % len(res.lens)] for d in range(res.num_docs)]
    for w in res.whales:
        expect[w["doc"]] = w["prefix_len"]
    len_ok = expect == list(res.doc_len) and bool(
        np.all(wl.prefix_len == np.asarray(res.doc_len, dtype=np.int64)[wl.key_idx]))
    if not len_ok:
        raise ConfigError(f"{res.name}: prefix length is not a fixed property of the document (bug)")

    pl = wl.prefix_len
    tok = pl + res.q_len
    len_dist = {}
    for L in sorted(res.len_share):
        m = pl == L
        len_dist[str(L)] = {"n_docs": int(sum(1 for x in res.doc_len if x == L)),
                            "req_share_cfg": res.len_share[L], "req_share_real": float(m.mean()),
                            "token_share_real": float(tok[m].sum() / tok.sum())}
    realised_rate = N / float(wl.t[-1])
    rate_dev = realised_rate / res.rate_rps - 1
    out = {"top_key": f"rank{chk['top_rank']}" if wl.perms is not None else f"d{chk['top_rank']:04d}",
           "top_share_cfg": chk["top_share_cfg"], "top_share_real": chk["top_share_real"],
           "top_share_diff_pp": chk["top_share_diff_pp"], "checked": chk["checked"],
           "pass": bool(chk["pass"] and len_ok), "len_dist": len_dist,
           "realised_rate_rps": realised_rate, "rate_rel_dev": rate_dev}
    if abs(rate_dev) > 0.10:
        _warn(f"{res.name}: realised arrival rate deviates {100 * rate_dev:+.1f}% from {res.rate_rps:.3f} rps")
    if wl.perms is not None:
        rot = res.drift["rotating_ranks"]
        out["drift_hot_by_epoch"] = [[int(p[r]) for r in rot] for p in wl.perms]
    if verbose:
        _print_selfcheck(res, wl, out)
    return out


def _print_selfcheck(res: Resolved, wl: Workload, sc: dict) -> None:
    p = lambda *a: print(*a, file=sys.stderr)
    qe = "null" if res.q_cap_eff is None else f"{res.q_cap_eff:.4f}"
    wsx = "null" if res.working_set_x_single is None else f"{res.working_set_x_single:.3f}"
    p(f"[load_gen] {res.name} seed={wl.seed}: rate_rps={res.rate_rps:.4f} q_cap_eff={qe} "
      f"num_req={res.num_req} duration={wl.t[-1]:.1f}s working_set={res.working_set_tokens} tok "
      f"({wsx} x single)")
    lab = "rank" if wl.perms is not None else "key"
    p(f"  {lab:>8} {'len':>6} {'cfg':>8} {'real':>8} {'diff_pp':>8}")
    counts = np.bincount(wl.rank_idx, minlength=res.num_docs) / len(wl.t)
    top = list(range(min(10, res.num_docs)))
    for i in top:
        name = f"r{i}" if wl.perms is not None else f"d{i:04d}"
        p(f"  {name:>8} {res.doc_len[i]:>6} {res.probs[i]:8.4f} {counts[i]:8.4f} "
          f"{100 * (counts[i] - res.probs[i]):8.2f}")
    if res.num_docs > 10:
        rc, rr = sum(res.probs[10:]), float(counts[10:].sum())
        p(f"  {'rest':>8} {'':>6} {rc:8.4f} {rr:8.4f} {100 * (rr - rc):8.2f}")
    for L, v in sc["len_dist"].items():
        p(f"  len {L:>6}: docs={v['n_docs']} req_share cfg={v['req_share_cfg']:.4f} "
          f"real={v['req_share_real']:.4f} token_share={v['token_share_real']:.4f}")
    p(f"  realised rate {sc['realised_rate_rps']:.4f} rps ({100 * sc['rate_rel_dev']:+.1f}%), "
      f"key_stream_attempt={wl.key_stream_attempt}, selfcheck={'PASS' if sc['pass'] else 'FAIL'}")
    if wl.perms is not None:
        p(f"  drift: period {res.drift['period_s']}s mode {res.drift['mode']}, hot docs per epoch "
          f"{sc['drift_hot_by_epoch']}")


def plan_dict(exp: Experiment, res: Resolved, wl: Workload, seed: int, sc: dict) -> dict:
    return {
        "config_file": exp.path, "config_name": res.name, "seed": seed,
        "resolved": res.to_meta(),
        "q_cap_eff": res.q_cap_eff, "rate_rps": res.rate_rps, "num_req": res.num_req,
        "expected_duration_s": float(wl.t[-1]),
        "workload_sha256": workload_sha256(res, wl),
        "key_stream_attempt": wl.key_stream_attempt,
        "selfcheck": sc,
        "calibration": {"source": exp.calibration["source"],
                        "kv_capacity_tokens": exp.calibration["kv_capacity_tokens"],
                        "q_cap": {str(k): v for k, v in exp.calibration["q_cap"].items()}},
        "policies": res.policies, "expect_replication": res.expect_replication,
        "warnings": res.warnings,
    }


# ----------------------------------------------------------------------------------------------
# T5: sending
# ----------------------------------------------------------------------------------------------

@dataclass
class SendOpts:
    timeout_s: float = 60.0
    max_in_flight: int = 2000
    start_delay_s: float = 1.0
    abort_min: int = 50
    abort_frac: float = 0.05
    late_ms: float = LATE_MS
    handle_signals: bool = True


@dataclass
class SendResult:
    ttft_ms: list
    prompt_tokens: list
    cached_tokens: list
    failed: list
    reason: list
    lag_ms: np.ndarray
    stats: dict


class _Fail(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason)
        self.reason, self.detail = reason, detail


async def _request(client, url: str, body: bytes, headers: dict, t_send: float):
    first = usage = None
    async with client.stream("POST", url, content=body, headers=headers) as resp:
        if resp.status_code != 200:
            txt = (await resp.aread())[:300]
            raise _Fail("http_5xx" if resp.status_code >= 500 else "http_4xx",
                        f"status {resp.status_code}: {txt!r}")
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                raise _Fail("bad_chunk", data[:300])
            if not isinstance(obj, dict):
                raise _Fail("bad_chunk", data[:300])
            if "error" in obj:
                raise _Fail("stream_error", data[:300])
            if first is None and obj.get("choices"):
                first = (time.perf_counter() - t_send) * 1000.0
            if obj.get("usage"):
                usage = obj["usage"]
    if first is None:
        raise _Fail("no_first_token")
    if not usage or usage.get("prompt_tokens") is None:
        raise _Fail("no_usage")
    details = usage.get("prompt_tokens_details")
    missing = not isinstance(details, dict) or details.get("cached_tokens") is None
    cached = 0 if missing else int(details["cached_tokens"])
    return first, int(usage["prompt_tokens"]), cached, missing


async def send_all(res: Resolved, wl: Workload, url: str, opts: SendOpts | None = None) -> SendResult:
    import httpx
    opts = opts or SendOpts()
    N = len(wl.t)
    ttft, ptok, ctok = [None] * N, [None] * N, [None] * N
    failed, reason = [True] * N, [None] * N
    lag = np.full(N, np.nan)
    st = {"in_flight": 0, "max_in_flight_seen": 0, "n_failed": 0, "abort": None,
          "n_missing_details": 0, "n_logged": 0}
    abort_thresh = max(opts.abort_min, opts.abort_frac * N)

    def fail(r, why, detail=""):
        failed[r], reason[r] = True, why
        st["n_failed"] += 1
        if st["n_logged"] < 20:
            st["n_logged"] += 1
            print(f"[load_gen] fail {wl.req_id[r]}: {why} {detail}"[:400], file=sys.stderr, flush=True)
        if st["n_failed"] > abort_thresh and st["abort"] is None:
            st["abort"] = "fail_frac"
            _warn(f"aborting: {st['n_failed']} failures > {abort_thresh:.0f}")

    loop = asyncio.get_running_loop()
    installed = []
    if opts.handle_signals:
        def on_sig():
            if st["abort"] is None:
                st["abort"] = "signal"
                _warn("signal received: stop dispatching")
        for sg in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sg, on_sig)
                installed.append(sg)
            except (NotImplementedError, RuntimeError, ValueError):
                pass

    limits = httpx.Limits(max_connections=None, max_keepalive_connections=200, keepalive_expiry=30)
    timeout = httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0)
    tasks = []
    try:
        async with httpx.AsyncClient(http2=False, trust_env=False, limits=limits, timeout=timeout) as client:
            t0 = time.perf_counter() + opts.start_delay_s
            t_start_unix = time.time() + opts.start_delay_s

            async def one(r):
                t_send = time.perf_counter()
                lag[r] = (t_send - (t0 + wl.t[r])) * 1000.0
                if st["in_flight"] >= opts.max_in_flight:
                    fail(r, "shed")
                    return
                st["in_flight"] += 1
                st["max_in_flight_seen"] = max(st["max_in_flight_seen"], st["in_flight"])
                try:
                    f, p, c, miss = await asyncio.wait_for(
                        _request(client, url, wl.body(r), wl.headers(r), t_send), opts.timeout_s)
                    ttft[r], ptok[r], ctok[r], failed[r] = f, p, c, False
                    if miss:
                        st["n_missing_details"] += 1
                except _Fail as e:
                    fail(r, e.reason, e.detail)
                except (asyncio.TimeoutError, TimeoutError):
                    fail(r, "timeout")
                except httpx.HTTPError as e:
                    fail(r, "transport", f"{type(e).__name__}: {e}")
                except asyncio.CancelledError:
                    fail(r, "aborted")
                    raise
                except Exception as e:  # noqa: BLE001 - any other client-side error is a transport failure
                    fail(r, "transport", f"{type(e).__name__}: {e}")
                finally:
                    st["in_flight"] -= 1

            for r in range(N):
                if st["abort"]:
                    break
                delay = t0 + wl.t[r] - time.perf_counter()
                if delay > 0:
                    await asyncio.sleep(delay)
                if st["abort"]:
                    break
                tasks.append(asyncio.create_task(one(r)))
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            t_end_unix = time.time()
    finally:
        for sg in installed:
            loop.remove_signal_handler(sg)

    dispatched = len(tasks)
    for r in range(dispatched, N):
        failed[r], reason[r] = True, "aborted"
    reasons = {k: 0 for k in FAIL_REASONS}
    for r in range(N):
        if failed[r]:
            reasons[reason[r] or "transport"] = reasons.get(reason[r] or "transport", 0) + 1
    n_failed = int(sum(failed))
    lv = lag[~np.isnan(lag)]
    ok = [r for r in range(N) if not failed[r]]
    stats = {
        "t_start_unix": t_start_unix, "t_end_unix": t_end_unix, "n_rows": N, "n_dispatched": dispatched,
        "n_failed": n_failed, "failed_frac": n_failed / N, "fail_reasons": reasons,
        "lag_ms": {"p50": float(np.percentile(lv, 50)) if lv.size else None,
                   "p99": float(np.percentile(lv, 99)) if lv.size else None,
                   "max": float(lv.max()) if lv.size else None},
        "late_frac": float((lv > opts.late_ms).sum() / N),
        "max_in_flight_seen": st["max_in_flight_seen"],
        "n_token_mismatch": int(sum(1 for r in ok if ptok[r] != int(wl.prefix_len[r]) + res.q_len)),
        "n_missing_details": st["n_missing_details"],
        "cached_all_zero": bool(ok) and sum(ctok[r] for r in ok) == 0,
        "aborted": st["abort"],
    }
    if stats["lag_ms"]["p99"] is not None and stats["lag_ms"]["p99"] > 10:
        _warn(f"send lag p99 = {stats['lag_ms']['p99']:.1f} ms (> 10 ms)")
    if stats["n_token_mismatch"]:
        _warn(f"{stats['n_token_mismatch']} successful requests have prompt_tokens != prefix_len + q_len")
    if stats["cached_all_zero"]:
        _warn("cached_tokens is 0 for every request (vLLM not returning prompt_tokens_details?)")
    return SendResult(ttft, ptok, ctok, failed, reason, lag, stats)


# ----------------------------------------------------------------------------------------------
# T6: CSV and meta.json
# ----------------------------------------------------------------------------------------------

def _atomic_write(path: str, text: str) -> None:
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_csv(path: str, wl: Workload, sr: SendResult, *, with_send_lag: bool = False) -> None:
    cols = CSV_COLUMNS + (["send_lag_ms"] if with_send_lag else [])
    lines = [",".join(cols)]
    for r in range(len(wl.t)):
        head = f"{wl.req_id[r]},{wl.t[r]:.6f},{wl.key[r]},{int(wl.prefix_len[r])}"
        if sr.failed[r]:
            row = f"{head},,,,1"
        else:
            row = f"{head},{sr.ttft_ms[r]:.3f},{sr.prompt_tokens[r]},{sr.cached_tokens[r]},0"
        if with_send_lag:
            row += "," + ("" if np.isnan(sr.lag_ms[r]) else f"{sr.lag_ms[r]:.3f}")
        lines.append(row)
    _atomic_write(path, "\n".join(lines) + "\n")


def update_meta(path: str, loadgen: dict) -> None:
    """Read-modify-atomic-write: replace only the top-level 'loadgen' key."""
    meta = {}
    if os.path.exists(path):
        try:
            with open(path) as f:
                meta = json.load(f)
            if not isinstance(meta, dict):
                meta = {}
        except (OSError, ValueError):
            _warn(f"{path} unreadable; rewriting with only the loadgen key")
            meta = {}
    meta["loadgen"] = loadgen
    _atomic_write(path, json.dumps(meta, indent=2, sort_keys=False) + "\n")


def _raise_nofile() -> None:
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        for target in (hard, 65536, 10240):
            if target == resource.RLIM_INFINITY:
                continue
            if target > soft:
                try:
                    resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
                    break
                except (ValueError, OSError):
                    continue
        print(f"[load_gen] RLIMIT_NOFILE soft={resource.getrlimit(resource.RLIMIT_NOFILE)[0]}",
              file=sys.stderr)
    except Exception:  # noqa: BLE001
        pass


# ----------------------------------------------------------------------------------------------
# T7: CLI
# ----------------------------------------------------------------------------------------------

def _overrides(a) -> dict:
    return {"rate": a.rate, "rate_unit": a.rate_unit, "num_req": a.num_req, "duration_s": a.duration_s,
            "n_workers": a.n_workers, "q_cap": a.q_cap}


def _prepare(exp, name, seed, ov, verbose=True):
    res = resolve(exp, name, **ov)
    for w in res.warnings:
        _warn(w)
    wl = build_workload(res, seed)
    sc = selfcheck(res, wl, verbose=verbose)
    if not sc["pass"]:
        raise ConfigError(f"{name} seed {seed}: self-check failed")
    return res, wl, sc


def cmd_plan(a) -> int:
    exp = load_experiment(a.config)
    ov = _overrides(a)
    if a.all:
        rc, rows = 0, []
        print(f"[load_gen] calibration source {exp.calibration['source']}: "
              f"kv={exp.calibration['kv_capacity_tokens']} q_cap={exp.calibration['q_cap']}", file=sys.stderr)
        for name in exp.config_names():
            for seed in ([a.seed] if a.seed is not None else exp.seeds):
                try:
                    res, wl, sc = _prepare(exp, name, seed, ov, verbose=False)
                    d = plan_dict(exp, res, wl, seed, sc)
                    rows.append(d)
                    if not a.json:
                        qe = "null" if res.q_cap_eff is None else f"{res.q_cap_eff:.3f}"
                        wsx = ("null" if res.working_set_x_single is None
                               else f"{res.working_set_x_single:.2f}")
                        print(f"{name}\tseed={seed}\trate_rps={res.rate_rps:.3f}\tnum_req={res.num_req}\t"
                              f"q_cap_eff={qe}\tdur={d['expected_duration_s']:.0f}s\tws_x={wsx}\t"
                              f"attempt={wl.key_stream_attempt}\ttop={sc['top_share_real']:.3f}"
                              f"/{sc['top_share_cfg']:.3f}\tsha={d['workload_sha256'][:12]}\t"
                              f"policies={','.join(res.policies)}\tPASS")
                except ConfigError as e:
                    rc = 2
                    rows.append({"config_name": name, "seed": seed, "error": str(e)})
                    if not a.json:
                        print(f"{name}\tseed={seed}\tERROR: {e}")
        if a.json:
            print(json.dumps(rows, indent=2))
        return rc
    if a.name is None or a.seed is None:
        raise ConfigError("plan needs --name and --seed (or --all)")
    res, wl, sc = _prepare(exp, a.name, a.seed, ov)
    d = plan_dict(exp, res, wl, a.seed, sc)
    if a.json:
        print(json.dumps(d, indent=2))
    else:
        print(f"rate_rps={res.rate_rps:.4f} q_cap_eff={res.q_cap_eff} num_req={res.num_req} "
              f"expected_duration_s={d['expected_duration_s']:.1f} workload_sha256={d['workload_sha256']}")
    return 0


def cmd_list(a) -> int:
    exp = load_experiment(a.config)
    if a.field == "configs":
        vals = exp.config_names()
    elif a.field == "policies":
        vals = exp.policies_for(a.name) if a.name else exp.policies
    else:
        vals = exp.seeds
    for v in vals:
        print(v)
    return 0


def cmd_run(a) -> int:
    exp = load_experiment(a.config)
    res, wl, sc = _prepare(exp, a.name, a.seed, _overrides(a))
    sha = workload_sha256(res, wl)
    print(f"[load_gen] workload_sha256={sha}", file=sys.stderr)
    _raise_nofile()
    gc.collect()
    gc.freeze()
    opts = SendOpts(timeout_s=a.timeout_s, max_in_flight=a.max_in_flight, start_delay_s=a.start_delay_s)
    sr = asyncio.run(send_all(res, wl, a.url, opts))
    st = sr.stats
    write_csv(a.out, wl, sr, with_send_lag=a.send_lag_col)
    valid = (st["n_rows"] == res.num_req and st["failed_frac"] < FAIL_FRAC_MAX
             and st["late_frac"] <= LATE_FRAC_MAX and st["aborted"] is None)
    loadgen = {
        "format": FORMAT, "config_file": a.config, "config_name": a.name, "seed": a.seed,
        "mode": "synthetic", "url": a.url,
        "resolved": res.to_meta(), "workload_sha256": sha, "key_stream_attempt": wl.key_stream_attempt,
        "selfcheck": sc, "send": st, "valid_loadgen": bool(valid),
        "calibration_source": exp.calibration["source"],
        "numpy_version": np.__version__, "python_version": platform.python_version(),
    }
    if a.meta:
        update_meta(a.meta, loadgen)
    ok = [x for x, f in zip(sr.ttft_ms, sr.failed) if not f]
    if ok:
        arr = np.asarray(ok)
        print(f"[load_gen] {a.name} seed={a.seed}: ok={len(ok)}/{res.num_req} mean={arr.mean():.1f} "
              f"p50={np.percentile(arr, 50):.1f} p99={np.percentile(arr, 99):.1f} ms; "
              f"lag p99={st['lag_ms']['p99']:.2f} ms late_frac={st['late_frac']:.4f}", file=sys.stderr)
    if st["aborted"]:
        return 4
    return 0 if valid else 3


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="load_gen.py", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, need_seed):
        p.add_argument("--config", required=True)
        p.add_argument("--name")
        p.add_argument("--seed", type=int, required=need_seed)
        p.add_argument("--rate", type=float)
        p.add_argument("--rate-unit", choices=["rps", "x_total_qcap"])
        p.add_argument("--num-req", type=int)
        p.add_argument("--duration-s", type=float)
        p.add_argument("--n-workers", type=int)
        p.add_argument("--q-cap", help="scalar or JSON {len: q_cap}; overrides calibration (local tests)")

    pr = sub.add_parser("run", help="generate, self-check, send, write CSV + meta.json")
    common(pr, True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--meta")
    pr.add_argument("--url", default=DEFAULT_URL)
    pr.add_argument("--timeout-s", type=float, default=60.0)
    pr.add_argument("--max-in-flight", type=int, default=2000)
    pr.add_argument("--start-delay-s", type=float, default=1.0)
    pr.add_argument("--send-lag-col", action="store_true",
                    help="append a 9th CSV column send_lag_ms (off by default: contract has 8 columns)")
    pp = sub.add_parser("plan", help="print resolved parameters, hash, self-check; sends nothing")
    common(pp, False)
    pp.add_argument("--all", action="store_true")
    pp.add_argument("--json", action="store_true")
    pl = sub.add_parser("list", help="print configs / policies / seeds, one per line")
    pl.add_argument("--config", required=True)
    pl.add_argument("--field", required=True, choices=["configs", "policies", "seeds"])
    pl.add_argument("--name", help="with --field policies: per-config override")
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        if a.cmd == "plan":
            return cmd_plan(a)
        if a.cmd == "list":
            return cmd_list(a)
        if a.name is None:
            raise ConfigError("run needs --name")
        return cmd_run(a)
    except ConfigError as e:
        print(f"[load_gen] ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
