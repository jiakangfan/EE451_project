#!/usr/bin/env python3
"""Offline k_b check for the replication policies (plan 03 task F, analytical mode).

    python tools/check_kb.py configs/E2.yaml [--config NAME] [--q-cap JSON|FLOAT]
        [--margin 0.15] [--min-periods 4] [--compare-p9] [--params JSON]
        [--allow GLOB ...] [--strict] [--json OUT]

For every config of an experiment that runs P7 / P8 / P9 it computes each key's expected
rate λ_b = p_b · Λ, u_b = λ_b / q_cap(n_b) and P7's k_b = min(R, max(1, ceil(u_b − 1e-9)))
(the same replication_core.k_target the router uses), and fails a config in which no key
reaches k_b >= 2, suggesting the whale share that would.

Relative mode: with rate_unit x_total_qcap and a single prefix length, u_b = p_b · rate · R
does not depend on q_cap, so the check works before E0 back-fills calibration.q_cap.

--compare-p9 runs one planning period of P7 and P9 (replication_core.plan_period with
decide_k_p7 / decide_k_ours) on the expected rates and prints both sides of every P9
inequality plus the number of decisions where P9 differs from P7. Needs absolute q_cap.

Shares: document 0..m-1 are the whales (`whale_share: w` = one whale, or
`whales: [{share, prefix_len}]`), they count in num_docs, and the remaining num_docs − m
documents share 1 − Σ whale shares by Zipf(s) over ranks 1..num_docs − m. Document d has prefix
length prefix_len[d mod len(prefix_len)] unless a whale sets its own. This is computed here
independently and MUST match load_gen.popularity / load_gen.resolve (tests cross-check).

Exit codes: 0 all checked configs pass; 1 at least one fails (or warns with --strict);
2 usage / config error (for example q_cap needed but missing). Replay mode is cut (PLAN §5a).
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import math
import os
import sys

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from policies import replication_core as rc  # noqa: E402

REPLICATION_POLICIES = {"cacheroute", "cacheroute_affinity", "ours_replicate"}
DEFAULT_MIN_NUM_REQ = 1000      # load_gen.DEFAULT_MIN_NUM_REQ
TOP_N = 5


class ConfigError(ValueError):
    pass


# --------------------------------------------------------------------------- YAML

def _resolve_path(p: str, base_file: str | None) -> str:
    if os.path.isabs(p):
        return p
    cands = [os.path.abspath(p), os.path.join(REPO_ROOT, p)]
    if base_file:
        cands.append(os.path.join(os.path.dirname(os.path.abspath(base_file)), p))
    for c in cands:
        if os.path.exists(c):
            return c
    return cands[1]


def _read_yaml(path: str) -> dict:
    try:
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError) as e:
        raise ConfigError(f"cannot read {path}: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: top level must be a mapping")
    return raw


def load_calibration(raw: dict, path: str, depth: int = 0) -> dict:
    """`calibration:` inline, or `calibration_from: configs/E0.yaml` (PLAN §6 item 6)."""
    cal = raw.get("calibration")
    if cal is None and raw.get("calibration_from"):
        if depth > 3:
            raise ConfigError("calibration_from chain too deep")
        ref = _resolve_path(str(raw["calibration_from"]), path)
        if not os.path.exists(ref):
            raise ConfigError(f"{path}: calibration_from {raw['calibration_from']!r} not found")
        return load_calibration(_read_yaml(ref), ref, depth + 1)
    cal = dict(cal or {})
    q = {int(k): (None if v is None else float(v)) for k, v in (cal.get("q_cap") or {}).items()}
    kv = cal.get("kv_capacity_tokens")
    return {"q_cap": q, "kv_capacity_tokens": None if kv is None else float(kv)}


def load_experiment(path: str) -> dict:
    raw = _read_yaml(path)
    configs = raw.get("configs")
    if not isinstance(configs, list) or not configs:
        raise ConfigError(f"{path}: 'configs' must be a non-empty list")
    return {
        "path": path, "raw": raw,
        "experiment": str(raw.get("experiment", os.path.basename(path))),
        "n_workers": int(raw.get("n_workers", 3)),
        "warmup_frac": float(raw.get("warmup_frac", 0.10)),
        "q_len": int(raw.get("q_len", 256)),
        "control_period_s": float(raw.get("control_period_s", 30)),
        "cost_model": raw.get("cost_model"),
        "policies": list(raw.get("policies") or []),
        "min_num_req": int(raw.get("min_num_req", DEFAULT_MIN_NUM_REQ)),
        "configs": configs,
        "calibration": load_calibration(raw, path),
    }


# --------------------------------------------------------------------------- shares

def doc_shares(num_docs: int, zipf_s: float, whale_shares: list[float]) -> list[float]:
    """Whales are docs 0..m-1; the rest share 1 − Σw by Zipf(s) over ranks 1..num_docs−m."""
    m = len(whale_shares)
    rest = num_docs - m
    out = [float(w) for w in whale_shares]
    if rest > 0:
        z = [j ** (-float(zipf_s)) for j in range(1, rest + 1)]
        tot = sum(z)
        left = 1.0 - sum(out)
        out += [left * x / tot for x in z]
    return out


def parse_whales(c: dict) -> list[dict]:
    ws, wl = c.get("whale_share"), c.get("whales")
    if ws and wl:
        raise ConfigError(f"{c['name']}: give either whale_share or whales, not both")
    out = []
    if wl:
        for w in wl:
            if not isinstance(w, dict) or "share" not in w:
                raise ConfigError(f"{c['name']}: each whale needs a 'share'")
            pl = w.get("prefix_len")
            out.append({"share": float(w["share"]), "prefix_len": None if pl is None else int(pl)})
    elif ws:
        out.append({"share": float(ws), "prefix_len": None})
    for w in out:
        if not 0.0 < w["share"] < 1.0:
            raise ConfigError(f"{c['name']}: whale share must be in (0, 1)")
    return out


def _ceil50(x: float) -> int:
    return int(50 * math.ceil(x / 50.0 - 1e-9))


def parse_q_cap_override(s):
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).strip()
    if s.startswith("{"):
        return {int(k): float(v) for k, v in json.loads(s).items()}
    return float(s)


def resolve(exp: dict, c: dict, q_override=None) -> dict:
    name = c.get("name")
    D = int(c.get("num_docs") or 0)
    if D < 1:
        raise ConfigError(f"{name}: num_docs must be >= 1")
    pl = c.get("prefix_len")
    if pl is None:
        raise ConfigError(f"{name}: prefix_len missing")
    lens = [int(x) for x in (pl if isinstance(pl, list) else [pl])]
    whales = parse_whales(c)
    if whales and D <= len(whales):
        raise ConfigError(f"{name}: num_docs must exceed the number of whales")
    if sum(w["share"] for w in whales) >= 1.0:
        raise ConfigError(f"{name}: whale shares sum to >= 1")
    probs = doc_shares(D, float(c.get("zipf_s", 0.0)), [w["share"] for w in whales])
    doc_len = [lens[d % len(lens)] for d in range(D)]
    for i, w in enumerate(whales):
        if w["prefix_len"] is not None:
            doc_len[i] = w["prefix_len"]
    all_lens = sorted(set(doc_len))
    len_share = {L: 0.0 for L in all_lens}
    for d in range(D):
        len_share[doc_len[d]] += probs[d]

    q = dict(exp["calibration"]["q_cap"])
    if isinstance(q_override, dict):
        q.update(q_override)
    elif q_override is not None:
        q = {L: float(q_override) for L in set(q) | set(all_lens)}
    q_by_len = {L: q.get(L) for L in all_lens}
    have_q = all(q_by_len[L] for L in all_lens if len_share[L] > 0)
    q_eff = (1.0 / sum(len_share[L] / q_by_len[L] for L in all_lens if len_share[L] > 0)
             if have_q else None)

    R = int(exp["n_workers"])
    rate = float(c.get("rate", 0))
    unit = str(c.get("rate_unit", "rps"))
    if unit not in ("rps", "x_total_qcap"):
        raise ConfigError(f"{name}: unknown rate_unit {unit!r}")
    rate_rps = None
    if unit == "rps":
        rate_rps = rate
    elif q_eff is not None:
        rate_rps = rate * R * q_eff
    if rate <= 0:
        raise ConfigError(f"{name}: rate must be > 0")

    relative = rate_rps is None or not have_q
    if relative and not (unit == "x_total_qcap" and len(all_lens) == 1):
        raise ConfigError(
            f"{name}: calibration.q_cap missing for prefix length(s) "
            f"{[L for L in all_lens if not q_by_len[L]]}; mixed lengths or rate_unit rps need "
            f"absolute q_cap (E0 back-fill, or --q-cap for a trial run)")

    if relative:
        u = [p * rate * R for p in probs]
        lam = None
    else:
        lam = [p * rate_rps for p in probs]
        u = [lam[d] / q_by_len[doc_len[d]] for d in range(D)]

    num_req = None
    if rate_rps is not None:
        if c.get("num_req") is not None:
            num_req = int(c["num_req"])
        elif c.get("duration_s") is not None:
            min_req = int(c.get("min_num_req", exp["min_num_req"]))
            num_req = _ceil50(max(min_req, rate_rps * float(c["duration_s"])))
    pols = list(c.get("policies") or exp["policies"])
    return {"name": name, "R": R, "D": D, "lens": lens, "doc_len": doc_len, "probs": probs,
            "whales": whales, "rate": rate, "rate_unit": unit, "q_by_len": q_by_len,
            "q_eff": q_eff, "rate_rps": rate_rps, "relative": relative, "lam": lam, "u": u,
            "num_req": num_req, "policies": pols,
            "expect_replication": c.get("expect_replication"),
            "drift": float(c.get("drift_period_s") or 0.0)}


# --------------------------------------------------------------------------- analysis

def poisson_sf(k: int, mu: float) -> float:
    """P(X > k) for X ~ Poisson(mu)."""
    try:
        from scipy.stats import poisson
        return float(poisson.sf(k, mu))
    except ImportError:          # pragma: no cover
        term = math.exp(-mu)
        cdf = term
        for i in range(1, k + 1):
            term *= mu / i
            cdf += term
        return max(0.0, 1.0 - cdf)


def suggest_share(res: dict, hot: int, margin: float) -> tuple[float, float]:
    """(w_min with margin, w at exactly u = 1) for the hottest key's length."""
    R, rate = res["R"], res["rate"]
    if res["relative"]:
        base = 1.0 / (rate * R)
    else:
        base = res["q_by_len"][res["doc_len"][hot]] / res["rate_rps"]
    return (1.0 + margin) * base, base


def analyze(exp: dict, res: dict, args) -> dict:
    R, T = res["R"], exp["control_period_s"]
    kcfg = rc.PlannerConfig(n_workers=R, period_s=T, q_cap=1.0)
    k = [rc.k_target_u(u, kcfg) for u in res["u"]]
    order = sorted(range(res["D"]), key=lambda d: (-res["u"][d], d))
    hot = order[0]
    rows = []
    for d in order[:TOP_N]:
        row = {"doc": d, "n_prefix": res["doc_len"][d], "share": res["probs"][d],
               "u": res["u"][d], "k": k[d], "lam": None, "p_trigger": None}
        if res["lam"] is not None:
            lam = res["lam"][d]
            q = res["q_by_len"][res["doc_len"][d]]
            row["lam"] = lam
            row["p_trigger"] = poisson_sf(int(math.floor(q * T + 1e-9)), lam * T)
        rows.append(row)
    has_k2 = any(x >= 2 for x in k)
    expect = res["expect_replication"]
    allowed = (expect is False) or any(fnmatch.fnmatch(res["name"], g) for g in (args.allow or []))
    fails, warns, notes = [], [], []
    tag = f"{exp['experiment']}/{res['name']}"
    hu = res["u"][hot]
    w_min, w_lo = suggest_share(res, hot, args.margin)
    if not has_k2:
        msg = (f"{tag}: no key reaches k_b >= 2 (hottest key doc {hot} share "
               f"{res['probs'][hot]:.3f}, u = {hu:.3f}, k = {k[hot]}).")
        if w_min >= 1.0:
            msg += (f" No whale_share can trigger replication at this load: need "
                    f"rate x n_workers > 1 + margin = {1 + args.margin:.2f} "
                    f"(now {res['rate'] * R:.2f}); lower bound for k_b >= 2 is share "
                    f"{w_lo:.3f}.")
        else:
            msg += (f" Raise whale_share to >= {w_min:.3f} (u >= {1 + args.margin:.2f}; the "
                    f"lower bound for k_b >= 2 is {w_lo:.3f}).")
        if allowed:
            notes.append(msg + " [allowed: expect_replication false / --allow]")
        else:
            fails.append(msg)
    else:
        if expect is False:
            warns.append(f"{tag}: k_b >= 2 is reached (hottest u = {hu:.3f}) although "
                         f"expect_replication is false")
        if 1.0 < hu < 1.0 + args.margin:
            warns.append(f"{tag}: hottest key u = {hu:.4f} is within the margin (1, "
                         f"{1 + args.margin:.2f}); k_b will flip between 1 and 2. whale_share "
                         f">= {w_min:.3f} gives u >= {1 + args.margin:.2f}")
        for r in rows:
            if r["k"] >= 2 and r["p_trigger"] is not None and r["p_trigger"] < 0.95:
                warns.append(f"{tag}: doc {r['doc']} triggers k_b >= 2 in only "
                             f"{r['p_trigger']:.2f} of periods (Poisson noise)")
    periods = None
    duration = None
    if res["rate_rps"] and res["num_req"]:
        duration = res["num_req"] / res["rate_rps"]
        periods = duration / T
        if periods < args.min_periods:
            warns.append(f"{tag}: run covers only {periods:.1f} control periods "
                         f"(< --min-periods {args.min_periods})")
        if exp["warmup_frac"] * duration < T:
            warns.append(f"{tag}: warm-up ({exp['warmup_frac']:.0%} = "
                         f"{exp['warmup_frac'] * duration:.0f} s) is shorter than one control "
                         f"period ({T:.0f} s); bootstrap requests enter the metrics unless the "
                         f"analysis uses max(10%, first period)")
    if res["drift"] > 0:
        notes.append(f"{tag}: hot-spot drift is on (period {res['drift']:.0f} s); shares are "
                     f"per popularity rank")
    status = "fail" if fails else ("warn" if warns else ("allowed" if notes and not has_k2
                                                         else "pass"))
    return {"config": res["name"], "status": status, "relative": res["relative"],
            "rate_rps": res["rate_rps"], "q_eff": res["q_eff"], "num_req": res["num_req"],
            "duration_s": duration, "periods": periods, "top": rows,
            "hottest_u": hu, "hottest_k": k[hot], "suggest_whale_share": w_min,
            "lower_bound_whale_share": w_lo, "fails": fails, "warnings": warns, "notes": notes}


def load_prefill(exp: dict):
    path = exp.get("cost_model")
    try:
        from cost_model import load_cost_model
        cm = load_cost_model(_resolve_path(path, exp["path"]) if path else None)
        return (lambda n, c: cm.prefill_ms(n, c)), getattr(cm, "name", str(path))
    except Exception as e:  # noqa: BLE001
        print(f"[check_kb] note: cost model not loaded ({e}); using the v0 formula",
              file=sys.stderr)
        return rc.v0_prefill_ms, "v0 (built-in)"


def compare_p9(exp: dict, res: dict, params: dict, prefill) -> dict:
    """One planning period of P7 vs P9 on the expected rates (home empty = first plan)."""
    T = exp["control_period_s"]
    q_by_len = {L: v for L, v in res["q_by_len"].items() if v}
    cfg = rc.PlannerConfig.from_params(
        n_workers=res["R"], period_s=T, q_cap=res["q_eff"], prefill_ms=prefill,
        params={"q_cap_by_len": q_by_len, **params},
        kv_capacity_tokens=exp["calibration"]["kv_capacity_tokens"], q_len=exp["q_len"])
    stats = []
    for d in range(res["D"]):
        lam = res["lam"][d]
        n = res["doc_len"][d]
        stats.append(rc.make_stat(f"doc{d}", lam, n, n + exp["q_len"], cfg,
                                  count=max(1, int(round(lam * T)))))
    p7 = rc.plan_period(stats, {}, {}, cfg, rc.decide_k_p7)
    p9 = rc.plan_period(stats, {}, {}, cfg, rc.decide_k_ours)
    n_diff = sum(1 for d in p9.decisions if not d["accept"])
    return {"theta": cfg.theta, "cost_term": cfg.cost_term,
            "n_decisions": len(p9.decisions), "n_differ": n_diff,
            "tables_equal": p7.table == p9.table,
            "p7_k": {b: v for b, v in p7.k.items() if v > 1},
            "p9_k": {b: v for b, v in p9.k.items() if v > 1},
            "decisions": p9.decisions}


# --------------------------------------------------------------------------- CLI

def _fmt(x, nd=3):
    return "-" if x is None else f"{x:.{nd}f}"


def print_result(exp, r, out=sys.stdout):
    mode = "relative (u independent of q_cap)" if r["relative"] else (
        f"absolute: rate {r['rate_rps']:.3f} req/s, q_cap_eff {_fmt(r['q_eff'])}")
    print(f"== {exp['experiment']}/{r['config']}  [{mode}]", file=out)
    print(f"   {'doc':>4} {'n_b':>6} {'share':>7} {'lam':>8} {'u':>7} {'k':>2} {'P(k>=2)':>8}",
          file=out)
    for t in r["top"]:
        print(f"   {t['doc']:>4} {t['n_prefix']:>6} {t['share']:>7.4f} {_fmt(t['lam']):>8} "
              f"{t['u']:>7.4f} {t['k']:>2} {_fmt(t['p_trigger'], 2):>8}", file=out)
    if r["periods"] is not None:
        print(f"   num_req {r['num_req']}, ~{r['duration_s']:.0f} s = {r['periods']:.1f} periods",
              file=out)
    cmp_ = r.get("compare_p9")
    if cmp_:
        print(f"   compare-p9 (theta {cmp_['theta']}, cost {cmp_['cost_term']}): "
              f"P7 k>1 {cmp_['p7_k']}  P9 k>1 {cmp_['p9_k']}", file=out)
        for d in cmp_["decisions"]:
            print(f"     {d['key']} k {d['k_from']}->{d['k_to']}: lam {d['lam']:.3f} "
                  f"W {d['W_before_ms']:.2f}->{d['W_after_ms']:.2f} ms  lhs {d['lhs_ms']:.1f} "
                  f"vs rhs {d['rhs_ms']:.1f}  -> {'accept' if d['accept'] else 'REJECT'} "
                  f"({d['reason']})", file=out)
        if cmp_["n_differ"] == 0:
            print("   P9 == P7: identical tables for this config", file=out)
        else:
            print(f"   P9 differs from P7 on {cmp_['n_differ']} of {cmp_['n_decisions']} "
                  f"decisions", file=out)
    print(f"   status: {r['status'].upper()}", file=out)
    for m in r["fails"]:
        print(f"[FAIL] {m}", file=sys.stderr)
    for m in r["warnings"]:
        print(f"[WARN] {m}", file=sys.stderr)
    for m in r["notes"]:
        print(f"[note] {m}", file=out)


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("yaml")
    ap.add_argument("--config")
    ap.add_argument("--q-cap", dest="q_cap")
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--min-periods", type=float, default=4)
    ap.add_argument("--compare-p9", action="store_true")
    ap.add_argument("--params", default="{}",
                    help="P9 POLICY_PARAMS JSON for --compare-p9; merged over the ours_replicate "
                         "entry of --policy-params (CLI wins)")
    ap.add_argument("--policy-params", default="configs/policy_params.yaml",
                    help="file whose ours_replicate entry gives the default P9 params ('' = none)")
    ap.add_argument("--allow", nargs="*", default=[])
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--replay", action="store_true", help="not implemented (cut, PLAN §5a)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.replay:
        print("check_kb: --replay is not implemented (cut in PLAN §5a)", file=sys.stderr)
        return 2
    try:
        exp = load_experiment(args.yaml)
        q_ov = parse_q_cap_override(args.q_cap)
        params = json.loads(args.params)
        if not isinstance(params, dict):
            raise ConfigError("--params must be a JSON object")
        if args.policy_params:
            with open(args.policy_params) as f:
                base = (yaml.safe_load(f) or {}).get("ours_replicate") or {}
            params = {**base, **params}
        cfgs = exp["configs"]
        if args.config:
            cfgs = [c for c in cfgs if c.get("name") == args.config]
            if not cfgs:
                raise ConfigError(f"config {args.config!r} not found")
        todo = [c for c in cfgs
                if REPLICATION_POLICIES & set(c.get("policies") or exp["policies"])]
        if not todo:
            print(f"{exp['experiment']}: no replication policy (P7/P8/P9) in this experiment; "
                  f"skipped")
            return 0
        prefill = None
        results = []
        for c in todo:
            res = resolve(exp, c, q_ov)
            r = analyze(exp, res, args)
            if args.compare_p9:
                if res["relative"]:
                    raise ConfigError(f"{c['name']}: --compare-p9 needs absolute q_cap "
                                      f"(calibration.q_cap or --q-cap)")
                if prefill is None:
                    prefill, _ = load_prefill(exp)
                r["compare_p9"] = compare_p9(exp, res, params, prefill)
            print_result(exp, r)
            results.append(r)
    except (ConfigError, ValueError, KeyError, TypeError) as e:
        print(f"check_kb: error: {e}", file=sys.stderr)
        return 2
    n_fail = sum(1 for r in results if r["status"] == "fail")
    n_warn = sum(1 for r in results if r["status"] == "warn")
    if args.compare_p9:
        diff = sum(r["compare_p9"]["n_differ"] for r in results)
        print(f"compare-p9 total: P9 differs from P7 on {diff} decision(s) across "
              f"{len(results)} config(s)")
    print(f"summary: {len(results)} checked, {n_fail} fail, {n_warn} warn")
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"experiment": exp["experiment"], "results": results}, f, indent=1,
                      default=str)
    if n_fail or (args.strict and n_warn):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
