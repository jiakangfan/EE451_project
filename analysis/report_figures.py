#!/usr/bin/env python3
"""Figures for docs/REPORT.md (2026-11-20).  Real vLLM runs only (results/).

  python analysis/report_figures.py h1      -> results/figures/report_h1_replication_vs_prefix.png
  python analysis/report_figures.py compare -> results/figures/report_ours_vs_baselines.png
"""
from __future__ import annotations

import glob, json, os, re, sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, GRID = "#1f1f1e", "#5f5e58", "#e6e5e0"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False})
LENS = ["512", "2k", "8k"]
LEN_LABEL = {"512": "512", "2k": "2K", "8k": "8K"}


def run_metrics(exp: str) -> pd.DataFrame:
    """Per run: P99 / mean client TTFT (post warm-up, failures = inf), total TTFT per 30 s, cold starts."""
    rows = []
    for meta in sorted(glob.glob(f"results/{exp}/*/*.meta.json")):
        m = json.load(open(meta))
        if not m.get("valid", True):
            continue
        base = meta[:-len(".meta.json")]
        cfg, name = base.split("/")[-2], os.path.basename(base)
        pol, seed = name.rsplit("_seed", 1)
        d = pd.read_csv(base + ".csv")
        n = len(d)
        d = d.iloc[int(0.1 * n):]
        ok = (d.failed == 0) & d.ttft_ms.notna()
        t = np.where(ok, d.ttft_ms, np.inf)
        dur = d.t.max() - d.t.min()
        cold = (d.cached_tokens < 0.5 * d.prefix_len) & ok
        rows.append({"cfg": cfg, "pol": pol, "seed": int(seed), "p99": float(np.percentile(t, 99)),
                     "p50": float(np.percentile(t, 50)),
                     "sum_per_period_s": float(d.ttft_ms[ok].sum() / (dur / 30) / 1000),
                     "cold": int(cold.sum())})
    return pd.DataFrame(rows)


def load_info(exp: str) -> dict:
    """Per config: load level (x total q_cap), absolute total rate (req/s over the 3 GPUs) and the hot docs
    [(prefix_len, rate req/s, u = hot rate / single-card q_cap at its length)], read from the run meta.json."""
    out = {}
    for meta in sorted(glob.glob(f"results/{exp}/*/*.meta.json")):
        cfg = meta.split("/")[-2]
        if cfg in out:
            continue
        m = json.load(open(meta))
        c = m["config_copy"]["config"]
        q = {int(k): v for k, v in m["config_copy"]["calibration_resolved"]["q_cap"].items()}
        rate = float(m["rate_rps"])
        L0 = c["prefix_len"][0] if isinstance(c["prefix_len"], list) else c["prefix_len"]
        whales = c.get("whales") or ([{"share": c["whale_share"], "prefix_len": L0}] if c.get("whale_share") else [])
        hots = [(w["prefix_len"], w["share"] * rate, w["share"] * rate / q[w["prefix_len"]]) for w in whales]
        out[cfg] = {"level": c["rate"], "rate": rate, "hots": hots}
    return out


def _klabel(L: int) -> str:
    return f"{L // 1024}K" if L >= 1024 else str(L)


def h1_pairs(exp: str = "E2") -> pd.DataFrame:
    """Per (prefix, Zipf s, seed): P7 vs P8 total waiting per 30 s, P99, cold starts (paired by seed).
    exp = E2 (load 0.75) or E2L (long prefixes, load 0.6)."""
    r = run_metrics(exp)
    if r.empty:
        return pd.DataFrame(columns=["L", "s", "seed", "extra_wait_pct"])
    r = r[r.pol.isin(["cacheroute", "cacheroute_affinity"])].copy()      # the B3 pilot P9 run is not part of E2
    r["L"] = r.cfg.str.extract(r"len(\w+?)_")[0]
    r["s"] = r.cfg.str.extract(r"_s([0-9.]+)_")[0]
    p = r.pivot_table(index=["L", "s", "seed"], columns="pol", values=["sum_per_period_s", "p99", "cold"])
    p.columns = [f"{v}_{'p7' if pol == 'cacheroute' else 'p8'}" for v, pol in p.columns]
    p = p.reset_index()
    p["extra_wait_pct"] = 100 * (p.sum_per_period_s_p7 / p.sum_per_period_s_p8 - 1)   # >0: replication hurts
    p["saving"] = p.sum_per_period_s_p8 - p.sum_per_period_s_p7
    p["extra_cold"] = p.cold_p7 - p.cold_p8
    return p


def _len_tokens(L: str) -> int:
    return int(L[:-1]) * 1024 if L.endswith("k") else int(L)


def _h1_bars(a, p, zipfs, rates=None, overloaded=()):
    """Bars of P7's extra total waiting vs P8 (%) per prefix length, one bar per Zipf s; value on each bar.
    `overloaded`: prefix lengths where both P7 and P8 runs were invalid (shown as a labelled empty slot)."""
    lens = sorted(set(p.L.unique()) | set(overloaded), key=_len_tokens)
    x = np.arange(len(lens))
    w, gap = (0.34, 0.37) if len(zipfs) > 1 else (0.5, 0.0)
    for k, (s, color) in enumerate(zipfs):
        q = p[p.s == s]
        if q.empty:
            continue
        mu = q.groupby("L").extra_wait_pct.mean().reindex(lens)
        xs = x + (k - (len(zipfs) - 1) / 2) * gap
        a.bar(xs, mu, w, color=color, label=f"Zipf s = {s}", zorder=2)
        for xi, m_ in zip(xs, mu):
            if not np.isnan(m_):
                a.annotate(f"{m_:+.0f}%", (xi, m_), textcoords="offset points", xytext=(0, 4 if m_ > 0 else -4),
                           va="bottom" if m_ > 0 else "top", ha="center", fontsize=9, color=INK)
    for xi, L in zip(x, lens):
        if L in overloaded and L not in set(p.L):
            a.text(xi, 0, "P7 and P8\nboth overloaded", ha="center", va="bottom", fontsize=9, color=INK2)
    a.axhline(0, color=INK, lw=1)
    names = [L.upper() if L.endswith("k") else L for L in lens]
    if rates:
        names = [f"{n}\n{rates[L]:.1f} req/s" if L in rates else n for n, L in zip(names, lens)]
    a.set_xticks(x, names)
    a.set_xlim(-0.6, len(lens) - 0.4)
    a.set_xlabel("prefix length (tokens); total request rate over 3 GPUs")


def fig_h1(out="results/figures/report_h1_replication_vs_prefix.png"):
    """Bars: total waiting of P7 (replicates) relative to P8 (no replication), per prefix length.
    Panel (a) = E2 (load 0.75).  If results/E2L/ (long prefixes, load 0.6) has paired runs, it is drawn as a
    separate panel (b): different load level, so it is not appended to the E2 bars."""
    p = h1_pairs("E2")
    q = h1_pairs("E2L")
    two = len(q) > 0

    def sub(exp, d):
        info = load_info(exp)
        rates = {re.match(r"len(\w+?)_", c).group(1): v["rate"] for c, v in info.items()}
        lv = sorted({v["level"] for v in info.values()})
        us = sorted({round(v["hots"][0][2], 2) for v in info.values() if v["hots"]})
        seeds = int(d.groupby(["L", "s"]).seed.nunique().min()) if len(d) else 0
        txt = (f"load {'/'.join(f'{x:g}' for x in lv)} x capacity, hot doc (60% of requests) = "
               f"{'/'.join(f'{u:g}' for u in us)} cards, {seeds} seeds")
        return rates, txt

    ylab = "extra total waiting caused by replication (%)\nCacheRoute (P7) vs no replication (P8)"
    rp, tp = sub("E2", p)
    if not two:
        fig, a = plt.subplots(figsize=(7.6, 4.6))
        _h1_bars(a, p, [("0.8", VIOLET), ("1.2", AQUA)], rp)
        a.set_ylim(-115, 50)
        a.set_ylabel(ylab)
        a.set_title("Replication helps short prefixes, hurts long ones", loc="left", fontsize=12, color=INK, pad=20)
        a.text(0, 1.015, f"E2: {tp}", transform=a.transAxes, fontsize=9.5, color=INK2, va="bottom")
        a.legend(fontsize=9, loc="upper left")
    else:
        rq, tq = sub("E2L", q)
        fig, (a, b) = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw={"width_ratios": [1.3, 1]})
        _h1_bars(a, p, [("0.8", VIOLET), ("1.2", AQUA)], rp)
        a.set_ylim(-115, 50)
        a.set_ylabel(ylab)
        a.set_title(f"(a) E2: {tp}", loc="left", fontsize=10, color=INK)
        a.legend(fontsize=9, loc="upper left")
        v = run_validity("E2L")
        v["L"] = v.cfg.str.extract(r"len(\w+?)_")[0]
        g = v[v.pol.isin(["cacheroute", "cacheroute_affinity"])].groupby("L")
        both_bad = [L for L, d in g if (d.n_valid == 0).all() and (d.n_invalid > 0).all() and len(d) == 2]
        _h1_bars(b, q, [("1.2", AQUA)], rq, overloaded=both_bad)
        lo, hi = q.groupby("L").extra_wait_pct.mean().agg(["min", "max"])
        b.set_ylim(min(-10, lo * 1.3), max(10, hi * 1.3))
        b.set_title(f"(b) E2L (long prefixes), Zipf s = 1.2:\n{tq}", loc="left", fontsize=10, color=INK)
        fig.suptitle("Replication helps short prefixes, hurts long ones", x=0.01, ha="left", fontsize=13,
                     color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(out, "(E2L panel)" if two else "(E2 only; no E2L data yet)")
    return p


# ---------------------------------------------------------------------------------------------------------
# Figure 2: policy comparison on hot-prefix workloads only (E3).  Owner decision 2026-11-20: E1 (no hot doc)
# is not plotted.  "Ours" = P6 (cost-model routing, q1 queue term); Ours-full (P6 + P9's 30 s replica plan)
# is shown as a variant.  Highlight = colour and order only; values are exactly as measured.
OURS_LIGHT, BASE = "#f6b89c", "#a9a8a1"     # Ours-full: light step of the ours hue (also hatched); baselines: gray
E3_POLS = [  # key, bar label, face colour, hatch
    ("ours", "P6 ours", ORANGE, None),
    ("cache", "P3 cache", BASE, None),
    ("sglang", "P4 SGLang", BASE, None),
    ("dynamo", "P5 Dynamo", BASE, None),
    ("cacheroute", "P7 CacheRoute", BASE, None),
    ("cacheroute_affinity", "P8 no repl.", BASE, None),
]   # Ours-full / P9 dropped from the figure (owner decision 2026-11-20); mentioned in the report text only
E3_MAIN = ["tw512x16k_drift90_r0.75", "tw512x16k_drift90_r1.0"]
E3_CFG_LABEL = {"tw512x16k_drift90_r0.75": "two hot docs (512 + 16K), rotating every 90 s",
                "tw512x16k_drift90_r1.0": "two hot docs (512 + 16K), rotating every 90 s",
                "lenmix_s1.2_w0.6_r0.5": "one hot 16K doc (60%), mixed lengths",
                "lenmix_s1.2_w0.6_r1.0": "one hot 16K doc (60%), mixed lengths"}
# Design load until the E3 meta.json files are on the laptop (then load_info("E3") is used instead).
# Source: results/E3_design/scan_two_whales__theta100.txt (tw_0.4_0.35_r0.75; r1.0 = r0.75 x 4/3) and
# results/E3_design/check_kb_E3_theta100.txt (lenmix); single-card q_cap from configs/E0.yaml.
E3_DESIGN_LOAD = {
    "tw512x16k_drift90_r0.75": {"level": 0.75, "rate": 25.563, "hots": [(16384, 8.947, 1.2256), (512, 10.225, 0.4964)]},
    "tw512x16k_drift90_r1.0": {"level": 1.0, "rate": 34.084, "hots": [(16384, 11.929, 1.6342), (512, 13.633, 0.6618)]},
    "lenmix_s1.2_w0.6_r0.5": {"level": 0.5, "rate": 13.427, "hots": [(16384, 8.056, 1.1036)]},
    "lenmix_s1.2_w0.6_r1.0": {"level": 1.0, "rate": 26.855, "hots": [(16384, 16.113, 2.2072)]},
}


def _load_text(v: dict) -> str:
    hots = sorted(v["hots"], key=lambda h: -h[2])
    h = ", ".join(f"{_klabel(L)} hot doc = {u:.2f} cards" for L, _, u in hots)
    lv = f"{v['level']:g}" + ("" if "." in f"{v['level']:g}" else ".0")
    return f"load {lv} x capacity = {v['rate']:.1f} req/s total (3 GPUs)\n{h}"


def e3_p99() -> pd.DataFrame:
    """E3 P99 per (config, policy): mean/std over valid seeds.  Prefers the official analysis output
    (results/analysis/E3/summary.csv: warm-up = max(10%, first control period)); falls back to the raw runs."""
    f = "results/analysis/E3/summary.csv"
    if os.path.exists(f):
        d = pd.read_csv(f)
        d = d[d.n_seeds_valid > 0]
        return pd.DataFrame({"cfg": d.config, "pol": d.policy, "p99": d.p99_ttft_ms_mean,
                             "sd": d.p99_ttft_ms_std, "n": d.n_seeds_valid, "src": f})
    r = run_metrics("E3")
    if r.empty:
        return pd.DataFrame(columns=["cfg", "pol", "p99", "sd", "n", "src"])
    g = r.groupby(["cfg", "pol"]).p99
    out = pd.DataFrame({"p99": g.mean(), "sd": g.std(), "n": g.size()}).reset_index()
    out["src"] = "results/E3/ (raw, warm-up 10%)"
    return out


def run_validity(exp: str) -> pd.DataFrame:
    """Per (cfg, pol): number of valid and invalid (e.g. aborted for overload) runs.
    Prefers results/analysis/<exp>/summary.csv, else reads the raw meta.json files."""
    f = f"results/analysis/{exp}/summary.csv"
    if os.path.exists(f):
        d = pd.read_csv(f)
        return pd.DataFrame({"cfg": d.config, "pol": d.policy, "n_valid": d.n_seeds_valid,
                             "n_invalid": d.n_seeds - d.n_seeds_valid - d.n_missing})
    rows = []
    for meta in glob.glob(f"results/{exp}/*/*.meta.json"):
        cfg = meta.split("/")[-2]
        pol = os.path.basename(meta)[:-len(".meta.json")].rsplit("_seed", 1)[0]
        ok = bool(json.load(open(meta)).get("valid", True))
        rows.append({"cfg": cfg, "pol": pol, "n_valid": int(ok), "n_invalid": int(not ok)})
    if not rows:
        return pd.DataFrame(columns=["cfg", "pol", "n_valid", "n_invalid"])
    return pd.DataFrame(rows).groupby(["cfg", "pol"], as_index=False).sum()


def e3_seed0() -> dict:
    """{(cfg, pol): p99_ms | "overloaded"} for seed 0 only (same seed for every policy = fair comparison).
    Prefers results/analysis/E3/runs.csv; falls back to the raw runs.  Missing keys = not run / not pulled."""
    f = "results/analysis/E3/runs.csv"
    out = {}
    if os.path.exists(f):
        d = pd.read_csv(f)
        d = d[d.seed == 0]
        for _, r in d.iterrows():
            if str(r.valid) == "True":
                out[(r.config, r.policy)] = float(r.p99_ttft_ms)
            elif isinstance(r.invalid_reasons, str) and r.invalid_reasons:
                out[(r.config, r.policy)] = "overloaded"
        return out
    for _, r in run_metrics("E3").query("seed == 0").iterrows():
        out[(r.cfg, r.pol)] = r.p99
    for meta in glob.glob("results/E3/*/*_seed0.meta.json"):
        key = (meta.split("/")[-2], os.path.basename(meta)[:-len("_seed0.meta.json")])
        if not json.load(open(meta)).get("valid", True):
            out[key] = "overloaded"
    return out


def fig_compare(out="results/figures/report_ours_vs_baselines.png"):
    """Seed 0 for every policy (no error bars): the main comparison uses the same seed for all policies."""
    e3 = e3_seed0()
    cfgs = E3_MAIN      # owner decision 2026-11-20: tw configs only (lenmix stopped, no P6 run there)
    load = {**E3_DESIGN_LOAD, **load_info("E3")}
    n_pol = len(E3_POLS)
    fig, axes = plt.subplots(1, len(cfgs), figsize=(5.6 * len(cfgs), 4.8), sharey=True, squeeze=False)
    have = 0
    for ax, cfg in zip(axes[0], cfgs):
        x = np.arange(n_pol)
        for i, (pol, lab, color, hatch) in enumerate(E3_POLS):
            v = e3.get((cfg, pol))
            if isinstance(v, float):
                mu = v / 1000
                ax.bar(i, mu, 0.72, color=color, linewidth=0, zorder=2)
                ax.annotate(f"{mu:.2f}" if mu < 10 else f"{mu:.1f}", (i, mu), textcoords="offset points",
                            xytext=(0, 3), ha="center", va="bottom", fontsize=9, color=INK,
                            fontweight="bold" if pol == "ours" else "normal",
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6}, zorder=4)
                have += 1
            else:
                bad = v == "overloaded"
                ax.text(i, 0.13, "overloaded" if bad else "pending", rotation=90, ha="center", va="bottom",
                        fontsize=8.5, color=INK if bad else INK2)
        ax.set_yscale("log")
        ax.set_ylim(0.1, 60)
        ax.set_xlim(-0.6, n_pol - 0.4)
        ax.axhline(2.0, color=INK2, lw=1, ls=":")
        ax.set_xticks(x, [lab for _, lab, _, _ in E3_POLS], rotation=35, ha="right")
        ax.get_xticklabels()[0].set_fontweight("bold")
        ax.grid(axis="x", visible=False)
        ax.set_title(E3_CFG_LABEL[cfg], loc="left", fontsize=11, color=INK, pad=34)
        ax.text(0, 1.015, _load_text(load[cfg]), transform=ax.transAxes, fontsize=9, color=INK2, va="bottom")
    axes[0][0].set_ylabel("P99 TTFT (s, log scale)")
    fig.suptitle("Hot-prefix workloads (E3, seed 0 for every policy): P99 time to first token, lower is better "
                 "(dotted line = SLO 2 s)", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(out, f"(bars with data: {have}/{len(cfgs) * n_pol}, seed 0)")
    return e3

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "h1"
    if what == "h1":
        p = fig_h1()
        print(p.groupby(["L", "s"])[["extra_wait_pct", "saving", "extra_cold"]].agg(["mean", "min", "max"]).round(1))
    elif what == "compare":
        e3 = fig_compare()
        for k, v in sorted(e3.items()):
            if k[0] in E3_MAIN:
                print(k, v)
    else:
        sys.exit(f"unknown mode {what!r}: use h1 or compare")
