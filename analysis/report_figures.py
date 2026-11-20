#!/usr/bin/env python3
"""Figures for docs/REPORT.md (2026-11-20).  Real vLLM runs only (results/).

  python analysis/report_figures.py h1      -> results/figures/report_h1_replication_vs_prefix.png
  python analysis/report_figures.py compare -> results/figures/report_ours_vs_baselines.png
"""
from __future__ import annotations

import glob, json, os, sys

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


def _h1_bars(a, p, zipfs):
    """Bars of P7's extra total waiting vs P8 (%) per prefix length, one bar per Zipf s; value on each bar."""
    lens = sorted(p.L.unique(), key=_len_tokens)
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
    a.axhline(0, color=INK, lw=1)
    a.set_xticks(x, [L.upper() if L.endswith("k") else L for L in lens])
    a.set_xlabel("prefix length (tokens)")


def fig_h1(out="results/figures/report_h1_replication_vs_prefix.png"):
    """Bars: total waiting of P7 (replicates) relative to P8 (no replication), per prefix length.
    Panel (a) = E2 (load 0.75).  If results/E2L/ (long prefixes, load 0.6) has paired runs, it is drawn as a
    separate panel (b): different load level, so it is not appended to the E2 bars."""
    p = h1_pairs("E2")
    q = h1_pairs("E2L")
    two = len(q) > 0
    ylab = "extra total waiting caused by replication (%)\nCacheRoute (P7) vs no replication (P8)"
    if not two:
        fig, a = plt.subplots(figsize=(7.2, 4.4))
        _h1_bars(a, p, [("0.8", VIOLET), ("1.2", AQUA)])
        a.set_ylim(-115, 50)
        a.set_ylabel(ylab)
        a.set_title("Replication helps short prefixes, hurts long ones", loc="left", fontsize=12, color=INK)
        a.legend(fontsize=9, loc="upper left")
    else:
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
        _h1_bars(a, p, [("0.8", VIOLET), ("1.2", AQUA)])
        a.set_ylim(-115, 50)
        a.set_ylabel(ylab)
        a.set_title("(a) E2: load 0.75 x capacity", loc="left", fontsize=12, color=INK)
        a.legend(fontsize=9, loc="upper left")
        _h1_bars(b, q, [("1.2", AQUA)])
        lo, hi = q.groupby("L").extra_wait_pct.mean().agg(["min", "max"])
        b.set_ylim(min(-10, lo * 1.3), max(10, hi * 1.3))
        b.set_title("(b) E2L: long prefixes, load 0.6 x capacity, Zipf s = 1.2", loc="left", fontsize=12, color=INK)
        fig.suptitle("Replication helps short prefixes, hurts long ones", x=0.01, ha="left", fontsize=13,
                     color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(out, "(E2L panel)" if two else "(E2 only; no E2L data yet)")
    return p


# ---------------------------------------------------------------------------------------------------------
# Figure 2: our policy vs baselines.  (a) E1 P1-P6 P99 vs load; (b) E3 Ours-full vs P7 / P8 / P3 per config.
YELLOW, MAGENTA, GRAY = "#eda100", "#e87ba4", "#8f8e88"
E1_LEVELS = [0.1, 0.25, 0.5, 0.75, 1.0]
E1_POLS = [  # key, label, color, linestyle, marker  (P1/P2 share a neutral gray; identity via marker + legend)
    ("rr", "P1 round robin", GRAY, "--", "o"),
    ("ll", "P2 least load", GRAY, ":", "s"),
    ("cache", "P3 cache-only", AQUA, "-", "D"),
    ("sglang", "P4 SGLang-style", YELLOW, "-", "^"),
    ("dynamo", "P5 Dynamo-style", MAGENTA, "-", "v"),
    ("ours", "P6 Ours-v0", VIOLET, "-", "o"),
]
E3_CFGS = ["tw512x16k_drift90_r0.75", "tw512x16k_drift90_r1.0", "lenmix_s1.2_w0.6_r0.5", "lenmix_s1.2_w0.6_r1.0"]
E3_CFG_LABEL = {"tw512x16k_drift90_r0.75": "two whales\n512+16K, drift\n0.75 x cap",
                "tw512x16k_drift90_r1.0": "two whales\n512+16K, drift\n1.0 x cap",
                "lenmix_s1.2_w0.6_r0.5": "one 16K whale\nmixed lengths\n0.5 x cap",
                "lenmix_s1.2_w0.6_r1.0": "one 16K whale\nmixed lengths\n1.0 x cap"}
E3_POLS = [("ours_full", "Ours-full", INK),
           ("cacheroute", "P7 CacheRoute", BLUE),
           ("cacheroute_affinity", "P8 no replication", ORANGE),
           ("cache", "P3 cache-only", AQUA)]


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


def e1_runs(exp: str) -> pd.DataFrame:
    """Valid per-run P99 for an E1-style experiment (E1, or E1F = Ours-full on the E1 request sequences)."""
    f = f"results/analysis/{exp}/runs.csv"
    if os.path.exists(f):
        d = pd.read_csv(f)
        d = d[d.valid.astype(str) == "True"].copy()
    else:
        d = run_metrics(exp).rename(columns={"cfg": "config", "pol": "policy", "p99": "p99_ttft_ms"})
        if d.empty:
            return pd.DataFrame(columns=["config", "policy", "p99_ttft_ms", "rate"])
    d["rate"] = d.config.str.extract(r"_r([0-9.]+)$")[0].astype(float)
    return d


def fig_compare(out="results/figures/report_ours_vs_baselines.png"):
    # per-run P99 from the official analysis (invalid runs, e.g. overloaded or impossible_hit, excluded)
    e1 = pd.concat([e1_runs("E1"), e1_runs("E1F")], ignore_index=True)
    has_e1f = bool((e1.policy == "ours_full").any())
    fig, (a, b) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1, 1.15]})
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.30, top=0.92, wspace=0.16)
    # (a) E1: line = mean over valid seeds, whisker = min..max over seeds (log axis, so no +-std)
    x = np.arange(len(E1_LEVELS))
    pols = E1_POLS + [("ours_full", "Ours-full" if has_e1f else "Ours-full (pending)", INK, "-", "*")]
    for i, (pol, lab, color, ls, mk) in enumerate(pols):
        g = e1[e1.policy == pol].groupby("rate").p99_ttft_ms
        mu, lo, hi = (g.agg(f).reindex(E1_LEVELS).to_numpy() / 1000 for f in ("mean", "min", "max"))
        dodge = (i - 3) * 0.045
        a.errorbar(x + dodge, mu, yerr=[mu - lo, hi - mu], color=color, ls=ls, marker=mk,
                   ms=11 if mk == "*" else 7, lw=2,
                   capsize=2.5, label=lab, markeredgecolor="white", markeredgewidth=0.8)
    a.set_yscale("log")
    a.axhline(2.0, color=INK2, lw=1, ls=":")
    a.text(len(E1_LEVELS) - 0.62, 1.95, "SLO 2 s", va="top", ha="right", color=INK2, fontsize=9)
    a.set_xticks(x, [f"{v:g}" for v in E1_LEVELS])
    a.set_xlim(-0.4, len(E1_LEVELS) - 0.6)
    a.set_xlabel("load (x measured capacity)")
    a.set_ylabel("P99 TTFT (s, log scale)")
    a.set_title("(a) E1: no hot document (8K prefixes)", loc="left", fontsize=12, color=INK)
    a.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4)
    # (b) E3
    e3 = e3_p99()
    val = run_validity("E3").set_index(["cfg", "pol"])
    xs = np.arange(len(E3_CFGS))
    w = 0.19
    have = 0
    for k, (pol, lab, color) in enumerate(E3_POLS):
        d = e3[e3.pol == pol].set_index("cfg").reindex(E3_CFGS)
        xk = xs + (k - 1.5) * (w + 0.02)
        mu, sd = d.p99 / 1000, d.sd.fillna(0) / 1000
        b.bar(xk, mu.fillna(0), w, yerr=sd.where(mu.notna() & (sd > 0)), color=color, label=lab, capsize=2.5,
              error_kw={"ecolor": INK2, "elinewidth": 1.0})
        for xi, m_, cfg in zip(xk, mu, E3_CFGS):
            if np.isnan(m_):   # no valid run: overloaded (all runs invalid) or not on the laptop yet
                bad = (cfg, pol) in val.index and val.loc[(cfg, pol), "n_invalid"] > 0
                b.text(xi, 0.06, "overloaded" if bad else "pending", rotation=90, ha="center", va="bottom",
                       fontsize=7.5, color=INK if bad else INK2, fontweight="bold" if bad else "normal")
            else:
                have += 1
    b.set_yscale("log")
    b.set_ylim(0.05, 60)
    b.axhline(2.0, color=INK2, lw=1, ls=":")
    b.text(len(E3_CFGS) - 0.45, 2.0, "SLO 2 s", va="bottom", ha="right", color=INK2, fontsize=9)
    b.set_xticks(xs, [E3_CFG_LABEL[c] for c in E3_CFGS], fontsize=9)
    b.set_ylabel("P99 TTFT (s, log scale)")
    b.set_title("(b) E3: hot documents, mixed lengths", loc="left", fontsize=12, color=INK)
    b.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=4)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(out, f"(E3 bars with data: {have}/{len(E3_CFGS) * len(E3_POLS)})")
    return e3


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "h1"
    if what == "h1":
        p = fig_h1()
        print(p.groupby(["L", "s"])[["extra_wait_pct", "saving", "extra_cold"]].agg(["mean", "min", "max"]).round(1))
    elif what == "compare":
        e3 = fig_compare()
        if len(e3):
            print(e3.pivot_table(index="cfg", columns="pol", values="p99").round(0).to_string())
    else:
        sys.exit(f"unknown mode {what!r}: use h1 or compare")
