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


def _len_tokens(L: str) -> int:
    return int(L[:-1]) * 1024 if L.endswith("k") else int(L)


def e2_runs() -> pd.DataFrame:
    """Valid E2 runs (official analysis: warm-up = max(10%, first control period)): mean / P99 client TTFT."""
    d = pd.read_csv("results/analysis/E2/runs.csv")
    d = d[(d.valid.astype(str) == "True") & d.policy.isin(["cacheroute", "cacheroute_affinity"])].copy()
    d["L"] = d.config.str.extract(r"len(\w+?)_")[0]
    d["s"] = d.config.str.extract(r"_s([0-9.]+)_")[0]
    return d


def fig_h1(out="results/figures/report_h1_replication_vs_prefix.png"):
    """Owner decision 2026-11-20: main panel = MEAN client TTFT of P7 (replicates) vs P8 (no replication) per
    prefix length, E2 at load 0.75, pooled over 3 seeds x 2 Zipf s (6 runs); small panel = P99.
    E2L (load 0.6) is described in the report text only."""
    d = e2_runs()
    lens = sorted(d.L.unique(), key=_len_tokens)
    names = [L.upper() if L.endswith("k") else L for L in lens]
    info = load_info("E2")
    rate = {re.match(r"len(\w+?)_", c).group(1): v["rate"] for c, v in info.items()}
    u = sorted({round(v["hots"][0][2], 2) for v in info.values()})[0]
    pols = [("cacheroute", "P7 CacheRoute (replicates hot doc)", BLUE),
            ("cacheroute_affinity", "P8 no replication (hot doc on 1 card)", AQUA)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.7, 1]})
    x = np.arange(len(lens))
    w = 0.38
    for k, (pol, lab, color) in enumerate(pols):
        m = d[d.policy == pol].groupby("L").mean_ttft_ok_ms.mean().reindex(lens) / 1000
        xs = x + (k - 0.5) * w
        a.bar(xs, m, w * 0.94, color=color, label=lab, zorder=2)
        for xi, v in zip(xs, m):
            a.annotate(f"{v * 1000:.0f} ms", (xi, v), textcoords="offset points", xytext=(0, 3), ha="center",
                       va="bottom", fontsize=9, color=INK)
    # crossover note at the longest prefix: P8 faster in how many seed pairs?
    L = lens[-1]
    q = d[d.L == L].pivot_table(index=["s", "seed"], columns="policy", values="mean_ttft_ok_ms")
    n_win, n = int((q.cacheroute_affinity < q.cacheroute).sum()), len(q)
    gain = 1 - q.cacheroute_affinity.mean() / q.cacheroute.mean()
    top = d[d.L == L].groupby("policy").mean_ttft_ok_ms.mean().max() / 1000
    a.annotate(f"{names[-1]}: no replication {gain:.0%} faster\n(P8 < P7 in {n_win}/{n} seed pairs)",
               (x[-1], top * 2.2), ha="center", va="bottom", fontsize=10, color=INK, fontweight="bold")
    a.set_yscale("log")
    a.set_ylim(0.04, 40)
    a.set_xlim(-0.6, len(lens) - 0.4)
    a.set_xticks(x, [f"{nm}\n{rate[Lk]:.1f} req/s" for nm, Lk in zip(names, lens)])
    a.grid(axis="x", visible=False)
    a.set_xlabel("prefix length (tokens); total request rate over 3 GPUs")
    a.set_ylabel("mean time to first token (s, log scale)")
    a.set_title("(a) Mean TTFT: replication wins at short prefixes, loses at 8K", loc="left", fontsize=11.5,
                color=INK, pad=20)
    a.text(0, 1.015, f"E2: load 0.75 x capacity, hot doc (60% of requests) = {u:g} cards; "
           f"mean of 6 runs (3 seeds x Zipf s 0.8 / 1.2)", transform=a.transAxes, fontsize=9, color=INK2,
           va="bottom")
    a.legend(fontsize=9, loc="upper left")
    # (b) P99, secondary
    for k, (pol, lab, color) in enumerate(pols):
        m = d[d.policy == pol].groupby("L").p99_ttft_ms.mean().reindex(lens) / 1000
        b.plot(x + (k - 0.5) * 0.08, m, color=color, marker="o" if k == 0 else "s", ms=7, lw=2, label=lab)
    b.set_yscale("log")
    b.axhline(2.0, color=INK2, lw=1, ls=":")
    b.text(-0.35, 2.0, "SLO 2 s", va="bottom", ha="left", color=INK2, fontsize=8.5)
    b.set_xlim(-0.5, len(lens) - 0.5)
    b.set_xticks(x, names)
    b.set_xlabel("prefix length (tokens)")
    b.set_ylabel("P99 TTFT (s, log scale)")
    b.set_title("(b) P99 (same runs)", loc="left", fontsize=11.5, color=INK, pad=20)
    b.text(0, 1.015, "8K: both overloaded (7.5-35 s), order flips run to run", transform=b.transAxes,
           fontsize=9, color=INK2, va="bottom")
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(out)
    return d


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
    fig.text(0.01, -0.02,
             "Benchmark: our synthetic generator (load_gen.py, configs/E3.yaml): 44 docs, lengths 16K/512/2K/8K, Zipf s = 1.2;\n"
             "hot docs 512 = 40% and 16K = 35% of requests, swapped every 90 s; request = doc prefix + 256-token question,\n"
             "1 output token; Poisson arrivals, 330 s per run. Setup: Qwen3-8B, vLLM 0.31.0, 3x RTX 6000 Ada, 1 worker per GPU.\n"
             "Load = level x 3 GPUs x q_cap (q_cap = 11.36 req/s per GPU for this length mix, measured in E0).\n"
             "P3 = GPU with most cache; P4/P5 = our re-implementations of SGLang-/Dynamo-style routing;\n"
             "P6 = per request, pick GPU with lowest predicted TTFT; P7 = CacheRoute (30 s replication plan); P8 = P7 without copies.",
             ha="left", va="top", fontsize=8.5, color=INK2)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(out, f"(bars with data: {have}/{len(cfgs) * n_pol}, seed 0)")
    return e3

if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "h1"
    if what == "h1":
        d = fig_h1()
        print(d.groupby(["L", "policy"])[["mean_ttft_ok_ms", "p99_ttft_ms"]].mean().round(0).to_string())
    elif what == "compare":
        e3 = fig_compare()
        for k, v in sorted(e3.items()):
            if k[0] in E3_MAIN:
                print(k, v)
    else:
        sys.exit(f"unknown mode {what!r}: use h1 or compare")
