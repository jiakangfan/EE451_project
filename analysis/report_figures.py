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


def e2_steady() -> pd.DataFrame:
    """Per valid E2 run (P7 / P8): mean client TTFT of successful requests in the SECOND HALF of the run
    (owner decision 2026-11-20).  At long prefixes every run starts with empty caches and the first cold
    prefills build a backlog that takes about half the run to drain for both policies; the official warm-up
    (max(10%, first 30 s period)) is too short for that, so the whole-run mean mostly measures the start-up."""
    rows = []
    for _, r in e2_runs().iterrows():
        d = pd.read_csv(f"results/E2/{r.config}/{r.policy}_seed{r.seed}.csv")
        t0, t1 = d.t.min(), d.t.max()
        late = d[(d.t >= t0 + 0.5 * (t1 - t0)) & (d.failed == 0) & d.ttft_ms.notna()]
        hot = late.key == "d0000"
        rows.append({"L": r.L, "s": r.s, "seed": r.seed, "policy": r.policy, "mean": late.ttft_ms.mean(),
                     "hot": late[hot].ttft_ms.mean(), "other": late[~hot].ttft_ms.mean()})
    return pd.DataFrame(rows)


def h1_paired(d: pd.DataFrame, col: str = "mean") -> pd.DataFrame:
    """Per (prefix, Zipf s, seed) where BOTH P7 and P8 runs are valid: `col` of each policy."""
    m = d.pivot_table(index=["L", "s", "seed"], columns="policy", values=col).dropna()
    return m.reset_index()


def fig_h1(out="results/figures/report_h1_replication_vs_prefix.png"):
    """Mean client TTFT (second half of each run) of P7 (replicates the hot doc) vs P8 (no replication) per
    prefix length, E2 at load 0.75, one panel per Zipf s.  Only seed pairs where both runs are valid."""
    pr = h1_paired(e2_steady())
    lens = sorted(pr.L.unique(), key=_len_tokens)
    names = [L.upper() if L.endswith("k") else L for L in lens]
    info = load_info("E2")
    rate = {re.match(r"len(\w+?)_", c).group(1): v["rate"] for c, v in info.items()}
    u = sorted({round(v["hots"][0][2], 2) for v in info.values()})[0]
    pols = [("cacheroute", "P7 CacheRoute (copies the hot doc)", BLUE),
            ("cacheroute_affinity", "P8 no copies", AQUA)]
    zipfs = sorted(pr.s.unique(), key=float)                    # e.g. 0.5 (8K only), 0.8, 1.2
    lens_of = {z: [L for L in lens if (pr[pr.s == z].L == L).any()] for z in zipfs}
    fig, axes = plt.subplots(1, len(zipfs), figsize=(1.45 * sum(len(v) for v in lens_of.values()) + 1.6, 4.8),
                             sharey=True, gridspec_kw={"width_ratios": [len(lens_of[z]) for z in zipfs]})
    w = 0.38
    for ax, s_ in zip(np.atleast_1d(axes), zipfs):
        q = pr[pr.s == s_]
        lens_s = lens_of[s_]
        x = np.arange(len(lens_s))
        for k, (pol, lab, color) in enumerate(pols):
            m = q.groupby("L")[pol].mean().reindex(lens_s) / 1000
            xs = x + (k - 0.5) * w
            ax.bar(xs, m.fillna(0), w * 0.94, color=color, label=lab, zorder=2)
            for xi, v in zip(xs, m):
                if not np.isnan(v):
                    ax.annotate(f"{v:.2f}" if v < 10 else f"{v:.1f}", (xi, v), textcoords="offset points",
                                xytext=(0, 3), ha="center", va="bottom", fontsize=8.5, color=INK)
        ticks = []
        for L in lens_s:
            nm = L.upper() if L.endswith("k") else L
            n = int((q.L == L).sum())
            t = f"{nm}\n{rate[L]:.1f} req/s"
            if n < 3:
                t += f"\n({n} valid pair{'s' if n != 1 else ''})"
            ticks.append(t)
        ax.set_xticks(x, ticks)
        ax.set_yscale("log")
        ax.set_ylim(0.04, 60)
        ax.set_xlim(-0.6, len(lens_s) - 0.4)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"Zipf s = {s_}", loc="left", fontsize=12, color=INK)
        ax.set_xlabel("prefix length; total req/s over 3 GPUs" if len(lens_s) > 1 else "total req/s")
    axes = np.atleast_1d(axes)
    axes[0].set_ylabel("mean time to first token (s, log scale)")
    axes[int(np.argmax([len(lens_of[z]) for z in zipfs]))].legend(fontsize=9, loc="upper left")
    fig.suptitle(f"Copying the hot document vs not (load 0.75 x capacity, hot doc = {u:g} cards): mean TTFT in "
                 f"the second half of each run", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    hot512 = info.get("len512_s0.8_w0.6_r0.75", {}).get("hots", [(512, float("nan"), 0)])[0][1]
    fig.text(0.01, -0.01, f"512, no copies: the hot doc alone sends {hot512:.0f} req/s to one card, which can serve "
             f"about 20.6 req/s, so its queue keeps growing.\nCached requests only compute the 256-token question, "
             f"so TTFT barely grows with prefix length; 16K: near overload for both.", ha="left", va="top", fontsize=9, color=INK2)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(out)
    return pr


# ---------------------------------------------------------------------------------------------------------
# Figure 2: policy comparison on hot-prefix workloads only (E3).  Owner decision 2026-11-20: E1 (no hot doc)
# is not plotted.  "Ours" = P6 (cost-model routing, q1 queue term); Ours-full (P6 + P9's 30 s replica plan)
# is shown as a variant.  Highlight = colour and order only; values are exactly as measured.
OURS_LIGHT, BASE = "#f6b89c", "#a9a8a1"     # Ours-full: light step of the ours hue (also hatched); baselines: gray
E3_POLS = [  # key, bar label, face colour, hatch
    ("ours", "Ours\n(P6)", ORANGE, None),
    ("cache", "Cache\n(P3)", BASE, None),
    ("sglang", "SGLang\n(P4)", BASE, None),
    ("dynamo", "Dynamo\n(P5)", BASE, None),
    ("cacheroute", "CacheRoute\n(P7)", BASE, None),
]   # owner decisions 2026-11-20: Ours-full / P9 dropped; P8 (no-replication control) belongs to E2, not this figure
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
    fig, axes = plt.subplots(1, len(cfgs), figsize=(5.2 * len(cfgs), 4.2), sharey=True, squeeze=False)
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
        ax.set_xticks(x, [lab for _, lab, _, _ in E3_POLS])
        ax.get_xticklabels()[0].set_fontweight("bold")
        ax.grid(axis="x", visible=False)
        lv = load[cfg]
        ax.set_title(f"Load {float(lv['level'])} x capacity ({lv['rate']:.1f} req/s)", loc="left", fontsize=11, color=INK)
    axes[0][0].set_ylabel("P99 TTFT (s, log scale)")
    fig.suptitle("P99 time to first token with two hot documents (512 + 16K tokens) - lower is better",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.text(0.01, -0.01, "Synthetic workload, Qwen3-8B on 3 GPUs, seed 0.  Dotted line = 2 s SLO.",
             ha="left", va="top", fontsize=9, color=INK2)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(out, f"(bars with data: {have}/{len(cfgs) * n_pol}, seed 0)")
    return e3

def fig_h1_slide(s_="0.8", out="results/figures/slide_h1_s08.png", setup=False):
    """Slide version of Figure 1 (owner request 2026-11-20: one Zipf value, few words). Same data as fig_h1.
    setup=True (report_h1_s08.png): also state load, hot-doc cards, req/s per length and valid-pair counts."""
    pr = h1_paired(e2_steady())
    q = pr[pr.s == s_]
    lens = sorted(q.L.unique(), key=_len_tokens)
    names = [L.upper() if L.endswith("k") else L for L in lens]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(lens))
    w = 0.38
    for k, (pol, lab, color) in enumerate([("cacheroute", "Copy (CacheRoute)", BLUE),
                                            ("cacheroute_affinity", "No copy", AQUA)]):
        m = q.groupby("L")[pol].mean().reindex(lens) / 1000
        xs = x + (k - 0.5) * w
        ax.bar(xs, m, w * 0.94, color=color, label=lab, zorder=2)
        for xi, v in zip(xs, m):
            ax.annotate(f"{v:.2f}" if v < 10 else f"{v:.1f}", (xi, v), textcoords="offset points",
                        xytext=(0, 3), ha="center", va="bottom", fontsize=10, color=INK)
    n = q.groupby("L").size().reindex(lens)
    if setup:
        info = load_info("E2")
        rate = {re.match(r"len(\w+?)_", c_).group(1): v["rate"] for c_, v in info.items()}
        u = sorted({round(v["hots"][0][2], 2) for v in info.values()})[0]
        ax.set_xticks(x, [f"{nm}\n{rate[L]:.1f} req/s" + (f"\n({c} valid pair{'s' if c != 1 else ''})" if c < 3 else "")
                          for nm, L, c in zip(names, lens, n)], fontsize=11)
        ax.set_title("Copying the hot document vs not (Zipf s = " + s_ + ")", loc="left", fontsize=12.5,
                     color=INK, pad=34)
        ax.text(0, 1.015, f"load 0.75 x capacity, hot doc = {u:g} cards (60% of requests)\n"
                "mean TTFT in the second half of each run; 3 valid seed pairs unless marked",
                transform=ax.transAxes, fontsize=9, color=INK2, va="bottom", linespacing=1.3)
        ax.set_ylim(0.04, 120)
    else:
        ax.set_xticks(x, [nm + ("*" if c < 3 else "") for nm, c in zip(names, n)], fontsize=12)
    ax.set_yscale("log")
    ax.set_ylim(0.04, 120 if setup else 30)
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("mean TTFT (s, log scale)")
    ax.set_xlabel("prefix length (tokens)" + ("; total request rate over 3 GPUs" if setup else ""))
    ax.legend(fontsize=10, loc="upper left", frameon=False)
    fig.tight_layout()
    if (n < 3).any() and not setup:
        fig.text(0.01, -0.01, "* 1 valid pair of runs", ha="left", va="top", fontsize=9, color=INK2)
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print(out)
    return q


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "h1"
    if what == "h1":
        pr = fig_h1()
        print(pr.round(0).to_string())
    elif what == "h1slide":
        print(fig_h1_slide().round(0).to_string())
    elif what == "h1s08":
        print(fig_h1_slide(out="results/figures/report_h1_s08.png", setup=True).round(0).to_string())
    elif what == "compare":
        e3 = fig_compare()
        for k, v in sorted(e3.items()):
            if k[0] in E3_MAIN:
                print(k, v)
    else:
        sys.exit(f"unknown mode {what!r}: use h1 or compare")
