"""Paper-style (pgfplots look) versions of the two main figures, for slides.

    venv/bin/python analysis/paper_figures.py    # -> results/figures/paper_h1.{png,pdf}, paper_h2.{png,pdf}

Same data as analysis/report_figures.py (fig_h1_slide / fig_compare). LaTeX sources with the same
numbers: figures/tex/fig_h1_replication.tex, figures/tex/fig_h2_policies.tex.
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import report_figures as rf  # noqa: E402

RED, RED_E = "#D1595F", "#A82A33"
GREEN, GREEN_E = "#9ACD3C", "#5E8C1E"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 13, "axes.spines.top": True, "axes.spines.right": True,
    "axes.edgecolor": "black", "axes.linewidth": 0.8, "xtick.color": "black", "ytick.color": "black",
    "axes.labelcolor": "black", "axes.grid": False,
})


def _style(ax):
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.6, zorder=0)
    ax.tick_params(direction="in", which="both", top=False, right=True)
    leg = ax.legend(loc="upper left", frameon=True, fancybox=False, edgecolor="#b0b0b0", fontsize=12)
    leg.get_frame().set_linewidth(0.6)


def _bars(ax, x, series, w=0.32):
    for k, (vals, lab, fc, ec) in enumerate(series):
        xs = x + (k - (len(series) - 1) / 2) * w
        ax.bar(xs, vals, w * 0.82, color=fc, edgecolor=ec, linewidth=0.9, label=lab, zorder=2)
        for xi, v in zip(xs, vals):
            ax.annotate(f"{v:.2f}" if v < 10 else f"{v:.1f}", (xi, v), textcoords="offset points", xytext=(0, 2),
                        ha="center", va="bottom", fontsize=10.5)


def fig_h1(out="results/figures/paper_h1"):
    pr = rf.h1_paired(rf.e2_steady())
    q = pr[pr.s == "0.8"]
    lens = sorted(q.L.unique(), key=rf._len_tokens)
    n = q.groupby("L").size().reindex(lens)
    cr = (q.groupby("L").cacheroute.mean().reindex(lens) / 1000).values
    nr = (q.groupby("L").cacheroute_affinity.mean().reindex(lens) / 1000).values
    fig, ax = plt.subplots(figsize=(8, 4.3))
    x = np.arange(len(lens))
    _bars(ax, x, [(cr, "CacheRoute (replicates hot prefix)", RED, RED_E),
                  (nr, "No replication", GREEN, GREEN_E)])
    ax.set_yscale("log")
    ax.set_ylim(0.04, 40)
    ax.set_xticks(x, [L.upper() if L.endswith("k") else L for L in lens])
    ax.set_xlabel("Prefix length (tokens)", fontsize=15)
    ax.set_ylabel("Mean TTFT (s)", fontsize=15)
    _style(ax)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    print(out)


def fig_h2(out="results/figures/paper_h2"):
    e3 = rf.e3_seed0()
    pols = [("ours", "Ours"), ("cache", "Cache affinity"), ("sglang", "SGLang"), ("dynamo", "Dynamo"),
            ("cacheroute", "CacheRoute")]
    cfgs = rf.E3_MAIN
    load = {**rf.E3_DESIGN_LOAD, **rf.load_info("E3")}
    vals = [[e3[(c, p)] / 1000 for p, _ in pols] for c in cfgs]
    fig, ax = plt.subplots(figsize=(9.5, 4.3))
    x = np.arange(len(pols))
    labs = [f"{float(load[c]['level']) * 100:.0f}% load ({load[c]['rate']:.1f} req/s)" for c in cfgs]
    _bars(ax, x, [(np.array(vals[0]), labs[0], RED, RED_E), (np.array(vals[1]), labs[1], GREEN, GREEN_E)])
    ax.set_yscale("log")
    ax.set_ylim(0.5, 60)
    ax.set_xticks(x, [lab for _, lab in pols])
    ax.get_xticklabels()[0].set_fontweight("bold")
    ax.set_ylabel("P99 TTFT (s)", fontsize=15)
    _style(ax)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    fig_h1()
    fig_h2()
