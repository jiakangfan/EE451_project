"""T9: figures (PNG, English labels). Fixed per-policy styles from plan 06 T9."""
from __future__ import annotations

import datetime as _dt
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from analysis.tables import View, e2_rows, exp_type, porder  # noqa: E402

STYLE = {
    "rr": ("P1 Round robin", "#999999", "--", "o", 1.6),
    "ll": ("P2 Least load", "#000000", "--", "s", 1.6),
    "cache": ("P3 Cache only", "#56B4E9", "-", "^", 1.6),
    "sglang": ("P4 SGLang-style (reimpl., default)", "#009E73", "-", "D", 1.6),
    "sglang_tuned": ("P4 SGLang-style (reimpl., tuned)", "#009E73", ":", "D", 1.6),
    "dynamo": ("P5 Dynamo-style (reimpl.)", "#E69F00", "-", "v", 1.6),
    "ours": ("P6 Ours-v0", "#D55E00", "-", "o", 2.4),
    "cacheroute": ("P7 CacheRoute (reimpl.)", "#0072B2", "-", "P", 1.6),
    "cacheroute_affinity": ("P8 CacheRoute-affinity (k=1)", "#0072B2", "--", "X", 1.6),
    "ours_replicate": ("P9 Ours-replicate", "#CC79A7", "-", "*", 2.4),
    "ours_full": ("Ours-full (P6 routing + P9 replication)", "#7F3C8D", "-", "p", 2.8),
    "kvrouting": ("P10 KVRouting", "#A6761D", "-", "h", 1.6),
}
plt.rcParams.update({"font.size": 13, "figure.facecolor": "white", "axes.facecolor": "white"})


def _stamp(fig, view: View, synth: bool):
    commits = sorted({str(r.meta.get("git_commit"))[:7] for r in view.res.runs
                      if r.meta and r.meta.get("git_commit")})
    fig.text(0.995, 0.005, f"{','.join(commits) or 'no-commit'} · {_dt.date.today().isoformat()}",
             ha="right", va="bottom", fontsize=7, color="#666666")
    if synth:
        fig.text(0.5, 0.5, "SYNTHETIC TEST DATA", ha="center", va="center", fontsize=40, color="red",
                 alpha=0.25, rotation=30, transform=fig.transFigure)


def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")


def p99_vs_rate(view: View, entries, path, synth, policies=None):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rates = [float(e.get("rate", 0)) for e in entries]
    names = [e["name"] for e in entries]
    pols = porder({p for (c, p) in view.S if c in names})
    if policies:
        pols = [p for p in pols if p in policies]
    finite = [view.val(c, p, "p99_ttft_ms") for c in names for p in pols]
    finite = [v for v in finite if v is not None and v == v and math.isfinite(v) and v > 0]
    top = max(finite + [view.slo]) * 2.0
    span = (max(rates) - min(rates)) if len(rates) > 1 else 1.0
    for i, p in enumerate(pols):
        lab, col, ls, mk, lw = STYLE.get(p, (p, "#333333", "-", "o", 1.6))
        off = (i - (len(pols) - 1) / 2) * 0.006 * span
        xs, ys, es, hollow, infx = [], [], [], [], []
        for x, c in zip(rates, names):
            r = view.S.get((c, p))
            v = None if not r else r.get("p99_ttft_ms_mean")
            if v is None or v != v:
                xs.append(np.nan); ys.append(np.nan); es.append(0); hollow.append(False)  # noqa: E702
                continue
            if math.isinf(v):
                infx.append(x + off)
                xs.append(np.nan); ys.append(np.nan); es.append(0); hollow.append(False)  # noqa: E702
                continue
            sd = r.get("p99_ttft_ms_std")
            xs.append(x + off); ys.append(v); es.append(0 if sd is None or sd != sd else sd)  # noqa: E702
            hollow.append(r.get("n_seeds_valid", 0) <= 1)
        ax.plot(xs, ys, ls=ls, color=col, lw=lw, label=lab, marker=None)
        for x, y, e, h in zip(xs, ys, es, hollow):
            if x != x:
                continue
            ax.plot([x], [y], marker=mk, color=col, ms=7, mfc="white" if h else col, ls="none")
            if e and not h:
                ax.errorbar([x], [y], yerr=[[min(e, y * 0.999)], [e]], color=col, capsize=3, ls="none")
        if infx:
            ax.plot(infx, [top] * len(infx), marker="^", color=col, ls="none", ms=8)
    ax.axhline(view.slo, color="#444444", ls="--", lw=1)
    ax.text(max(rates), view.slo * 1.05, f"SLO = {view.slo:g} ms", ha="right", va="bottom", fontsize=10,
            color="#444444")
    ax.set_yscale("log")
    ax.set_xticks(rates)
    rps = [r.metrics.get("rate_rps") for r in view.res.runs if r.config in names]
    unit = entries[0].get("rate_unit")
    if unit == "rps":
        ax.set_xlabel("Arrival rate (req/s)")
    else:
        one = _one_x_rps(view, entries)
        ax.set_xlabel("Arrival rate (× total q_cap" + (f"; 1.0× = {one:.2f} req/s)" if one else ")"))
    ax.set_ylabel("P99 TTFT (ms)")
    ax.set_ylim(top=top * 1.3)
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    _stamp(fig, view, synth)
    _save(fig, path)
    return fig


def _one_x_rps(view, entries):
    vals = []
    for e in entries:
        x = float(e.get("rate", 0))
        rs = [r.metrics.get("rate_rps") for r in view.res.runs if r.config == e["name"] and r.metrics.get("rate_rps")]
        if x > 0 and rs:
            vals.append(np.mean(rs) / x)
    return float(np.mean(vals)) if vals else None


def e2_delta(view: View, path, synth):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    groups = e2_rows(view)
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    allx = set()
    for k, lst in groups.items():
        by_s = {}
        for e, d, mk in lst:
            if isinstance(e.get("prefix_len"), int):
                by_s.setdefault(e.get("zipf_s"), []).append((e["prefix_len"], d, mk))
        for i, s in enumerate(sorted(by_s, key=float)):
            pts = sorted(by_s[s])
            col = colors[i % len(colors)]
            xs = [p[0] for p in pts]
            ys = [p[1]["mean"] for p in pts]
            allx |= set(xs)
            lab = f"Zipf s = {s}" + (f" [{k[:30]}]" if len(groups) > 1 else "")
            ax.plot(xs, ys, color=col, lw=1.8, label=lab)
            for x, d, mk in pts:
                if d["mean"] != d["mean"]:
                    continue
                h = mk == 1
                ax.plot([x], [d["mean"]], marker="o", color=col, mfc="white" if h else col, ls="none", ms=7)
                if d["std"] == d["std"]:
                    ax.errorbar([x], [d["mean"]], yerr=d["std"], color=col, capsize=3, ls="none")
    ax.set_xscale("log", base=2)
    ticks = sorted(allx) or [512, 2048, 8192]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t // 1024}K" if t >= 1024 else str(t) for t in ticks])
    ax.axhline(0, color="black", lw=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(min(lo, -5), max(hi, 5))
    ax.text(0.01, 0.97, "replication helps ↑", transform=ax.transAxes, va="top", fontsize=9)
    ax.text(0.01, 0.03, "hurts ↓", transform=ax.transAxes, va="bottom", fontsize=9)
    ax.set_xlabel("Prefix length (tokens)")
    ax.set_ylabel("Δ: P99 improvement of P7 over P8 (%)")
    ax.legend(fontsize=9, frameon=False, loc="upper right")
    _stamp(fig, view, synth)
    _save(fig, path)
    return fig


def e4_scatter(view: View, entries, path, synth, policy="ours", seed=451):
    fig, ax = plt.subplots(figsize=(6, 6))
    cmap = plt.get_cmap("viridis")
    pts = []
    rates = [float(e.get("rate", 0)) for e in entries]
    mapes = []
    for i, e in enumerate(entries):
        col = cmap(0.15 + 0.7 * (i / max(1, len(entries) - 1)))
        mp = view.val(e["name"], policy, "mape_pct")
        mapes.append((rates[i], mp))
        for r in view.runs_of(e["name"], policy):
            al = r.aligned
            if al is None or "est_chosen" not in al:
                continue
            sel = al[(~al["is_warmup"]) & al["ok"]]
            for x, y in zip(sel["est_chosen"], sel["ttft_ms"]):
                if x > 0 and y > 0:
                    pts.append((x, y, i, col))
    rng = np.random.default_rng(seed)
    if pts:
        order = rng.permutation(len(pts))   # shuffled draw order so high-load points do not hide low-load ones
        ax.scatter([pts[j][0] for j in order], [pts[j][1] for j in order], s=8, alpha=0.35,
                   c=[pts[j][3] for j in order], lw=0)
    for i, e in enumerate(entries):
        ax.scatter([], [], s=20, color=cmap(0.15 + 0.7 * (i / max(1, len(entries) - 1))), label=f"{rates[i]:g}×")
    if pts:
        v = np.array([[p[0], p[1]] for p in pts])
        lo, hi = max(1.0, v.min() / 1.5), v.max() * 1.5
    else:
        lo, hi = 10.0, 10000.0
    g = np.array([lo, hi])
    ax.plot(g, g, "k--", lw=1)
    ax.plot(g, 2 * g, color="#888888", ls=":", lw=1)
    ax.plot(g, g / 2, color="#888888", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("Predicted TTFT, est[worker] (ms)")
    ax.set_ylabel("Measured TTFT, client side (ms)")
    ax.legend(fontsize=9, frameon=False, loc="lower right", title="Rate")
    txt = "\n".join(f"{r:g}×: MAPE {m:.1f}%" for r, m in mapes if m is not None and m == m)
    if txt:
        ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=9,
                bbox=dict(boxstyle="round", fc="white", ec="#cccccc"))
    _stamp(fig, view, synth)
    _save(fig, path)
    return fig


def e4_error_vs_rate(view: View, entries, path, synth, policy="ours"):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True)
    rates = [float(e.get("rate", 0)) for e in entries]
    for ax, m, yl in ((a1, "mape_pct", "MAPE (%)"), (a2, "noise_frac_pct", "Noisy decisions (%)")):
        ys, es = [], []
        for e in entries:
            r = view.S.get((e["name"], policy)) or {}
            ys.append(r.get(f"{m}_mean", np.nan))
            sd = r.get(f"{m}_std", np.nan)
            es.append(0 if sd is None or sd != sd else sd)
        ax.errorbar(rates, ys, yerr=es, color=STYLE["ours"][1], marker="o", capsize=3, lw=2)
        ax.set_ylabel(yl)
    a1.axhline(15, color="#444444", ls="--", lw=1)
    a1.axhline(30, color="#444444", ls=":", lw=1)
    a2.set_xticks(rates)
    a2.set_xlabel("Arrival rate (× total q_cap)" if entries[0].get("rate_unit") != "rps" else "Arrival rate (req/s)")
    _stamp(fig, view, synth)
    _save(fig, path)
    return fig


def write_all(res, opts, out_root, synth) -> list[str]:
    out = os.path.join(out_root, "figures")
    view = View(res, opts)
    exp = exp_type(res.cfg["experiment"])
    lab = res.exp_label
    made = []

    def keep(fig, name):
        made.append(os.path.join(out, name))
        plt.close(fig)
    groups = view.sweep_groups()
    if exp == "E1":
        for sid, entries in groups:
            sfx = "" if len(groups) == 1 else f"_g{sid}"
            keep(p99_vs_rate(view, entries, os.path.join(out, f"{lab}_p99_vs_rate{sfx}.png"), synth),
                 f"{lab}_p99_vs_rate{sfx}.png")
            pol = getattr(opts, "e4_policy", "ours")
            e4 = res.exp_label_e4
            keep(e4_scatter(view, entries, os.path.join(out, f"{e4}_pred_vs_measured{sfx}.png"), synth, pol),
                 f"{e4}_pred_vs_measured{sfx}.png")
            keep(e4_error_vs_rate(view, entries, os.path.join(out, f"{e4}_error_vs_rate{sfx}.png"), synth, pol),
                 f"{e4}_error_vs_rate{sfx}.png")
    elif exp == "E3":
        for sid, entries in groups:
            name = f"{lab}_ctrl512_p99_vs_rate.png" if entries[0].get("prefix_len") == 512 else \
                f"{lab}_p99_vs_rate{'' if len(groups) <= 2 else f'_g{sid}'}.png"
            keep(p99_vs_rate(view, entries, os.path.join(out, name), synth), name)
    elif exp == "E2":
        keep(e2_delta(view, os.path.join(out, f"{lab}_delta_vs_prefix.png"), synth), f"{lab}_delta_vs_prefix.png")
    else:
        for sid, entries in groups:
            name = f"{lab}_p99_vs_rate{'' if len(groups) == 1 else f'_g{sid}'}.png"
            keep(p99_vs_rate(view, entries, os.path.join(out, name), synth), name)
    return made
