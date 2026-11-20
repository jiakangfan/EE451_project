#!/usr/bin/env python3
"""Refit the piecewise_max_v1 prefill cost model on serial cold/hot profiles (real_ttft.py legacy format).

    python tools/fit_cost_model.py --profiles results/stage0/G1/ttft_8b_indus_run1.txt ... \
        --name indus_v1 --gpu "RTX 6000 Ada (indus, 300 W cap)" --out configs/cost_model_indus_v1.yaml

Model (cost_model.PiecewiseMaxV1):  prefill_ms(n, c) = max(floor, compute)
    floor   = floor_base + floor_per_tok * n
    compute = compute_base + per_new_tok * m + attn * (m * c + m^2 / 2),  m = n - c
Cold rows (c = 0) fit (compute_base, per_new_tok, attn); hot rows (c = hot_cached, m = n - c) fit
(floor_base, floor_per_tok).  Both by least squares on relative error (each row divided by its TTFT), so
short and long prompts weigh the same.  Prints per-length medians, predictions and errors; never edits v0.
"""
from __future__ import annotations

import argparse
import statistics
import sys

import numpy as np


def load(paths):
    rows = []
    for p in paths:
        for line in open(p):
            s = line.split()
            if len(s) != 7:
                continue
            try:
                n, _i, tok, cold, cold_c, hot, hot_c = (float(x) for x in s)
            except ValueError:
                continue
            rows.append((int(n), cold, int(cold_c), hot, int(hot_c)))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profiles", nargs="+", required=True)
    ap.add_argument("--name", default="indus_v1")
    ap.add_argument("--gpu", default="RTX 6000 Ada")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rows = load(a.profiles)
    if not rows:
        print("no profile rows", file=sys.stderr)
        return 2
    # cold: y = cb + pn*n + at*n^2/2   (c = cold_cached, normally 0)
    A, y = [], []
    for n, cold, cc, _h, _hc in rows:
        m = n - cc
        A.append([1.0, m, m * cc + m * m / 2])
        y.append(cold)
    A, y = np.array(A), np.array(y)
    w = 1 / y
    cb, pn, at = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)[0]
    # hot: y = fb + fp*n  (the floor branch; compute for m = 16 is far below it)
    B, z = [], []
    for n, _c, _cc, hot, hc in rows:
        B.append([1.0, n])
        z.append(hot)
    B, z = np.array(B), np.array(z)
    v = 1 / z
    fb, fp = np.linalg.lstsq(B * v[:, None], z * v, rcond=None)[0]
    coef = {"floor_base": round(float(fb), 4), "floor_per_tok": round(float(fp), 7),
            "compute_base": round(float(cb), 4), "per_new_tok": round(float(pn), 7), "attn": round(float(at), 10)}

    sys.path.insert(0, ".")
    from cost_model import PiecewiseMaxV1
    cm = PiecewiseMaxV1(a.name, "piecewise_max_v1", "<fit>", coef)
    print(f"coef: {coef}")
    print("| n | cold median | cold pred | err | hot median | hot pred | err |")
    print("|---|---|---|---|---|---|---|")
    worst = 0.0
    for n in sorted({r[0] for r in rows}):
        rs = [r for r in rows if r[0] == n]
        cm_, hm_ = statistics.median(r[1] for r in rs), statistics.median(r[3] for r in rs)
        hc = int(statistics.median(r[4] for r in rs))
        pc, ph = cm.prefill_ms(n, 0), cm.prefill_ms(n, hc)
        ec, eh = (pc - cm_) / cm_ * 100, (ph - hm_) / hm_ * 100
        worst = max(worst, abs(ec), abs(eh))
        print(f"| {n} | {cm_:.1f} | {pc:.1f} | {ec:+.1f}% | {hm_:.1f} | {ph:.1f} | {eh:+.1f}% |")
    print(f"worst |err| on per-length medians: {worst:.1f}%")
    if a.out:
        with open(a.out, "w") as f:
            f.write(f"# Prefill cost model refit on indus serial profiles (tools/fit_cost_model.py).\n"
                    f"# v0 (L40S) stays unchanged in configs/cost_model_v0.yaml (contract rule 5).\n"
                    f"# Decimals written out in full: PyYAML parses some scientific notation as strings.\n"
                    f"name: {a.name}\nform: piecewise_max_v1\nunits: {{n: tokens, c: tokens, out: ms}}\n"
                    f"fit:                              # informational only; the code does not read it\n"
                    f"  source: [{', '.join(a.profiles)}]\n  model: Qwen/Qwen3-8B\n  gpu: \"{a.gpu}\"\n"
                    f"  vllm: 0.31.0\n  concurrency: 1\n  worst_median_err_pct: {worst:.1f}\ncoef:\n")
            for k, val in coef.items():
                f.write(f"  {k}: {np.format_float_positional(val, trim='-')}\n")
        print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
