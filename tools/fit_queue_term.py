#!/usr/bin/env python3
"""Fit the batching-aware queue term (cost model form piecewise_max_q1) from router logs, and
print the E2 replication saving table used to calibrate P9's theta.  No GPU; reads results/.

  python tools/fit_queue_term.py [--results results] [--out results/cost_model_q1]

Queue state per decision (requests still waiting for their first token on the chosen worker,
their uncached tokens) is rebuilt from the logs exactly as State tracks it (dispatch at decision
ts, release at ts + ttft_router).  Warm-up (first 10 %) is used for the replay, not for fitting.
Fit: ttft_router - own prefill_ms = a * pending_new_tok + b * pending_cnt, weighted 1/ttft.
Train: E1 all policies except ours + E2 seed 0.  Test: E1 ours + E2 seeds 1-2.
"""
from __future__ import annotations

import argparse, glob, heapq, json, os, sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analysis import align  # noqa: E402


def load(root: str, exp: str) -> pd.DataFrame:
    out = []
    for meta in sorted(glob.glob(f"{root}/{exp}/*/*.meta.json")):
        base = meta[:-len(".meta.json")]
        cfg, name = base.split("/")[-2], os.path.basename(base)
        pol, seed = name.rsplit("_seed", 1)
        if not json.load(open(meta)).get("valid", True):
            continue
        df = align.load_csv(base + ".csv")
        js = align.load_jsonl(base + ".jsonl", 3)
        al = align.align(df, js["decisions"], js.get("dones"))[0]
        al = al[al.ok & al.ttft_router_ms.notna()].copy()
        w = al.worker.astype(int).values
        al["worker"] = w
        al["pend"] = [p[i] for p, i in zip(al.pending_ms, w)]
        al["est_w"] = [p[i] for p, i in zip(al.est, w)]
        al["self"] = al.est_w - al.pend
        al["match_w"] = [p[i] for p, i in zip(al.matched, w)]
        n = len(al)
        al["warm"] = np.arange(n) < int(0.1 * n)
        al["exp"], al["cfg"], al["pol"], al["seed"] = exp, cfg, pol, int(seed)
        out.append(al[["exp", "cfg", "pol", "seed", "ts", "key", "worker", "prefix_len", "prompt_tokens",
                       "cached_tokens", "match_w", "pend", "self", "est_w", "ttft_router_ms", "ttft_ms",
                       "warm"]])
    return replay(pd.concat(out, ignore_index=True))


def replay(d: pd.DataFrame) -> pd.DataFrame:
    out = []
    for _, g in d.groupby(["exp", "cfg", "pol", "seed"], sort=False):
        g = g.sort_values("ts").copy()
        cnt, new, heap, qc, qn = [0] * 3, [0.0] * 3, [], [], []
        for r in g.itertuples(index=False):
            while heap and heap[0][0] <= r.ts:
                _, w, nn = heapq.heappop(heap)
                cnt[w] -= 1
                new[w] -= nn
            w = int(r.worker)
            qc.append(cnt[w]); qn.append(new[w])
            nn = r.prompt_tokens - r.match_w
            cnt[w] += 1; new[w] += nn
            heapq.heappush(heap, (r.ts + r.ttft_router_ms / 1000.0, w, nn))
        g["q_cnt"], g["q_new"] = qc, qn
        out.append(g)
    return pd.concat(out, ignore_index=True)


def ape(pred, d):
    return np.abs(pred - d.ttft_router_ms) / d.ttft_router_ms * 100


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/cost_model_q1")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    e1, e2 = load(a.results, "E1"), load(a.results, "E2")
    e1, e2 = e1[~e1.warm], e2[~e2.warm]
    e1["rate"] = e1.cfg.str.extract(r"_r([0-9.]+)$")[0]
    e2["L"] = e2.cfg.str.extract(r"len(\w+?)_")[0]
    tr = pd.concat([e1[e1.pol != "ours"], e2[e2.seed == 0]])
    A = tr[["q_new", "q_cnt"]].values
    wt = 1 / tr.ttft_router_ms.values
    coef, *_ = np.linalg.lstsq(A * wt[:, None], (tr.ttft_router_ms - tr["self"]).values * wt, rcond=None)
    q = lambda d: d["self"] + d[["q_new", "q_cnt"]].values @ coef  # noqa: E731
    te1, te2 = e1[e1.pol == "ours"], e2[e2.seed > 0]
    lines = [f"q_per_new_tok = {coef[0]:.5f} ms/token   q_per_req = {coef[1]:.5f} ms/request",
             f"train rows {len(tr)}, test rows {len(te1) + len(te2)}", "",
             "E1 ours (E4 view, router-side TTFT) MAPE % by rate: v1 -> q1"]
    for r, g in te1.groupby("rate"):
        lines.append(f"  rate {r}: {ape(g.est_w, g).mean():.1f} -> {ape(q(g), g).mean():.1f}")
    lines.append("E2 seeds 1-2 MAPE % by prefix / policy: v1 -> q1")
    for (L, p), g in te2.groupby(["L", "pol"]):
        lines.append(f"  {L:>4} {p:20s}: {ape(g.est_w, g).mean():.1f} -> {ape(q(g), g).mean():.1f}")
    te = pd.concat([te1, te2])
    lines.append(f"overall test MAPE %: v1 {ape(te.est_w, te).mean():.1f} -> q1 {ape(q(te), te).mean():.1f}")

    # E2 replication saving (P8 total TTFT - P7 total TTFT, per 30 s period), all seeds
    lines += ["", "E2 real replication saving per 30 s period (sum of client TTFT, s; >0 = replication helps)"]
    for (cfg, seed), g in e2[e2.pol.isin(["cacheroute", "cacheroute_affinity"])].groupby(["cfg", "seed"]):
        v = {}
        for pol in ("cacheroute", "cacheroute_affinity"):
            h = g[g.pol == pol]
            v[pol] = h.ttft_ms.sum() / ((h.ts.max() - h.ts.min()) / 30) / 1000
        lines.append(f"  {cfg:24s} seed {seed}: {v['cacheroute_affinity'] - v['cacheroute']:+9.1f}")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(a.out, "fit.txt"), "w").write(txt + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
