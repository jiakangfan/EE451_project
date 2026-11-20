"""T8: E0-E4 result tables (Markdown + CSV) and the mechanical branch classification (lean: no bootstrap)."""
from __future__ import annotations

import json
import math
import os
import re

import numpy as np
import pandas as pd

from analysis.pipeline import Result, mean_std

POLICY_ORDER = ["rr", "ll", "cache", "sglang", "sglang_tuned", "dynamo", "ours", "cacheroute",
                "cacheroute_affinity", "ours_replicate", "ours_full", "kvrouting"]
POLICY_NAME = {
    "rr": "P1 Round robin", "ll": "P2 Least load", "cache": "P3 Cache only",
    "sglang": "P4 SGLang-style（重实现，默认）", "sglang_tuned": "P4 SGLang-style（重实现，调小阈值）",
    "dynamo": "P5 Dynamo-style（重实现）", "ours": "P6 Ours-v0", "cacheroute": "P7 CacheRoute（重实现）",
    "cacheroute_affinity": "P8 CacheRoute-affinity（重实现）", "ours_replicate": "P9 Ours-replicate", "ours_full": "Ours-full（P6 选卡 + P9 复制）",
    "kvrouting": "P10 KVRouting（重实现）",
}
SYNTH_BANNER = "> **SYNTHETIC TEST DATA — 测试数据，不得出现在任何报告中。**"
DASH = "—"


def porder(pols):
    return sorted(pols, key=lambda p: (POLICY_ORDER.index(p) if p in POLICY_ORDER else 99, p))


# ----------------------------------------------------------------------------- formatting

def _isnan(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


def fmt(v, kind):
    if _isnan(v):
        return DASH
    v = float(v)
    if math.isinf(v):
        return "∞" if v > 0 else "−∞"
    if kind == "ms":
        return f"{v:.0f}" if abs(v) >= 100 else f"{v:.1f}"
    if kind in ("pct", "count"):
        return f"{v:.1f}"
    if kind in ("imb", "qps"):
        return f"{v:.2f}"
    if kind == "frac":
        return f"{100 * v:.1f}%"
    return f"{v:.3g}"


def cell(mean, std, kind):
    if _isnan(mean):
        return DASH
    s = fmt(mean, kind)
    if not _isnan(std) and not math.isinf(float(mean)):
        s += f" ± {fmt(std, kind)}"
    return s


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


# ----------------------------------------------------------------------------- lookups

class View:
    def __init__(self, res: Result, opts):
        self.res = res
        self.opts = opts
        self.S = {(r["config"], r["policy"]): r for r in res.summary.to_dict("records")}
        self.SW = res.sweeps.to_dict("records")
        self.entries = {e["name"]: e for e in res.cfg["configs"]}
        self.slo = float(opts.slo_ms if opts.slo_ms is not None else res.cfg.get("slo_ms", 2000))

    def s(self, cname, pol, metric, kind):
        r = self.S.get((cname, pol))
        if not r:
            return DASH
        return cell(r.get(f"{metric}_mean"), r.get(f"{metric}_std"), kind)

    def val(self, cname, pol, metric):
        r = self.S.get((cname, pol))
        return None if not r else r.get(f"{metric}_mean")

    def sweep_row(self, cname, pol):
        for r in self.SW:
            if r["policy"] == pol and cname in r["configs"].split(","):
                return r
        return None

    def qps_cell(self, cname, pol):
        r = self.sweep_row(cname, pol)
        if not r or r["bound"] == "unknown" or _isnan(r["max_qps_x"]):
            return DASH
        x, rps = r["max_qps_x"], r["max_qps_rps"]
        if r.get("rate_unit") == "rps":
            core = f"{x:.2f}"
        else:
            core = f"{fmt(rps, 'qps')} ({x:g}×)" if not _isnan(rps) else f"{x:g}×"
        pre = {"eq": "", "ge": "≥ ", "lt": "< "}[r["bound"]]
        suf = ("†" if r["non_monotonic"] else "") + ("~" if not r["unanimous"] else "") + \
              ("‡" if r["incomplete"] else "")
        return pre + core + suf

    def runs_of(self, cname, pol, valid=True):
        return [r for r in self.res.runs if r.config == cname and r.policy == pol and (r.valid or not valid)]

    def sweep_groups(self):
        """[(sweep_id, [entries sorted by rate])]"""
        g = {}
        for r in self.SW:
            g.setdefault(r["sweep"], r["configs"].split(","))
        return [(k, [self.entries[n] for n in v]) for k, v in sorted(g.items())]

    def at_rate(self, entries, rate):
        """Config of a sweep group at the table rate (exact, else the nearest) -> (entry, exact?)."""
        if not entries:
            return None, False
        best = min(entries, key=lambda e: abs(float(e.get("rate", 0)) - rate))
        return best, abs(float(best.get("rate", 0)) - rate) < 1e-9


# ----------------------------------------------------------------------------- paired deltas / labels

def paired_delta(view: View, cname, base_pol, new_pol):
    """Delta_s = 100 (P99_base,s - P99_new,s) / P99_base,s over seeds where both runs are valid."""
    b = {r.seed: r.metrics.get("p99_ttft_ms") for r in view.runs_of(cname, base_pol)}
    n = {r.seed: r.metrics.get("p99_ttft_ms") for r in view.runs_of(cname, new_pol)}
    d = deltas_from_pairs(b, n)
    bm, nm = view.val(cname, base_pol, "p99_ttft_ms"), view.val(cname, new_pol, "p99_ttft_ms")
    dom = (100.0 * (bm - nm) / bm) if (bm and nm and math.isfinite(bm) and math.isfinite(nm)) else math.nan
    d["delta_of_means"] = dom
    return d


def deltas_from_pairs(base: dict, new: dict) -> dict:
    """{seed: P99} x2 -> per-seed Delta_s = 100 (base - new) / base, mean, sample std; inf seeds skipped."""
    ds, inf_seeds = [], []
    for s in sorted(set(base) & set(new)):
        x, y = base[s], new[s]
        if x is None or y is None or math.isinf(x) or math.isinf(y) or x <= 0:
            inf_seeds.append(s)
            continue
        ds.append(100.0 * (x - y) / x)
    mu, sd = mean_std(ds)
    return {"deltas": ds, "mean": mu, "std": sd, "n": len(ds), "inf_seeds": inf_seeds, "delta_of_means": math.nan}


def label(d, noise_floor, degenerate=False):
    """pos / neg / noise per plan 06 T8. >= 2 paired seeds: sigma = sample std across seeds.
    1 seed (lean scope, no bootstrap): sigma = noise_floor (default 10 %, the T6 estimate of the std of a
    P99 difference between two independent runs); the label is provisional."""
    if degenerate:
        return "degenerate", math.nan
    if d["n"] == 0:
        return "missing", math.nan
    sig = d["std"] if d["n"] >= 2 else noise_floor
    if d["mean"] > sig:
        return "pos", sig
    if d["mean"] < -sig:
        return "neg", sig
    return "noise", sig


def e2_branch_for_s(cells: dict) -> str:
    """cells: {prefix_len: (label, mean, sigma)} -> 'A' | 'B' | 'C' | 'unclassified'."""
    if not cells or any(c[0] in ("degenerate", "missing") for c in cells.values()):
        return "unclassified"
    labs = [c[0] for c in cells.values()]
    is_a = False
    if 512 in cells and 8192 in cells:
        l5, m5, s5 = cells[512]
        l8, m8, s8 = cells[8192]
        is_a = l5 == "pos" and l8 in ("noise", "neg") and (m5 - m8) > math.sqrt(s5 ** 2 + s8 ** 2)
    if is_a:
        return "A"
    if len(labs) >= 2 and all(x == "pos" for x in labs):
        return "B"
    n_noise = sum(x == "noise" for x in labs)
    if n_noise >= 2 or (len(labs) < 2 and n_noise == len(labs) and labs):
        return "C"
    return "unclassified"


def e3_branch(lab, qps7, qps9, unan7, unan9) -> str:
    qps_better = qps7 is not None and qps9 is not None and not _isnan(qps7) and not _isnan(qps9) and qps9 > qps7
    if lab == "pos" or (qps_better and unan7 and unan9):
        return "A"
    if lab == "neg" and not qps_better:
        return "C"
    return "B"


def e4_branch(mapes: list) -> str:
    mapes = [m for m in mapes if not _isnan(m)]
    if not mapes:
        return "unclassified"
    if all(m < 15 for m in mapes):
        return "A"
    if mapes[0] > 30:
        return "C"
    if mapes[0] < 15 and mapes[-1] >= 15:
        return "B"
    return "unclassified"


# ----------------------------------------------------------------------------- notes

def notes(view: View, cnames, extra=()):
    res = view.res
    rs = [r for r in res.runs if r.config in cnames]
    seeds = {}
    for r in rs:
        if r.valid:
            seeds.setdefault((r.config, r.policy), 0)
            seeds[(r.config, r.policy)] += 1
    nseeds = sorted(set(seeds.values())) or [0]
    commits = sorted({str((r.meta or {}).get("git_commit")) for r in rs if r.meta and r.meta.get("git_commit")})
    tails = sorted({int(r.metrics.get("n_tail")) for r in rs if r.metrics.get("n_tail") is not None})
    nw = sorted({int(r.cfg.get("n_workers", 3)) for r in rs}) or [res.cfg.get("n_workers")]
    lines = [
        f"- SLO = {view.slo:g} ms；warm-up = 前 {100 * float(res.cfg.get('warmup_frac', 0.1)):g}% 请求"
        "（含 P7–P9 的配置取 10% 与第一个控制周期中较长者，所有策略相同）；失败请求按 TTFT = ∞ 计入分位数。",
        f"- worker 数：{', '.join(map(str, nw))}" + ("　**（2 卡回退）**" if 2 in nw else ""),
        f"- 每格有效 seed 数：{', '.join(map(str, nseeds))}" + ("（单 seed：只写均值，无 ±）" if nseeds == [1] else
                                                         "（均值 ± 样本标准差）"),
        f"- 无效 run：{sum(1 for r in rs if r.status == 'ok' and not r.valid)}；缺失 run："
        f"{sum(1 for r in rs if r.status == 'missing')}（明细见 analysis/<EXP>/sanity.md）",
        f"- P99 之上的样本数 n_tail：{', '.join(map(str, tails)) or DASH}（P99 抽样噪声大，见 P95 列 / CSV）",
        f"- git commit：{', '.join(c[:10] for c in commits) or DASH}；原始数据：results/{res.exp}/",
        "- 最大 QPS：不插值；† = 非单调扫描（取此前全部达标的最高档），~ = seed 意见不一致，‡ = 中间缺档；"
        "≥ 为下界、< 为最低档也不达标。",
    ]
    return lines + list(extra)


def write(out_dir, name, md, df, synthetic):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{name}.md"), "w") as f:
        if synthetic:
            f.write(SYNTH_BANNER + "\n\n")
        f.write(md.rstrip() + "\n")
    if synthetic:
        df = df.copy()
        df.insert(0, "SYNTHETIC_TEST_DATA", True)
    df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)


LONG_METRICS = ["p99_ttft_ms", "p95_ttft_ms", "p90_ttft_ms", "p50_ttft_ms", "mean_ttft_ok_ms", "n_failed_post",
                "slo_viol_rate", "kv_hit_pct", "kv_hit_ceiling_pct", "kv_hit_prefix_pct", "imbalance",
                "imbalance_uncached_tok", "imbalance_req_count", "imbalance_router_belief", "cold_count",
                "cold_zero_count", "cold_first_touch", "cold_new_placement", "cold_concurrent_miss",
                "cold_evict_miss", "cold_work_ms", "cold_ttft_sum_ms", "repl_planned", "repl_observed", "max_k",
                "mape_pct", "p90_abs_err_ms", "noise_frac_pct", "mape_router_pct", "p90_abs_err_router_ms",
                "decision_ms_mean", "decision_ms_p99", "rate_rps"]


def long_rows(view: View, cname, pols, extra=None):
    rows = []
    for p in pols:
        r = view.S.get((cname, p))
        if not r:
            continue
        row = {"config": cname, "policy": p, "n_seeds_valid": r["n_seeds_valid"], "seeds": r["seeds"]}
        for m in LONG_METRICS:
            row[f"{m}_mean"] = r.get(f"{m}_mean")
            row[f"{m}_std"] = r.get(f"{m}_std")
            row[f"{m}_n"] = r.get(f"{m}_n")
        sw = view.sweep_row(cname, p)
        if sw:
            for k in ("max_qps_x", "max_qps_rps", "bound", "non_monotonic", "unanimous", "incomplete",
                      "max_pass_rate_x", "interval_lo_x", "interval_hi_x"):
                row[k] = sw[k]
        if extra:
            row.update(extra.get(p, {}))
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- tables

def table_e1(view, out, synth):
    md, csvrows, info = [f"# E1 基础与 SOTA 对比（表格档 = {view.opts.table_rate:g}×）\n"], [], []
    for sid, entries in view.sweep_groups():
        e, exact = view.at_rate(entries, view.opts.table_rate)
        cname = e["name"]
        pols = porder({p for (c, p) in view.S if c == cname})
        hdr = ["策略", "P99 TTFT (ms)", "P50 TTFT (ms)", "最大 QPS @ SLO", "KV hit (%)", "不均衡度"]
        rows = []
        done_p4 = False
        for p in pols:
            if p in ("sglang", "sglang_tuned"):
                if done_p4:
                    continue
                done_p4 = True
                pp = [x for x in ("sglang", "sglang_tuned") if x in pols]
                j = lambda m, k: " / ".join(view.s(cname, x, m, k) for x in pp)  # noqa: E731
                rows.append(["P4 SGLang-style（重实现；默认 / 调小阈值）" if len(pp) == 2 else POLICY_NAME[pp[0]],
                             j("p99_ttft_ms", "ms"), j("p50_ttft_ms", "ms"),
                             " / ".join(view.qps_cell(cname, x) for x in pp), j("kv_hit_pct", "pct"),
                             j("imbalance", "imb")])
                continue
            rows.append([POLICY_NAME.get(p, p), view.s(cname, p, "p99_ttft_ms", "ms"),
                         view.s(cname, p, "p50_ttft_ms", "ms"), view.qps_cell(cname, p),
                         view.s(cname, p, "kv_hit_pct", "pct"), view.s(cname, p, "imbalance", "imb")])
        md.append(f"## 扫描组 {sid}：表格配置 `{cname}`" + ("" if exact else "（无精确匹配的档位，取最近档）") + "\n")
        md.append(md_table(hdr, rows) + "\n")
        md.append("\n".join(notes(view, [x["name"] for x in entries])) + "\n")
        csvrows += long_rows(view, cname, pols)
        info.append((sid, entries, cname))
    write(out, view.res.exp_label, "\n".join(md), pd.DataFrame(csvrows), synth)
    return info


def e2_rows(view):
    """Groups E2 configs into sub-tables; returns {subkey: [(entry, delta, maxk)]}."""
    entries = list(view.entries.values())
    rates = {float(e.get("rate", 0)) for e in entries}
    if len(rates) > 1:
        entries = [e for e in entries if abs(float(e.get("rate", 0)) - view.opts.table_rate) < 1e-9] or entries
    excl = {"name", "num_req", "prefix_len", "zipf_s", "num_docs", "rate"}

    def keyf(e, ex):
        return json.dumps({k: v for k, v in e.items() if k not in ex}, sort_keys=True, default=str)
    sub = {}
    for e in entries:
        sub.setdefault(keyf(e, excl), []).append(e)
    if any(len({(x.get("prefix_len"), x.get("zipf_s")) for x in v}) < len(v) for v in sub.values()):
        excl = excl - {"num_docs"}
        sub = {}
        for e in entries:
            sub.setdefault(keyf(e, excl), []).append(e)
    # human-readable sub-table titles: only the fields that differ between sub-tables
    dicts = {k: json.loads(k) for k in sub}
    diff = sorted({f for d in dicts.values() for f in d if len({json.dumps(x.get(f), default=str)
                                                                for x in dicts.values()}) > 1})
    titles = {k: ("全部配置" if not diff else ", ".join(f"{f} = {dicts[k].get(f)}" for f in diff)) for k in sub}
    out = {}
    for k0, es in sub.items():
        k = titles[k0]
        es = sorted(es, key=lambda e: (_plen(e.get("prefix_len")), float(e.get("zipf_s", 0))))
        lst = []
        for e in es:
            d = paired_delta(view, e["name"], "cacheroute_affinity", "cacheroute")
            mk = view.val(e["name"], "cacheroute", "max_k")
            lst.append((e, d, mk))
        out[k] = lst
    return out


def _plen(v):
    return v if isinstance(v, (int, float)) else 10 ** 9


def _plen_label(v):
    if isinstance(v, int):
        return f"{v // 1024}K" if v >= 1024 and v % 1024 == 0 else str(v)
    return str(v)


def table_e2(view, out, synth):
    groups = e2_rows(view)
    md = ["# E2 检验 H1（Δ = P7 相对 P8 的 P99 改善，正数表示复制有帮助）\n"]
    csvrows = []
    branch_inputs = {}
    for k, lst in groups.items():
        md.append(f"## 子表：{k}\n")
        hdr = ["前缀长度", "Zipf s", "P8 affinity P99 (ms)", "P7 CacheRoute P99 (ms)", "Δ (%)", "冷启动次数",
               "冷启动总时间 (ms)"]
        rows = []
        for e, d, mk in lst:
            c = e["name"]
            dcell = cell(d["mean"], d["std"], "pct") + (" k=1" if mk == 1 else "")
            rows.append([_plen_label(e.get("prefix_len")), e.get("zipf_s"),
                         view.s(c, "cacheroute_affinity", "p99_ttft_ms", "ms"),
                         view.s(c, "cacheroute", "p99_ttft_ms", "ms"), dcell,
                         view.s(c, "cacheroute", "cold_count", "count"),
                         view.s(c, "cacheroute", "cold_work_ms", "ms")])
            lab, sig = label(d, view.opts.noise_floor_pct, degenerate=(mk == 1))
            branch_inputs.setdefault(k, {}).setdefault(e.get("zipf_s"), {})[e.get("prefix_len")] = \
                (lab, d["mean"], sig, d, mk, c)
            row = {"subtable": k, "config": c, "prefix_len": e.get("prefix_len"), "zipf_s": e.get("zipf_s"),
                   "delta_mean_pct": d["mean"], "delta_std_pct": d["std"], "delta_n": d["n"],
                   "delta_per_seed": json.dumps([round(x, 4) for x in d["deltas"]]),
                   "delta_of_means_pct": d["delta_of_means"], "inf_seeds": json.dumps(d["inf_seeds"]),
                   "label": lab, "max_k_p7": mk}
            for p, tag in (("cacheroute", "p7"), ("cacheroute_affinity", "p8")):
                for mtr in ("p99_ttft_ms", "p95_ttft_ms", "p50_ttft_ms", "kv_hit_pct", "cold_count", "cold_work_ms",
                            "cold_first_touch", "cold_new_placement", "cold_concurrent_miss", "cold_evict_miss",
                            "repl_planned"):
                    row[f"{tag}_{mtr}_mean"] = view.val(c, p, mtr)
            for mtr in ("cold_count", "cold_work_ms"):
                a, b = row[f"p7_{mtr}_mean"], row[f"p8_{mtr}_mean"]
                row[f"diff_p7_minus_p8_{mtr}"] = (a - b) if a is not None and b is not None else None
            csvrows.append(row)
        md.append(md_table(hdr, rows) + "\n")
        md.append("\n".join(notes(view, [e["name"] for e, _, _ in lst], [
            "- 冷启动两列填 P7 的值（复制的代价在 P7 身上）；P8 的值与差值见 CSV。冷启动 = cached_tokens < 0.5 × 前缀长度。",
            "- Δ 按 seed 配对后取均值 ± 标准差；`k=1` 表示 P7 从未复制（与 P8 等价）。"])) + "\n")
    text, stmt = e2_branches(view, branch_inputs)
    md.append("\n## 分支判定（机械归类，需团队确认）\n\n" + text)
    write(out, view.res.exp_label, "\n".join(md), pd.DataFrame(csvrows), synth)
    return text


def e2_branches(view, branch_inputs):
    lines = ["**这只是按团队判据做的机械归类，E2 落在哪个分支仍需团队确认（约定 §6.7）。**", ""]
    nf = view.opts.noise_floor_pct
    lines.append(f"标签规则：≥ 2 个配对 seed 时 σ = 跨 seed 标准差；只有 1 个 seed 时 σ 取噪声下限 {nf:g}%"
                 "（精简版不做 bootstrap；T6 估计两次独立运行的 P99 差的标准差约 9%），标为“单 seed，暂定”。"
                 "pos：Δ > σ；neg：Δ < −σ；否则 noise；P7 从未复制（max_k = 1）为 degenerate。")
    overall = []
    for sk, by_s in branch_inputs.items():
        res_s = {}
        tbl = []
        for s in sorted(by_s, key=lambda v: float(v)):
            cells = {L: (v[0], v[1], v[2]) for L, v in by_s[s].items() if isinstance(L, int)}
            b = e2_branch_for_s(cells)
            res_s[s] = b
            for L, v in sorted(by_s[s].items(), key=lambda kv: _plen(kv[0])):
                lab, mu, sig, d, mk, c = v
                tbl.append([s, _plen_label(L), view.s(c, "cacheroute_affinity", "p99_ttft_ms", "ms"),
                            view.s(c, "cacheroute", "p99_ttft_ms", "ms"), cell(d["mean"], d["std"], "pct"),
                            fmt(sig, "pct"), lab + ("（单 seed，暂定）" if d["n"] == 1 else ""),
                            DASH if _isnan(mk) else int(mk), d["n"]])
            if 512 in cells and 8192 in cells:
                m5, s5 = cells[512][1], cells[512][2]
                m8, s8 = cells[8192][1], cells[8192][2]
                if not (_isnan(m5) or _isnan(m8)):
                    lines.append(f"- s = {s}：Δ(512) − Δ(8K) = {m5 - m8:.1f} 个百分点，噪声尺度 "
                                 f"sqrt(σ512² + σ8K²) = {math.sqrt(s5 ** 2 + s8 ** 2):.1f}")
        vals = set(res_s.values())
        if len(vals) == 1:
            concl = f"分支 {vals.pop()}"
        else:
            concl = "分歧：" + "，".join(f"s = {s} → {b}" for s, b in res_s.items())
        overall.append(concl)
        lines.append("")
        lines.append(f"**结论（子表 {sk}）：{concl}**")
        lines.append("")
        lines.append(md_table(["Zipf s", "前缀", "P8 P99", "P7 P99", "Δ (%)", "σ", "标签", "max_k", "配对 seed"], tbl))
    lines.append("")
    lines.append("分支含义：A = H1 成立（Δ 随前缀变长而下降，8K 时 ≤ 0）；B = 复制一直有用（各长度 Δ 都显著为正）；"
                 "C = 被噪声淹没（至少两个格子是 noise）；unclassified = 其余情况（含 degenerate），交人判断。")
    return "\n".join(lines) + "\n", overall


def table_e3(view, out, synth):
    md_main, md_ctrl = [], []
    csv_main, csv_ctrl = [], []
    branch_lines = ["**这只是按团队判据做的机械归类，需团队确认。** 参考档 = "
                    f"{view.opts.table_rate:g}×，其余档不参与判定。δ = 100 · (P99_P7 − P99_P9) / P99_P7，正 = P9 更好。", ""]
    for sid, entries in view.sweep_groups():
        pl = entries[0].get("prefix_len")
        is_ctrl = pl == 512
        e, exact = view.at_rate(entries, view.opts.table_rate)
        c = e["name"]
        pols = porder({p for (cc, p) in view.S if cc == c})
        hdr = ["策略", "P99 TTFT (ms)", "最大 QPS @ SLO", "KV hit (%)", "复制次数", "冷启动总时间 (ms)"]
        rows = []
        for p in pols:
            if p in ("cacheroute", "cacheroute_affinity", "ours_replicate"):
                rep = view.s(c, p, "repl_planned", "count")
            else:
                rep = view.s(c, p, "repl_observed", "count")
                rep = rep + " (obs)" if rep != DASH else rep
            rows.append([POLICY_NAME.get(p, p), view.s(c, p, "p99_ttft_ms", "ms"), view.qps_cell(c, p),
                         view.s(c, p, "kv_hit_pct", "pct"), rep, view.s(c, p, "cold_work_ms", "ms")])
        title = f"## 扫描组 {sid}（prefix_len = {pl}）：表格配置 `{c}`" + ("" if exact else "（取最近档）") + "\n"
        nts = notes(view, [x["name"] for x in entries], [
            "- 复制次数：P7–P9 为 control 行里计划新增的副本数（warm-up 后）；其他策略为观测口径 (obs)："
            "某 key 的 worker 集合被扩大的次数。P95 等辅助列见 CSV。"])
        block = [title, md_table(hdr, rows) + "\n", "\n".join(nts) + "\n"]
        (md_ctrl if is_ctrl else md_main).extend(block)
        (csv_ctrl if is_ctrl else csv_main).extend(long_rows(view, c, pols))
        # branch
        d = paired_delta(view, c, "cacheroute", "ours_replicate")
        lab, sig = label(d, view.opts.noise_floor_pct)
        s7, s9 = view.sweep_row(c, "cacheroute"), view.sweep_row(c, "ours_replicate")
        q7 = s7["max_qps_x"] if s7 else None
        q9 = s9["max_qps_x"] if s9 else None
        b = e3_branch(lab, q7, q9, bool(s7 and s7["unanimous"]), bool(s9 and s9["unanimous"])) \
            if lab != "missing" else "unclassified"
        tag = "对照组（全 512）" if is_ctrl else "主实验"
        branch_lines.append(f"**{tag} `{c}`：分支 {b}**" + ("" if lab != "missing" else "（缺 P7 或 P9 的有效配对数据）"))
        branch_lines.append(f"- P7 P99 = {view.s(c, 'cacheroute', 'p99_ttft_ms', 'ms')} ms，P9 P99 = "
                            f"{view.s(c, 'ours_replicate', 'p99_ttft_ms', 'ms')} ms；δ = {cell(d['mean'], d['std'], 'pct')}%"
                            f"（配对 seed {d['n']}，σ = {fmt(sig, 'pct')}，标签 {lab}"
                            + ("，单 seed 暂定" if d["n"] == 1 else "") + "）")
        branch_lines.append(f"- 最大 QPS：P7 = {view.qps_cell(c, 'cacheroute')}，P9 = {view.qps_cell(c, 'ours_replicate')}")
        if b == "B" or is_ctrl:
            branch_lines.append(f"- 决策差异：decision_diff_frac = {fmt(view.val(c, 'ours_replicate', 'decision_diff_frac'), 'frac')}，"
                                f"declined_frac = {fmt(view.val(c, 'ours_replicate', 'declined_frac'), 'frac')}，"
                                f"p9_reject_frac = {fmt(view.val(c, 'ours_replicate', 'p9_reject_frac'), 'frac')}；"
                                f"P7 max_k = {fmt(view.val(c, 'cacheroute', 'max_k'), 'count')}")
        if is_ctrl and lab not in ("noise", "missing"):
            branch_lines.append("- **提示**：对照组预期 P7 与 P9 趋同（标签 noise），实际不符。")
        branch_lines.append("")
    branch_lines.append("分支含义：A = P9 优于 P7（δ 为 pos，或最大 QPS 更高且两边全票）；C = P9 比 P7 差（δ 为 neg 且最大 QPS 不占优）；"
                        "B = 差距在方差内（附 P9 的决策差异比例）。")
    btxt = "\n".join(branch_lines) + "\n"
    head = f"# E3 检验 H2（表格档 = {view.opts.table_rate:g}×）\n"
    write(out, view.res.exp_label, head + "\n".join(md_main) + "\n## 分支判定\n\n" + btxt, pd.DataFrame(csv_main), synth)
    if md_ctrl:
        write(out, view.res.exp_label + "_ctrl512", "# E3 对照组（所有前缀均为 512）\n" + "\n".join(md_ctrl),
              pd.DataFrame(csv_ctrl), synth)
    return btxt


E4_SUPP = ["mape_pct", "p90_abs_err_ms", "noise_frac_pct", "wmape_pct", "bias_ms", "med_signed_err_ms",
           "mape_idle_pct", "mape_busy_pct", "mape_hot_pct", "mape_cold_pct", "belief_mismatch_pct",
           "mape_oracle_cache_pct", "tie_frac_pct", "offset_idle_ms", "mape_router_pct", "p90_abs_err_router_ms",
           "noise_frac_router_pct", "fwd_overhead_med_ms", "n_err"]


def table_e4(view, out, synth, policy="ours"):
    md = [f"# E4 cost model 准确度（E1 中 `{policy}` 的日志）\n"]
    supp_md, csvrows, supprows, bypol = [], [], [], []
    blines = ["**机械归类，需团队确认。** A = 各档 MAPE 均 < 15%；C = 最低档 > 30%；B = 最低档 < 15% 且最高档 ≥ 15%。", ""]
    for sid, entries in view.sweep_groups():
        hdr = ["RATE（× 总 q_cap）", "MAPE (%)", "P90 绝对误差 (ms)", "噪声决策占比 (%)"]
        rows, mapes, first_bad = [], [], None
        for e in entries:
            c = e["name"]
            p99 = view.val(c, policy, "p99_ttft_ms")
            over = " 过载档" if p99 is not None and not _isnan(p99) and p99 > 3 * view.slo else ""
            rows.append([f"{float(e.get('rate', 0)):g}{over}", view.s(c, policy, "mape_pct", "pct"),
                         view.s(c, policy, "p90_abs_err_ms", "ms"), view.s(c, policy, "noise_frac_pct", "pct")])
            mp = view.val(c, policy, "mape_pct")
            mapes.append(mp)
            if first_bad is None and mp is not None and not _isnan(mp) and mp >= 15:
                first_bad = e.get("rate")
            r = {"sweep": sid, "config": c, "rate": e.get("rate"), "policy": policy}
            for m in E4_SUPP:
                r[f"{m}_mean"] = view.val(c, policy, m)
                rr = view.S.get((c, policy))
                r[f"{m}_std"] = rr.get(f"{m}_std") if rr else None
            supprows.append(r)
            csvrows.append({k: r[k] for k in ("sweep", "config", "rate", "policy", "mape_pct_mean", "mape_pct_std",
                                              "p90_abs_err_ms_mean", "p90_abs_err_ms_std", "noise_frac_pct_mean",
                                              "noise_frac_pct_std")})
            for p in porder({p for (cc, p) in view.S if cc == c}):
                if p == policy:
                    continue
                rb = {"sweep": sid, "config": c, "rate": e.get("rate"), "policy": p}
                for m in E4_SUPP:
                    rb[f"{m}_mean"] = view.val(c, p, m)
                bypol.append(rb)
        md.append(f"## 扫描组 {sid}\n")
        md.append(md_table(hdr, rows) + "\n")
        md.append("\n".join(notes(view, [x["name"] for x in entries], [
            "- 预测为 router 侧 est[worker]，实测为客户端 TTFT（含 router 转发开销）；误差只在被选中的 worker 上测得，存在选择偏差"
            "（对照见 E4_supp_by_policy）。噪声决策占比按团队定义（两个最好 worker 的估计差 < 同一 run 的 P90 绝对误差），是偏高的上界。",
            "- 有 `type=\"done\"` 行时，E4_supp 另给 est 对 router 侧 TTFT（ttft_router_ms）的误差。"])) + "\n")
        b = e4_branch(mapes)
        blines.append(f"- 扫描组 {sid}：**分支 {b}**；各档 MAPE = "
                      + ", ".join(fmt(m, "pct") for m in mapes)
                      + f"；MAPE 首次 ≥ 15% 的档位：{first_bad if first_bad is not None else DASH}")
        shdr = ["RATE"] + E4_SUPP
        supp_md.append(md_table(shdr, [[f"{float(e.get('rate', 0)):g}"] + [
            view.s(e["name"], policy, m, "pct" if m.endswith("pct") else "ms") for m in E4_SUPP] for e in entries]))
    md.append("## 分支判定\n\n" + "\n".join(blines) + "\n")
    write(out, view.res.exp_label_e4, "\n".join(md), pd.DataFrame(csvrows), synth)
    write(out, view.res.exp_label_e4 + "_supp", "# E4 附表（全部附加列）\n\n" + "\n\n".join(supp_md),
          pd.DataFrame(supprows), synth)
    write(out, view.res.exp_label_e4 + "_supp_by_policy",
          "# E4 选择偏差对照（其他策略的同口径数值；rr 下缓存更冷，状态分布不同）\n\n"
          + md_table(["config", "rate", "policy", "MAPE (%)", "P90 abs err (ms)", "noise (%)"],
                     [[r["config"], r["rate"], r["policy"], fmt(r["mape_pct_mean"], "pct"),
                       fmt(r["p90_abs_err_ms_mean"], "ms"), fmt(r["noise_frac_pct_mean"], "pct")] for r in bypol]),
          pd.DataFrame(bypol), synth)
    return "\n".join(blines) + "\n"


def table_e0(view, out, synth):
    """E0: capacity rows from calibration; one q_cap row per single-worker sweep group (plan rows are the
    8K and 512 ones; 2K / 16K and the optional 'qcapfull' definition are listed too); MAPE row from the
    8K group's levels with rate <= q_cap."""
    cal = view.res.cfg.get("calibration") or {}
    cap = cal.get("kv_capacity_tokens")
    qc = cal.get("q_cap") or {}
    rows = [["每卡 KV 容量 (token)", DASH if not cap else f"{int(cap)}", "vLLM 启动日志（calibration.kv_capacity_tokens）"],
            ["每卡可放 8K 文档数", DASH if not cap else f"{int(cap) // 8448}", "容量 / 8448"]]
    warns, mape_runs, csvx = [], [], []
    groups = [(sid, es) for sid, es in view.sweep_groups() if int(es[0].get("n_workers", 1)) == 1]
    groups.sort(key=lambda g: (-1 if g[1][0].get("prefix_len") == 8192 else 0, _plen(g[1][0].get("prefix_len")),
                               g[1][0]["name"]))
    seen_main = set()
    for sid, entries in groups:
        L = entries[0].get("prefix_len")
        tag = entries[0]["name"].split("_len")[0]
        names = [x["name"] for x in entries]
        pols = sorted({p for (c, p) in view.S if c in names})
        cell_ = DASH
        if pols:
            cell_ = view.qps_cell(entries[0]["name"], pols[0])
            sw = view.sweep_row(entries[0]["name"], pols[0])
            qy = qc.get(L, qc.get(str(L))) if isinstance(L, int) else None
            first = L not in seen_main
            seen_main.add(L)
            if first and sw and qy and not _isnan(sw["max_qps_rps"]) and sw["max_qps_rps"] and \
                    abs(sw["max_qps_rps"] - float(qy)) / float(qy) > 0.05:
                warns.append(f"- 警告：{L} 前缀扫描得到的 q_cap ({sw['max_qps_rps']:.2f}) 与 YAML 回填值 {qy} 不一致")
            if L == 8192 and first:
                for x in entries:
                    for p in pols:
                        for r in view.runs_of(x["name"], p):
                            if (not qy or r.metrics.get("rate_rps", 0) <= float(qy) + 1e-9) \
                                    and r.metrics.get("mape_pct") is not None:
                                mape_runs.append((x.get("rate"), r.metrics["mape_pct"]))
                                csvx.append({"param": f"mape_pct@rate={x.get('rate')}", "value": r.metrics["mape_pct"],
                                             "source": x["name"]})
        rows.append([f"q_cap，{_plen_label(L)} 前缀 (req/s)" + ("" if tag == "qcap" else f"（{tag}）"), cell_,
                     f"单卡 RATE 扫描（{tag}_len{_plen_label(L).lower()}_*）"])
    mp = float(np.mean([m for _, m in mape_runs])) if mape_runs else math.nan
    rows.append(["并发下 prefill_ms MAPE (%)", fmt(mp, "pct"), "单卡 RATE 扫描（8K、rate ≤ q_cap 的各档合并）"])
    md = "# E0 标定\n\n" + md_table(["参数", "值", "来源"], rows) + "\n\n" + "\n".join(
        notes(view, list(view.entries), warns + ["- q_cap = 单卡 P99 ≤ SLO 的最高档（T5 的最大可持续 QPS 函数）。"])) + "\n"
    df = pd.DataFrame(rows + [[c["param"], c["value"], c["source"]] for c in csvx], columns=["param", "value", "source"])
    write(out, view.res.exp_label, md, df, synth)
    return ""


def table_generic(view, out, synth):
    md = [f"# {view.res.exp} 结果（通用表）\n"]
    csvrows = []
    for cname in view.entries:
        pols = porder({p for (c, p) in view.S if c == cname and view.S[(c, p)]["n_seeds"] > view.S[(c, p)]["n_missing"]})
        if not pols:
            continue   # nothing on disk for this config (listed in sanity.md as missing)
        hdr = ["策略", "P99 TTFT (ms)", "P95 TTFT (ms)", "P50 TTFT (ms)", "mean TTFT ok (ms)", "最大 QPS @ SLO",
               "KV hit (%)", "不均衡度", "冷启动次数", "冷启动总时间 (ms)", "MAPE (%)", "有效 seed"]
        rows = [[POLICY_NAME.get(p, p), view.s(cname, p, "p99_ttft_ms", "ms"), view.s(cname, p, "p95_ttft_ms", "ms"),
                 view.s(cname, p, "p50_ttft_ms", "ms"), view.s(cname, p, "mean_ttft_ok_ms", "ms"),
                 view.qps_cell(cname, p), view.s(cname, p, "kv_hit_pct", "pct"), view.s(cname, p, "imbalance", "imb"),
                 view.s(cname, p, "cold_count", "count"), view.s(cname, p, "cold_work_ms", "ms"),
                 view.s(cname, p, "mape_pct", "pct"), view.S[(cname, p)]["n_seeds_valid"]] for p in pols]
        md.append(f"## 配置 `{cname}`\n")
        md.append(md_table(hdr, rows) + "\n")
        md.append("\n".join(notes(view, [cname])) + "\n")
        csvrows += long_rows(view, cname, pols)
    write(out, view.res.exp_label, "\n".join(md), pd.DataFrame(csvrows), synth)
    return ""


def e1_statements(view, info):
    lines = ["**E1 判据（不互斥，逐条报告；机械判断，需团队确认）**", ""]
    for sid, entries, cname in info:
        def p99(p, c=cname):
            v = view.val(c, p, "p99_ttft_ms")
            return None if v is None or _isnan(v) else v
        g36 = [(p99(p), p) for p in ("cache", "sglang", "sglang_tuned", "dynamo", "ours") if p99(p) is not None]
        g12 = [(p99(p), p) for p in ("rr", "ll") if p99(p) is not None]
        if g36 and g12:
            b36, b12 = min(g36), min(g12)
            ratio = b12[0] / b36[0] if b36[0] > 0 else math.inf
            lines.append(f"- 扫描组 {sid}（`{cname}`）：P1/P2 最好者 {b12[1]} = {fmt(b12[0], 'ms')} ms，P3–P6 最好者 "
                         f"{b36[1]} = {fmt(b36[0], 'ms')} ms，比值 {ratio:.2f} → {'> 2，满足' if ratio > 2 else '≤ 2，不满足'}")
        allv = [v for v in (p99(p) for p in POLICY_ORDER) if v is not None and math.isfinite(v)]
        if len(allv) >= 2:
            rng = (max(allv) - min(allv)) / float(np.mean(allv))
            lines.append(f"- 所有策略 P99 极差 / 均值 = {100 * rng:.1f}% → {'< 10%（策略间无区别）' if rng < 0.1 else '≥ 10%'}")
        for other in ("cache", "dynamo"):
            d = paired_delta(view, cname, other, "ours")   # positive = ours lower
            if d["n"]:
                lab, sig = label({**d, "mean": -d["mean"]}, view.opts.noise_floor_pct)
                lines.append(f"- P6 相对 {POLICY_NAME[other]}：P99 高出 {-d['mean']:.1f}%（σ = {fmt(sig, 'pct')}，"
                             f"{'显著高于' if lab == 'pos' else '未显著高于'}{'，单 seed 暂定' if d['n'] == 1 else ''}）")
        top = entries[-1]["name"]
        tv = [(p99(p, top), p) for p in POLICY_ORDER if p99(p, top) is not None]
        if tv:
            best = min(tv)
            lines.append(f"- 最高档 `{top}`：P99 最低的是 {best[1]} → P2 {'是' if best[1] == 'll' else '不是'}最低")
            lines.append(f"- 最高档所有策略都超过 3 × SLO：{'是' if all(v > 3 * view.slo for v, _ in tv) else '否'}")
    return "\n".join(lines) + "\n"


def exp_type(exp: str) -> str:
    """'E2B' -> 'E2' (variants share the table layout); anything else (T1, SMOKE, ...) -> generic."""
    m = re.match(r"^(E[0-4])(?![0-9])", str(exp))
    return m.group(1) if m else "generic"


def write_all(res: Result, opts, out_root, synth) -> str:
    """Writes results/tables/* and returns the branch text for analysis/<EXP>/branches.md."""
    out = os.path.join(out_root, "tables")
    view = View(res, opts)
    exp = exp_type(res.cfg["experiment"])
    btxt = ""
    if exp == "E0":
        btxt = table_e0(view, out, synth)
    elif exp == "E1":
        info = table_e1(view, out, synth)
        btxt = e1_statements(view, info)
        btxt += "\n## E4（由 E1 日志计算）\n\n" + table_e4(view, out, synth, getattr(opts, "e4_policy", "ours"))
    elif exp == "E2":
        btxt = table_e2(view, out, synth)
    elif exp == "E3":
        btxt = table_e3(view, out, synth)
    else:
        btxt = table_generic(view, out, synth)
    return btxt
