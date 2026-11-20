"""Tests for analysis/ (plan 06 T11, lean scope). No GPU, no network.

All data here is SYNTHETIC TEST DATA (tests/fixtures/analysis/, plus variants built in tmp_path).
Expected values are hand-computed constants from plan 06 T11 -- never produced by calling the code under test.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from analysis import analyze, tables  # noqa: E402
from analysis.metrics import max_sustainable, pctl  # noqa: E402
from analysis.pipeline import Opts, run_experiment  # noqa: E402
from analysis.sanity import hit_rate_sim, rr_theory, simulate_lru  # noqa: E402
from analysis._cost import load_model  # noqa: E402
from analysis.align import load_config  # noqa: E402

FIX = os.path.join(ROOT, "tests", "fixtures", "analysis")
FIX_CFG = os.path.join(FIX, "configs", "T1.yaml")
FIX_RES = os.path.join(FIX, "results")
TOL = 1e-4


def approx(x, tol=TOL):
    return pytest.approx(x, abs=tol)


# ----------------------------------------------------------------------------- pure functions

def test_pctl_nearest_rank():
    x = list(range(1, 201))
    assert pctl(x, 0.99) == 198
    assert pctl(x + [math.inf, math.inf], 0.99) == 200
    assert pctl(list(range(1, 198)) + [math.inf] * 3, 0.99) == math.inf
    assert math.isnan(pctl([], 0.5))


@pytest.mark.parametrize("p99, bound, mq, extra", [
    ([500, 900, 2500, 3000], "eq", 2, {}),
    ([500, 2500, 900, 3000], "eq", 1, {"non_monotonic": True, "max_pass_rate": 3}),
    ([2500, 2600, 2700, 2800], "lt", 1, {}),
    ([100, 200, 300, 400], "ge", 4, {}),
    ([500, None, 900, 3000], "eq", 1, {"incomplete": True}),
])
def test_max_sustainable(p99, bound, mq, extra):
    lists = [[v] if v is not None else [] for v in p99]
    r = max_sustainable([1, 2, 3, 4], lists, 2000)
    assert r["bound"] == bound and r["max_qps"] == mq
    for k, v in extra.items():
        assert r[k] == v


def test_max_sustainable_inf_and_votes():
    r = max_sustainable([1, 2], [[500, 600], [1500, math.inf]], 2000)
    assert r["status"] == ["pass", "fail"] and r["bound"] == "eq" and r["max_qps"] == 1
    assert r["unanimous"] is False          # seeds disagree at the first failing rate
    assert max_sustainable([1], [[]], 2000)["bound"] == "unknown"


def test_e2_delta_and_label():
    d = tables.deltas_from_pairs({0: 1000, 1: 1100, 2: 900}, {0: 800, 1: 990, 2: 810})
    assert d["deltas"] == pytest.approx([20, 10, 10])
    assert d["mean"] == approx(13.3333) and d["std"] == approx(5.7735)
    assert tables.label(d, 10)[0] == "pos"
    one = tables.deltas_from_pairs({0: 1000}, {0: 950})          # single seed: sigma = noise floor
    assert tables.label(one, 10) == ("noise", 10)
    assert tables.label(tables.deltas_from_pairs({0: math.inf}, {0: 1}), 10)[0] == "missing"
    assert tables.label(d, 10, degenerate=True)[0] == "degenerate"


def test_branch_rules():
    A = {512: ("pos", 30.0, 5.0), 2048: ("pos", 15.0, 5.0), 8192: ("noise", 1.0, 5.0)}
    B = {512: ("pos", 30.0, 5.0), 2048: ("pos", 25.0, 5.0), 8192: ("pos", 20.0, 5.0)}
    C = {512: ("noise", 3.0, 10.0), 2048: ("noise", 1.0, 10.0), 8192: ("pos", 12.0, 10.0)}
    D = {512: ("pos", 30.0, 5.0), 2048: ("degenerate", math.nan, math.nan), 8192: ("neg", -9.0, 5.0)}
    assert tables.e2_branch_for_s(A) == "A"
    assert tables.e2_branch_for_s(B) == "B"
    assert tables.e2_branch_for_s(C) == "C"
    assert tables.e2_branch_for_s(D) == "unclassified"
    assert tables.e3_branch("pos", 1.0, 1.0, True, True) == "A"
    assert tables.e3_branch("noise", 0.75, 1.0, True, True) == "A"     # higher max QPS, unanimous
    assert tables.e3_branch("noise", 0.75, 1.0, True, False) == "B"
    assert tables.e3_branch("neg", 1.0, 1.0, True, True) == "C"
    assert tables.e4_branch([5, 8, 10, 12]) == "A"
    assert tables.e4_branch([35, 40, 50, 60]) == "C"
    assert tables.e4_branch([10, 12, 16, 25]) == "B"
    assert tables.e4_branch([20, 22, 25, 28]) == "unclassified"


def test_simulate_lru():
    tr = [(d, 512) for d in "ABACAB"]
    assert simulate_lru(tr, 1024, 0) == [0, 0, 512, 0, 512, 0]
    tr = [(d, 512) for d in "ABACB"]
    assert simulate_lru(tr, 1600, 256) == [0, 0, 512, 0, 64]       # B evicted down to 64 tokens


def test_rr_closed_form_matches_simulation():
    rng = np.random.default_rng(7)
    D, M, L, Q, C, R = 30, 20000, 8192, 256, 170000, 3
    p = 1.0 / np.arange(1, D + 1) ** 0.8
    p /= p.sum()
    keys = [f"d{k}" for k in rng.choice(D, size=M, p=p)]
    sims = [0.0, 0.0]
    for w in range(R):
        idx = list(range(w, M, R))
        pred = simulate_lru([(keys[j], L) for j in idx], C, Q)
        post = [(j, c) for j, c in zip(idx, pred) if j >= M // 10]
        sims[0] += sum(c for _, c in post)
        sims[1] += len(post) * (L + Q)
    h_sim = 100 * sims[0] / sims[1]
    h_th = rr_theory(keys, [L] * M, R, C, Q, M // 10)
    assert abs(h_sim - h_th) < 2.0


def test_cost_model_v0_values():
    m = load_model(None)
    assert m(768, 0) == approx(57.5176832)
    assert m(768, 512) == approx(29.3824)


# ----------------------------------------------------------------------------- fixture F1

@pytest.fixture(scope="module")
def f1():
    cfg = load_config(FIX_CFG)
    res = run_experiment(cfg, FIX_RES, Opts(allow_synthetic=True))
    return res


def _run(res, seed=0, policy="rr"):
    return next(r for r in res.runs if r.seed == seed and r.policy == policy)


def test_f1_metrics(f1):
    m = _run(f1).metrics
    expect = {
        "n_warmup": 2, "n_post": 18, "n_failed_post": 0, "p50_ttft_ms": 40, "p99_ttft_ms": 400,
        "p95_ttft_ms": 400, "n_tail": 0, "mean_ttft_ok_ms": 75.5556, "slo_viol_rate": 1 / 18,
        "kv_hit_pct": 55.5556, "kv_hit_ceiling_pct": 66.6667, "kv_hit_prefix_pct": 83.3333,
        "imbalance": 1.045876, "imbalance_uncached_tok": 1.083333, "imbalance_req_count": 1.0,
        "cold_count": 3, "cold_zero_count": 3, "cold_first_touch": 2, "cold_new_placement": 1,
        "cold_concurrent_miss": 0, "cold_evict_miss": 0, "cold_work_ms": 172.5530496,
        "cold_ttft_sum_ms": 600, "repl_observed": 1, "mape_pct": 33.3333, "p90_abs_err_ms": 170,
        "wmape_pct": 53.6765, "bias_ms": -40.5556, "noise_frac_pct": 88.8889, "tie_frac_pct": 83.3333,
        "decision_ms_mean": 0.122222, "decision_ms_p99": 0.5, "rate_rps_measured": 2.0,
        "H_rr_sim": 55.5556, "H_rr_inf": 55.5556, "impossible_hit": 0,
    }
    for k, v in expect.items():
        assert m[k] == approx(v), k
    assert json.loads(m["work_ms_per_worker"]) == pytest.approx([320.7121664, 292.5768832], abs=1e-6)
    r = _run(f1)
    assert r.valid and r.invalid == []
    assert "synthetic_data" in r.warnings


def test_f1_seed_aggregation(f1):
    assert _run(f1, 1).metrics["p99_ttft_ms"] == 600
    row = f1.summary.iloc[0]
    assert row["p99_ttft_ms_mean"] == approx(500) and row["p99_ttft_ms_std"] == approx(141.4214)
    assert row["n_seeds_valid"] == 2
    assert all("seed_p99_spread" in r.warnings for r in f1.runs)       # warning, not invalid
    sw = f1.sweeps.iloc[0]
    assert sw["bound"] == "lt" and sw["max_qps_x"] == 2.0                # P99 500 > SLO 300 at the only rate


# ----------------------------------------------------------------------------- derived negative cases

def _copy_fixture(tmp_path):
    dst = tmp_path / "fx"
    shutil.copytree(FIX, dst)
    return str(dst), str(dst / "configs" / "T1.yaml"), str(dst / "results"), str(dst / "results" / "T1" / "tiny")


def _rewrite(path, fn):
    with open(path) as f:
        lines = f.read().splitlines()
    lines = fn(lines)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _analyse(cfg_path, res_root):
    return run_experiment(load_config(cfg_path), res_root, Opts(allow_synthetic=True))


def test_failed_request_is_inf(tmp_path):
    _, cfg, res, d = _copy_fixture(tmp_path)
    _rewrite(os.path.join(d, "rr_seed0.csv"), lambda L: L[:-1] + ["r19,9.500,A,512,,,,1"])
    r = _run(_analyse(cfg, res))
    assert r.metrics["p99_ttft_ms"] == math.inf and r.metrics["p50_ttft_ms"] == 40
    assert r.metrics["mean_ttft_ok_ms"] == approx(77.6471)
    assert "fail_rate" in r.invalid


def test_missing_jsonl_row(tmp_path):
    _, cfg, res, d = _copy_fixture(tmp_path)
    _rewrite(os.path.join(d, "rr_seed0.jsonl"), lambda L: [x for x in L if '"r05"' not in x])
    r = _run(_analyse(cfg, res))
    assert "csv_only_success" in r.invalid and "decision_count" in r.invalid
    assert len(r.unmatched) == 1 and r.unmatched.iloc[0]["side"] == "csv_only"


def test_extra_jsonl_row(tmp_path):
    _, cfg, res, d = _copy_fixture(tmp_path)
    extra = json.dumps({"type": "decision", "ts": 2000.0, "req_id": "zz", "key": "A", "policy": "rr", "worker": 0,
                        "n": 768, "matched": [0, 0], "est": [1, 1], "in_flight": [0, 0], "pending_ms": [0, 0],
                        "decision_us": 1})
    _rewrite(os.path.join(d, "rr_seed0.jsonl"), lambda L: L + [extra])
    assert "jsonl_only" in _run(_analyse(cfg, res)).invalid


def test_seq_hash_and_workload_mismatch(tmp_path):
    _, cfg, res, d = _copy_fixture(tmp_path)
    for ext in ("csv", "jsonl", "meta.json"):
        shutil.copy(os.path.join(d, f"rr_seed0.{ext}"), os.path.join(d, f"ll_seed0.{ext}"))
    _rewrite(os.path.join(d, "ll_seed0.csv"), lambda L: [x.replace("r10,5.000,B", "r10,5.000,C") for x in L])
    _rewrite(os.path.join(d, "ll_seed0.jsonl"), lambda L: [x.replace('"policy": "rr"', '"policy": "ll"') for x in L])
    _rewrite(cfg, lambda L: [x.replace("policies: [rr]", "policies: [rr, ll]") for x in L])
    out = _analyse(cfg, res)
    # two runs disagree and there is no unique mode -> the whole (config, seed) group is invalid
    assert "seq_hash_mismatch" in _run(out, 0, "ll").invalid
    assert "seq_hash_mismatch" in _run(out, 0, "rr").invalid
    assert _run(out, 1, "rr").valid
    assert any(w.startswith("seq_hash_mismatch") for w in out.group_warnings)


def test_workload_sha_and_group_mismatch(tmp_path):
    _, cfg, res, d = _copy_fixture(tmp_path)
    for ext in ("csv", "jsonl", "meta.json"):
        shutil.copy(os.path.join(d, f"rr_seed0.{ext}"), os.path.join(d, f"ll_seed0.{ext}"))
    _rewrite(os.path.join(d, "ll_seed0.jsonl"), lambda L: [x.replace('"policy": "rr"', '"policy": "ll"') for x in L])
    _rewrite(os.path.join(d, "ll_seed0.meta.json"),
             lambda L: [x.replace('"fixture-seed0"', '"other"').replace('"group": "A"', '"group": "B"') for x in L])
    _rewrite(cfg, lambda L: [x.replace("policies: [rr]", "policies: [rr, ll]") for x in L])
    out = _analyse(cfg, res)
    assert "workload_sha_mismatch" in _run(out, 0, "ll").invalid
    assert all("group_mismatch" in r.invalid for r in out.runs if r.status == "ok")


def test_impossible_hit(tmp_path):
    _, cfg, res, d = _copy_fixture(tmp_path)
    _rewrite(os.path.join(d, "rr_seed0.csv"), lambda L: [x.replace("r02,1.000,B,512,100.000,768,0,0",
                                                                     "r02,1.000,B,512,100.000,768,512,0") for x in L])
    r = _run(_analyse(cfg, res))
    assert r.metrics["impossible_hit"] == 1 and "impossible_hit" in r.invalid


def test_deleted_csv_row_and_old_format(tmp_path):
    _, cfg, res, d = _copy_fixture(tmp_path)
    _rewrite(os.path.join(d, "rr_seed0.csv"), lambda L: [x for x in L if not x.startswith("r07,")])
    assert "req_count" in _run(_analyse(cfg, res)).invalid
    with open(os.path.join(d, "rr_seed1.csv"), "w") as f:
        f.write("t,doc,ttft_ms\n0.1,3,100\n")
    assert "bad_csv_schema" in _run(_analyse(cfg, res), 1).invalid


def test_meta_flags(tmp_path):
    _, cfg, res, d = _copy_fixture(tmp_path)
    _rewrite(os.path.join(d, "rr_seed0.meta.json"), lambda L: [x.replace('"disturbed": false', '"disturbed": true')
                                                               for x in L])
    _rewrite(os.path.join(d, "rr_seed1.meta.json"), lambda L: [x.replace('"valid": true', '"valid": false')
                                                               for x in L])
    out = _analyse(cfg, res)
    assert "disturbed" in _run(out, 0).invalid and "meta_invalid" in _run(out, 1).invalid


# ----------------------------------------------------------------------------- P7/P8 control rows, done rows

def _make_periodic(tmp_path, control_period_s=3):
    """Builds a P7/P8 experiment from F1's sequence (synthetic). P7 gets control rows and done rows."""
    root, cfg, res, d = _copy_fixture(tmp_path)
    for pol in ("cacheroute", "cacheroute_affinity"):
        for ext in ("csv", "meta.json"):
            shutil.copy(os.path.join(d, f"rr_seed0.{ext}"), os.path.join(d, f"{pol}_seed0.{ext}"))
        with open(os.path.join(d, "rr_seed0.jsonl")) as f:
            rows = [json.loads(x) for x in f if x.strip()]
        out = []
        for r in rows:
            r["policy"] = pol
            out.append(r)
        if pol == "cacheroute":
            out.append({"type": "control", "ts": 1003.201, "policy": pol, "period": 1,
                        "keys": [{"key": "A", "k": 2, "T": [0, 1]}, {"key": "B", "k": 1, "T": [0]}],
                        "added": [{"key": "A", "worker": 1, "kind": "replica"},
                                  {"key": "B", "worker": 0, "kind": "primary"}], "dropped": [], "decisions": []})
            out.append({"type": "control", "ts": 1006.201, "policy": pol, "period": 2,
                        "keys": [{"key": "A", "k": 2, "T": [0, 1]}, {"key": "C", "k": 2, "T": [0, 1]}],
                        "added": [{"key": "C", "worker": 1, "kind": "replica"}], "dropped": [], "decisions": []})
            ttft = {}
            with open(os.path.join(d, "rr_seed0.csv")) as f:
                for ln in f.read().splitlines()[1:]:
                    p = ln.split(",")
                    ttft[p[0]] = float(p[4])
            for rid, y in ttft.items():
                out.append({"type": "done", "req_id": rid, "worker": 0, "ttft_router_ms": y - 5, "status": 200})
        else:
            out.append({"type": "control", "ts": 1003.201, "policy": pol, "period": 1,
                        "keys": [{"key": "A", "k": 1, "T": [0]}], "added": [], "dropped": [], "decisions": []})
        with open(os.path.join(d, f"{pol}_seed0.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(x) for x in out) + "\n")
    _rewrite(cfg, lambda L: [x.replace("policies: [rr]", "policies: [rr, cacheroute, cacheroute_affinity]")
                             .replace("seeds: [0, 1]", "seeds: [0]")
                             .replace("control_period_s: 30", f"control_period_s: {control_period_s}") for x in L])
    return root, cfg, res, d


def test_periodic_warmup_and_control_rows(tmp_path):
    _, cfg, res, d = _make_periodic(tmp_path)
    out = _analyse(cfg, res)
    p7, p8, rr = _run(out, 0, "cacheroute"), _run(out, 0, "cacheroute_affinity"), _run(out, 0, "rr")
    # first control period: nominal t < 3.0 (6 requests) but the first table was adopted at t = 3.2
    # -> requests with t < 3.2 (7) are warm-up; config scope applies the same cut to every policy
    for r in (p7, p8, rr):
        assert r.metrics["n_warmup"] == 7, r.policy
    assert p7.metrics["max_k"] == 2
    assert p7.metrics["repl_planned"] == 1          # period-1 row is before the first post request
    assert p8.valid and p7.valid
    assert p7.metrics["fwd_overhead_med_ms"] == approx(5.0)
    assert "mape_router_pct" in p7.metrics and "mape_router_pct" not in rr.metrics


def test_periodic_policy_scope_and_p8_k(tmp_path):
    _, cfg, res, d = _make_periodic(tmp_path)
    out = run_experiment(load_config(cfg), res, Opts(allow_synthetic=True, warmup_scope="policy"))
    assert _run(out, 0, "rr").metrics["n_warmup"] == 2
    assert _run(out, 0, "cacheroute").metrics["n_warmup"] == 7
    _rewrite(os.path.join(d, "cacheroute_affinity_seed0.jsonl"),
             lambda L: [x.replace('"k": 1, "T": [0]}], "added": []', '"k": 2, "T": [0, 1]}], "added": []')
                        for x in L])
    assert "p8_k_gt_1" in _run(_analyse(cfg, res), 0, "cacheroute_affinity").invalid


# ----------------------------------------------------------------------------- E2 table + branch statement

def test_e2_table_and_branch(tmp_path):
    root, cfg, res, d = _make_periodic(tmp_path)
    e2 = os.path.join(res, "E2")
    for name, mult7 in (("len512_s0.8", 0.8), ("len8k_s0.8", 1.0)):
        dd = os.path.join(e2, name)
        os.makedirs(dd)
        for pol, mult in (("cacheroute", mult7), ("cacheroute_affinity", 1.0)):
            for ext in ("jsonl", "meta.json"):
                shutil.copy(os.path.join(d, f"{pol}_seed0.{ext}"), os.path.join(dd, f"{pol}_seed0.{ext}"))
            with open(os.path.join(d, f"{pol}_seed0.csv")) as f:
                lines = f.read().splitlines()
            out = [lines[0]]
            for ln in lines[1:]:
                p = ln.split(",")
                p[4] = f"{float(p[4]) * mult:.3f}"
                out.append(",".join(p))
            with open(os.path.join(dd, f"{pol}_seed0.csv"), "w") as f:
                f.write("\n".join(out) + "\n")
    e2cfg = os.path.join(root, "configs", "E2.yaml")
    with open(e2cfg, "w") as f:
        f.write("""# SYNTHETIC TEST CONFIG
experiment: E2
n_workers: 2
slo_ms: 300
warmup_frac: 0.10
q_len: 256
control_period_s: 3
configs:
  - {name: len512_s0.8, num_docs: 3, prefix_len: 512, zipf_s: 0.8, whale_share: 0.0, rate: 2.0, rate_unit: rps, num_req: 20}
  - {name: len8k_s0.8, num_docs: 3, prefix_len: 8192, zipf_s: 0.8, whale_share: 0.0, rate: 2.0, rate_unit: rps, num_req: 20}
policies: [cacheroute, cacheroute_affinity]
seeds: [0]
calibration: {kv_capacity_tokens: 100000}
""")
    out_root = str(tmp_path / "out")
    rc = analyze.main(["experiment", "--config", e2cfg, "--results-root", res, "--out-root", out_root,
                       "--allow-synthetic"])
    assert rc == 0
    md = open(os.path.join(out_root, "tables", "E2.md")).read()
    assert "SYNTHETIC TEST DATA" in md.splitlines()[0]
    assert "| 前缀长度 | Zipf s | P8 affinity P99 (ms) | P7 CacheRoute P99 (ms) | Δ (%) | 冷启动次数 | 冷启动总时间 (ms) |" in md
    assert "| 512 | 0.8 | 400 | 320 | 20.0 |" in md          # P99 400 -> 320: Delta = +20 %
    assert "**结论（子表" in md and "分支 A" in md                # 512 pos (20 > 10), 8K noise (0), 20 > 14.1
    assert os.path.exists(os.path.join(out_root, "analysis", "E2", "branches.md"))
    png = os.path.join(out_root, "figures", "E2_delta_vs_prefix.png")
    with open(png, "rb") as f:
        head = f.read(24)
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", head[16:24])
    assert w > 800 and h > 400


# ----------------------------------------------------------------------------- CLI

def test_cli_experiment(tmp_path):
    out = str(tmp_path / "an_out")
    rc = analyze.main(["experiment", "--config", FIX_CFG, "--results-root", FIX_RES, "--out-root", out,
                       "--allow-synthetic"])
    assert rc == 0
    import pandas as pd
    assert len(pd.read_csv(os.path.join(out, "analysis", "T1", "runs.csv"))) == 2
    assert len(pd.read_csv(os.path.join(out, "analysis", "T1", "summary.csv"))) == 1
    for f in ("sanity.csv", "sanity.md", "sweeps.csv"):
        assert os.path.exists(os.path.join(out, "analysis", "T1", f))
    md = open(os.path.join(out, "tables", "T1.md")).read()
    assert md.startswith(tables.SYNTH_BANNER)
    assert "| P1 Round robin | 500 ± 141 | 500 ± 141 | 50.0 ± 14.1 |" in md
    assert os.path.exists(os.path.join(out, "figures", "T1_p99_vs_rate.png"))
    # reproducible (excluding PNG)
    out2 = str(tmp_path / "an_out2")
    analyze.main(["experiment", "--config", FIX_CFG, "--results-root", FIX_RES, "--out-root", out2,
                  "--allow-synthetic"])
    for sub in ("analysis/T1/runs.csv", "analysis/T1/summary.csv", "tables/T1.md", "tables/T1.csv"):
        assert open(os.path.join(out, sub)).read() == open(os.path.join(out2, sub)).read()


def test_cli_refuses_synthetic(tmp_path):
    out = str(tmp_path / "refused")
    rc = analyze.main(["experiment", "--config", FIX_CFG, "--results-root", FIX_RES, "--out-root", out])
    assert rc == 1 and not os.path.exists(out)
    rc = analyze.main(["experiment", "--config", FIX_CFG, "--results-root", FIX_RES, "--out-root",
                       os.path.join(ROOT, "results"), "--allow-synthetic"])
    assert rc == 1                                  # synthetic analyses never write into results/


def test_cli_check_run(tmp_path, capsys):
    d = os.path.join(FIX_RES, "T1", "tiny")
    rc = analyze.main(["check-run", "--csv", os.path.join(d, "rr_seed0.csv"), "--jsonl", os.path.join(d, "rr_seed0.jsonl"),
                       "--meta", os.path.join(d, "rr_seed0.meta.json"), "--config", FIX_CFG, "--config-name", "tiny"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["valid"] and out["synthetic"] and out["metrics"]["p99_ttft_ms"] == 400
    old = tmp_path / "old.csv"
    old.write_text("t,doc,ttft_ms\n0.1,3,100\n")
    rc = analyze.main(["check-run", "--csv", str(old), "--jsonl", os.devnull])
    out = json.loads(capsys.readouterr().out)
    assert rc == 2 and "bad_csv_schema" in out["invalid_reasons"]


def test_cli_script_entrypoint(tmp_path):
    """`python analysis/analyze.py ...` works as a script (not only as a module)."""
    p = subprocess.run([sys.executable, os.path.join(ROOT, "analysis", "analyze.py"), "experiment", "--config",
                        FIX_CFG, "--results-root", FIX_RES, "--out-root", str(tmp_path / "o"), "--allow-synthetic",
                        "--steps", "metrics,sanity"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_hit_rate_sim_on_fixture(f1):
    r = _run(f1)
    assert hit_rate_sim(r.aligned, None, 256) == approx(55.5556)


# ----------------------------------------------------------------------------- real-YAML conventions

def test_yaml_conventions(tmp_path):
    """calibration_from, per-config `policies`, duration_s instead of num_req, and expect_replication
    differing between rate levels (must not split the sweep group) -- as in configs/E3.yaml."""
    from analysis.align import discover_runs, sweep_key
    (tmp_path / "E0.yaml").write_text("experiment: E0\nconfigs: []\ncalibration: {kv_capacity_tokens: 123, "
                                      "q_cap: {512: 4.0}}\n")
    y = tmp_path / "E3.yaml"
    y.write_text(f"""experiment: E3
n_workers: 3
calibration_from: {tmp_path / 'E0.yaml'}
configs:
  - {{name: mix_r0.25, prefix_len: [16384, 512], zipf_s: 1.2, rate: 0.25, rate_unit: x_total_qcap, duration_s: 330, expect_replication: false}}
  - {{name: mix_r0.75, prefix_len: [16384, 512], zipf_s: 1.2, rate: 0.75, rate_unit: x_total_qcap, duration_s: 330, expect_replication: true}}
  - {{name: ctrl_r0.75, prefix_len: 512, zipf_s: 1.2, rate: 0.75, rate_unit: x_total_qcap, duration_s: 330, policies: [cacheroute, ours_replicate]}}
policies: [ours, cacheroute, cacheroute_affinity, ours_replicate]
seeds: [0]
""")
    cfg = load_config(str(y))
    assert cfg["calibration"]["kv_capacity_tokens"] == 123
    runs, _ = discover_runs(cfg, str(tmp_path / "results"))
    assert {r.policy for r in runs if r.config == "ctrl_r0.75"} == {"cacheroute", "ours_replicate"}
    assert len(runs) == 4 + 4 + 2 and all(r.status == "missing" for r in runs)
    e = cfg["configs"]
    assert sweep_key(e[0]) == sweep_key(e[1]) != sweep_key(e[2])
    assert tables.exp_type("E2B") == "E2" and tables.exp_type("E1") == "E1"
    assert tables.exp_type("SMOKE") == "generic" and tables.exp_type("E10") == "generic"


def test_num_req_from_meta(tmp_path):
    """Real YAMLs give duration_s; num_req for check C1 then comes from meta.json."""
    _, cfg, res, d = _copy_fixture(tmp_path)
    _rewrite(cfg, lambda L: [x for x in L if "num_req" not in x])
    out = _analyse(cfg, res)
    assert _run(out).cfg["num_req"] == 20 and _run(out).valid
    _rewrite(os.path.join(d, "rr_seed0.meta.json"), lambda L: [x.replace('"num_req": 20', '"num_req": 25') for x in L])
    assert "req_count" in _run(_analyse(cfg, res)).invalid
