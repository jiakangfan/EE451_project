"""Tests for load_gen.py (plan 04 acceptance A1-A14, plus whales / drift / duration extensions).
Self-contained: the end-to-end tests talk to tests/loadgen_stub.py, not to router.py or fake_worker.py."""
import asyncio
import csv
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import load_gen as lg  # noqa: E402
from loadgen_stub import StubServer  # noqa: E402

PY = sys.executable
OWN_CONFIGS = ["E0", "E1", "E2", "E2B", "E3", "smoke", "interference"]


def write_exp(tmp_path, configs, fname="exp.yaml", **top):
    d = {"experiment": "T", "model": "Qwen/Qwen3-8B", "n_workers": 3, "slo_ms": 2000, "warmup_frac": 0.1,
         "q_len": 256, "control_period_s": 30, "configs": configs, "policies": ["rr"], "seeds": [0],
         "calibration": {"kv_capacity_tokens": 170000, "q_cap": {512: 4.0, 2048: 4.0, 8192: 4.0, 16384: 4.0}}}
    d.update(top)
    p = tmp_path / fname
    p.write_text(yaml.safe_dump(d, sort_keys=False))
    return str(p)


def cfg(name="c", **kw):
    c = {"name": name, "num_docs": 30, "prefix_len": 512, "zipf_s": 0.8, "whale_share": 0.0,
         "rate": 20, "rate_unit": "rps", "num_req": 200}
    c.update(kw)
    return c


def res_wl(path, name="c", seed=0, materialize=True, **ov):
    exp = lg.load_experiment(path)
    res = lg.resolve(exp, name, **ov)
    return res, lg.build_workload(res, seed, materialize=materialize)


def run_cli(*args, env=None, cwd=ROOT, timeout=120):
    e = dict(os.environ)
    if env:
        e.update(env)
    return subprocess.run([PY, os.path.join(ROOT, "load_gen.py"), *args], capture_output=True, text=True,
                          env=e, cwd=cwd, timeout=timeout)


def read_csv(path):
    with open(path) as f:
        header = f.readline().rstrip("\n")
        rows = list(csv.reader(f))
    return header, rows


# --------------------------------------------------------------------------------- determinism

def test_hash_deterministic_and_seed_sensitive(tmp_path):
    p = write_exp(tmp_path, [cfg()])
    r1, w1 = res_wl(p)
    r2, w2 = res_wl(p)
    assert lg.workload_sha256(r1, w1) == lg.workload_sha256(r2, w2)
    _, w3 = res_wl(p, seed=1)
    assert lg.workload_sha256(r1, w1) != lg.workload_sha256(r1, w3)
    assert w1.req_id[0] == "s0-000000" and w1.req_id[-1] == "s0-000199"
    assert w3.req_id[5] == "s1-000005"


def test_hash_independent_of_policy_env_hashseed_cwd(tmp_path):
    p = write_exp(tmp_path, [cfg()])
    shas = set()
    for env, cwd in [({"POLICY": "rr"}, ROOT), ({"POLICY": "ours", "PYTHONHASHSEED": "123"}, str(tmp_path)),
                     ({"PYTHONHASHSEED": "7"}, "/")]:
        out = run_cli("plan", "--config", p, "--name", "c", "--seed", "0", "--json", env=env, cwd=cwd)
        assert out.returncode == 0, out.stderr
        shas.add(json.loads(out.stdout)["workload_sha256"])
    assert len(shas) == 1
    out = run_cli("plan", "--config", p, "--name", "c", "--seed", "1", "--json")
    assert json.loads(out.stdout)["workload_sha256"] not in shas


def test_hash_ignores_config_name(tmp_path):
    p = write_exp(tmp_path, [cfg("a"), cfg("b")])
    ra, wa = res_wl(p, "a")
    rb, wb = res_wl(p, "b")
    assert lg.workload_sha256(ra, wa) == lg.workload_sha256(rb, wb)


def test_rate_change_scales_times_only(tmp_path):
    p = write_exp(tmp_path, [cfg(rate=0.5, rate_unit="x_total_qcap")])
    r1, w1 = res_wl(p)
    r2, w2 = res_wl(p, rate=1.0)
    assert np.array_equal(w1.key_idx, w2.key_idx)
    assert w1.doc_bytes == w2.doc_bytes and np.array_equal(w1.qmat, w2.qmat)
    assert np.max(np.abs(w2.t / (w1.t / 2) - 1)) < 1e-12


def test_zipf_change_keeps_arrivals(tmp_path):
    p = write_exp(tmp_path, [cfg("a", zipf_s=0.8), cfg("b", zipf_s=1.2)])
    _, wa = res_wl(p, "a", materialize=False)
    _, wb = res_wl(p, "b", materialize=False)
    assert np.array_equal(wa.t, wb.t)


# --------------------------------------------------------------------------------- popularity

def test_popularity_formula_matches_plan():
    D, s, w = 24, 1.2, 0.6
    p = lg.popularity(D, s, [w])
    H = sum(j ** -s for j in range(1, D))
    assert p[0] == pytest.approx(0.6)
    for i in range(1, D):
        assert p[i] == pytest.approx((1 - w) * i ** -s / H)
    p0 = lg.popularity(24, 1.2, [])
    assert p0[0] == pytest.approx(1 / sum(j ** -1.2 for j in range(1, 25)))   # 0.3385, plan 03 check
    assert p0[0] == pytest.approx(0.3385, abs=1e-4)
    assert np.allclose(lg.popularity(10, 0.0, []), 0.1)


@pytest.mark.parametrize("s,w", [(0.0, 0.0), (0.8, 0.0), (1.2, 0.0), (1.2, 0.6)])
def test_realised_shares_large_n(tmp_path, s, w):
    p = write_exp(tmp_path, [cfg(zipf_s=s, whale_share=w, num_req=200000, rate=1000)])
    res, wl = res_wl(p, materialize=False)
    real = np.bincount(wl.key_idx, minlength=res.num_docs) / res.num_req
    assert np.max(np.abs(real - np.asarray(res.probs))) < 0.005
    if w:
        assert abs(real[0] - 0.6) < 0.005


def test_whale_must_be_hottest(tmp_path):
    p = write_exp(tmp_path, [cfg(num_docs=5, zipf_s=1.2, whale_share=0.1)])
    with pytest.raises(lg.ConfigError, match="not the hottest"):
        res_wl(p)
    out = run_cli("plan", "--config", p, "--name", "c", "--seed", "0")
    assert out.returncode == 2


def test_deterministic_redraw_rate(tmp_path):
    p = write_exp(tmp_path, [cfg(zipf_s=1.2, whale_share=0.6, num_req=1200)])
    exp = lg.load_experiment(p)
    res = lg.resolve(exp, "c")
    redrawn = 0
    for seed in range(200):
        wl = lg.build_workload(res, seed, materialize=False)
        share = float(np.mean(wl.key_idx == 0))
        assert abs(share - 0.6) <= 0.02 + 1e-12
        redrawn += wl.key_stream_attempt > 0
    assert 0.08 <= redrawn / 200 <= 0.24


def test_uniform_tie_mode(tmp_path):
    p = write_exp(tmp_path, [cfg(zipf_s=0.0, num_docs=10, num_req=2000)])
    res, wl = res_wl(p, materialize=False)
    assert res.checked_ranks is None
    assert wl.top_check["top_share_cfg"] == pytest.approx(0.1)
    assert wl.top_check["pass"]


def test_multiple_whales(tmp_path):
    whales = [{"share": 0.4, "prefix_len": 512}, {"share": 0.35, "prefix_len": 16384}]
    p = write_exp(tmp_path, [cfg(whale_share=None, whales=whales, prefix_len=[2048, 8192], num_docs=20,
                                 zipf_s=1.2, num_req=4000, rate=100)])
    res, wl = res_wl(p)
    assert res.probs[0] == pytest.approx(0.4) and res.probs[1] == pytest.approx(0.35)
    assert sum(res.probs) == pytest.approx(1.0)
    assert res.doc_len[0] == 512 and res.doc_len[1] == 16384
    assert res.doc_len[2] == 2048 and res.doc_len[3] == 8192        # non-whales: lens[d mod 2]
    assert res.whale_share == pytest.approx(0.75)
    assert res.checked_ranks == [0, 1]
    for c in wl.top_check["checked"]:
        assert abs(c["real"] - c["cfg"]) <= 0.02
    assert set(res.len_share) == {512, 2048, 8192, 16384}
    # both forms at once is an error
    p2 = write_exp(tmp_path, [cfg(whale_share=0.5, whales=whales)], fname="bad.yaml")
    with pytest.raises(lg.ConfigError, match="either"):
        res_wl(p2)


def test_whale_share_shorthand_equals_whales_list(tmp_path):
    p = write_exp(tmp_path, [cfg("a", whale_share=0.6, zipf_s=1.2),
                             cfg("b", whale_share=0.0, whales=[{"share": 0.6}], zipf_s=1.2)])
    ra, wa = res_wl(p, "a")
    rb, wb = res_wl(p, "b")
    assert ra.probs == rb.probs and ra.doc_len == rb.doc_len
    assert lg.workload_sha256(ra, wa) == lg.workload_sha256(rb, wb)


# --------------------------------------------------------------------------------- lengths & rates

def test_mixed_lengths_fixed_per_document(tmp_path):
    lens = [16384, 512, 2048, 8192]
    p = write_exp(tmp_path, [cfg(num_docs=36, prefix_len=lens, zipf_s=1.2, whale_share=0.6, rate=0.75,
                                 rate_unit="x_total_qcap", num_req=1000)],
                  calibration={"kv_capacity_tokens": 170000,
                               "q_cap": {512: 30.0, 2048: 20.0, 8192: 8.0, 16384: 3.0}})
    res, wl = res_wl(p)
    assert all(res.doc_len[d] == lens[d % 4] for d in range(36))
    share = {L: sum(res.probs[d] for d in range(36) if res.doc_len[d] == L) for L in lens}
    q = {512: 30.0, 2048: 20.0, 8192: 8.0, 16384: 3.0}
    expect = 1.0 / sum(share[L] / q[L] for L in lens)
    assert res.q_cap_eff == pytest.approx(expect)
    assert res.rate_rps == pytest.approx(0.75 * 3 * expect)
    assert share[16384] == pytest.approx(0.656, abs=0.001)          # plan 04 T10: 65.6 %
    for r in range(0, 1000, 37):
        d = wl.key_idx[r]
        assert wl.prefix_len[r] == lens[d % 4]
        assert len(wl.prompt(r)) == lens[d % 4] + 256
    by_key = {}
    for k, pl in zip(wl.key, wl.prefix_len):
        assert by_key.setdefault(k, pl) == pl


def test_rate_units_and_overrides(tmp_path):
    p = write_exp(tmp_path, [cfg(prefix_len=8192, rate=0.75, rate_unit="x_total_qcap")],
                  calibration={"kv_capacity_tokens": None, "q_cap": {8192: None}})
    exp = lg.load_experiment(p)
    with pytest.raises(lg.ConfigError, match="E0 not backfilled"):
        lg.resolve(exp, "c")
    assert lg.resolve(exp, "c", q_cap=4).rate_rps == pytest.approx(9.0)          # A1
    assert lg.resolve(exp, "c", q_cap="4").rate_rps == pytest.approx(9.0)
    assert lg.resolve(exp, "c", q_cap='{"8192": 2}').rate_rps == pytest.approx(4.5)
    assert lg.resolve(exp, "c", q_cap=4, n_workers=2).rate_rps == pytest.approx(6.0)
    r = lg.resolve(exp, "c", rate=7, rate_unit="rps")
    assert r.rate_rps == 7 and r.q_cap_eff is None


def test_a1_cli_requires_backfill():
    # configs/E0.yaml has been backfilled with measured q_cap since the plan was written, so the CLI now
    # works without --q-cap; the "not backfilled" error itself is covered by the tmp_path test above.
    out = run_cli("plan", "--config", "configs/E1.yaml", "--name", "len8k_s0.8_r0.75", "--seed", "0")
    assert out.returncode == 0
    out = run_cli("plan", "--config", "configs/E1.yaml", "--name", "len8k_s0.8_r0.75", "--seed", "0",
                  "--q-cap", "4", "--json")
    assert out.returncode == 0, out.stderr
    d = json.loads(out.stdout)
    assert d["rate_rps"] == pytest.approx(9.0) and d["q_cap_eff"] == pytest.approx(4.0)
    assert d["num_req"] == 2200                     # ceil50(max(1000, 9 * 240))
    assert d["resolved"]["num_req"] == 2200 and "expected_duration_s" in d


def test_duration_based_num_req(tmp_path):
    p = write_exp(tmp_path, [cfg("a", num_req=None, duration_s=330, rate=9),
                             cfg("b", num_req=None, duration_s=60, rate=2),
                             cfg("c", num_req=None, duration_s=60, rate=2, min_num_req=10),
                             cfg("d", num_req=100, duration_s=60)])
    exp = lg.load_experiment(p)
    assert lg.resolve(exp, "a").num_req == 3000             # 9 * 330 = 2970 -> 3000
    assert lg.resolve(exp, "b").num_req == 1000             # min_num_req 1000
    assert lg.resolve(exp, "c").num_req == 150              # 120 -> ceil50 = 150
    assert lg.resolve(exp, "a", num_req=77).num_req == 77
    assert lg.resolve(exp, "a", duration_s=100).num_req == 1000
    with pytest.raises(lg.ConfigError, match="not both"):
        lg.resolve(exp, "d")


def test_calibration_from_single_source(tmp_path):
    e0 = write_exp(tmp_path, [cfg()], fname="E0.yaml",
                   calibration={"kv_capacity_tokens": 160000, "q_cap": {512: 10, 8192: 5}})
    d = yaml.safe_load(open(write_exp(tmp_path, [cfg(prefix_len=8192, rate=1.0, rate_unit="x_total_qcap",
                                                     num_docs=28, working_set_target=1.5)],
                                      fname="E1.yaml")))
    del d["calibration"]
    d["calibration_from"] = e0
    p = tmp_path / "E1.yaml"
    p.write_text(yaml.safe_dump(d))
    exp = lg.load_experiment(str(p))
    assert exp.calibration["kv_capacity_tokens"] == 160000
    res = lg.resolve(exp, "c")
    assert res.rate_rps == pytest.approx(15.0)
    assert res.working_set_x_single == pytest.approx(28 * 8448 / 160000)


def test_validation_errors(tmp_path):
    bad = {"docs0": cfg(num_docs=0), "zipfneg": cfg(zipf_s=-1), "rate0": cfg(rate=0),
           "unit": cfg(rate_unit="qps"), "whale1": cfg(whale_share=1.0),
           "nnum": cfg(num_req=None)}
    p = write_exp(tmp_path, [dict(v, name=k) for k, v in bad.items()])
    exp = lg.load_experiment(p)
    for k in bad:
        with pytest.raises(lg.ConfigError):
            lg.resolve(exp, k)
    with pytest.raises(lg.ConfigError):
        lg.build_workload(lg.resolve(lg.load_experiment(write_exp(tmp_path, [cfg()], fname="ok.yaml")), "c"), -1)
    dup = write_exp(tmp_path, [cfg("x"), cfg("x")], fname="dup.yaml")
    with pytest.raises(lg.ConfigError, match="duplicate"):
        lg.load_experiment(dup)


# --------------------------------------------------------------------------------- drift

def drift_cfg(**kw):
    c = cfg(num_docs=30, prefix_len=8192, zipf_s=1.2, whale_share=0.6, rate=20, num_req=6000,
            drift_period_s=30)
    c.update(kw)
    return c


def test_drift_off_is_identity(tmp_path):
    p = write_exp(tmp_path, [cfg()])
    res, wl = res_wl(p)
    assert wl.perms is None and wl.epoch is None
    assert np.array_equal(wl.key_idx, wl.rank_idx)
    assert res.drift == {"period_s": 0.0}


def test_drift_hot_rotates_every_epoch(tmp_path):
    p = write_exp(tmp_path, [drift_cfg(), dict(drift_cfg(), name="off", drift_period_s=0)])
    res, wl = res_wl(p)
    _, wl_off = res_wl(p, "off")
    assert np.array_equal(wl.rank_idx, wl_off.rank_idx) and np.array_equal(wl.t, wl_off.t)
    assert lg.workload_sha256(res, wl) != lg.workload_sha256(res, wl_off)
    # epochs: floor((t - t0) / 30)
    assert np.array_equal(wl.epoch, np.floor((wl.t - wl.t[0]) / 30).astype(int))
    n_ep = wl.perms.shape[0]
    assert n_ep == wl.epoch[-1] + 1 and n_ep >= 8
    hot = [int(pm[0]) for pm in wl.perms]
    assert hot[0] == 0
    assert all(hot[e] != hot[e - 1] for e in range(1, n_ep))
    assert len(set(hot)) == n_ep                                # never-hot-before documents first
    for pm in wl.perms:
        assert sorted(pm.tolist()) == list(range(30))
        # hot mode: only two entries change per epoch (one swap)
    for e in range(1, n_ep):
        assert int(np.sum(wl.perms[e] != wl.perms[e - 1])) == 2
    # within each epoch the realised hottest document is the epoch's hot document
    for e in range(n_ep - 1):
        m = wl.epoch == e
        cnt = np.bincount(wl.key_idx[m], minlength=30)
        assert int(np.argmax(cnt)) == hot[e]
        assert cnt[hot[e]] / m.sum() == pytest.approx(0.6, abs=0.1)
    # key strings / prefix_len follow the actual document
    assert all(k == f"d{d:04d}" for k, d in zip(wl.key, wl.key_idx))
    # deterministic
    _, wl2 = res_wl(p)
    assert np.array_equal(wl.perms, wl2.perms) and lg.workload_sha256(res, wl) == lg.workload_sha256(res, wl2)
    _, wl3 = res_wl(p, seed=1)
    assert [int(pm[0]) for pm in wl3.perms[:n_ep]] != hot[:len(wl3.perms)]


def test_drift_same_len_mixed(tmp_path):
    lens = [16384, 512, 2048, 8192]
    p = write_exp(tmp_path, [drift_cfg(num_docs=36, prefix_len=lens, drift_mode="all")])
    res, wl = res_wl(p)
    for e in range(1, wl.perms.shape[0]):
        pm = wl.perms[e]
        assert sorted(pm.tolist()) == list(range(36))
        assert int(pm[0]) != int(wl.perms[e - 1][0])
        # every rank keeps its prefix length -> per-length shares and q_cap_eff stay valid
        assert all(res.doc_len[int(pm[r])] == res.doc_len[r] for r in range(36))
    # mode "all" reshuffles more than the hot swap
    assert int(np.sum(wl.perms[1] != wl.perms[0])) > 2
    for L in lens:
        m = wl.prefix_len == L
        assert m.mean() == pytest.approx(res.len_share[L], abs=0.03)


def test_drift_with_two_whales_rotates_both(tmp_path):
    whales = [{"share": 0.4, "prefix_len": 512}, {"share": 0.4, "prefix_len": 8192}]
    p = write_exp(tmp_path, [drift_cfg(whale_share=None, whales=whales, prefix_len=[512, 8192],
                                       num_docs=20, zipf_s=1.0)])
    res, wl = res_wl(p)
    assert res.drift["rotating_ranks"] == [0, 1]
    for e in range(1, wl.perms.shape[0]):
        for r in (0, 1):
            assert wl.perms[e][r] != wl.perms[e - 1][r]
            assert res.doc_len[int(wl.perms[e][r])] == res.doc_len[r]


def test_drift_validation(tmp_path):
    p = write_exp(tmp_path, [drift_cfg(num_docs=4, prefix_len=[16384, 512, 2048, 8192], zipf_s=0.5),
                             drift_cfg(name="m", drift_mode="sideways")])
    exp = lg.load_experiment(p)
    with pytest.raises(lg.ConfigError, match="another document"):
        lg.resolve(exp, "c")
    with pytest.raises(lg.ConfigError, match="drift_mode"):
        lg.resolve(exp, "m")


def test_drift_perms_exhaust_fresh_then_reuse(tmp_path):
    p = write_exp(tmp_path, [drift_cfg(num_docs=4, prefix_len=512, zipf_s=0.5, num_req=4000, rate=10)])
    res, wl = res_wl(p, materialize=False)
    hot = [int(pm[0]) for pm in wl.perms]
    assert len(hot) > 4 and len(set(hot[:4])) == 4
    assert all(hot[e] != hot[e - 1] for e in range(1, len(hot)))


# --------------------------------------------------------------------------------- body / headers / CLI

def test_body_template_matches_real_ttft(tmp_path):
    p = write_exp(tmp_path, [cfg()])
    res, wl = res_wl(p)
    for r in (0, 57, 199):
        b = json.loads(wl.body(r))
        assert b == {"model": "Qwen/Qwen3-8B", "prompt": wl.prompt(r), "max_tokens": 1, "stream": True,
                     "stream_options": {"include_usage": True}}
        assert b["prompt"].isdigit() and len(b["prompt"]) == 512 + 256
        h = wl.headers(r)
        assert h["X-Doc-Key"] == wl.key[r] and h["X-Req-Id"] == wl.req_id[r]
        assert h["X-Prefix-Len"] == "512"
    # documents depend only on (seed, d, doc_len)
    assert wl.prompt(0)[:512] == wl.docs[wl.key_idx[0]]


def test_list_cli_and_policy_override(tmp_path):
    out = run_cli("list", "--config", "configs/E2.yaml", "--field", "configs")
    assert out.returncode == 0 and len(out.stdout.split()) == 12         # A14 (6 planned + 16K and Zipf 0.5 added)
    out = run_cli("list", "--config", "configs/E3.yaml", "--field", "policies", "--name", "ctrl512_s1.2_w0.6_r1.0")
    assert out.stdout.split() == ["cacheroute", "ours_replicate"]
    out = run_cli("list", "--config", "configs/E3.yaml", "--field", "policies")
    assert out.stdout.split() == ["cache", "ours", "cacheroute", "cacheroute_affinity", "ours_replicate", "ours_full"]
    out = run_cli("list", "--config", "configs/E1.yaml", "--field", "seeds")
    assert out.stdout.split() == ["0", "1", "2"]


@pytest.mark.parametrize("name", OWN_CONFIGS)
def test_repo_configs_plan_all(name):
    path = os.path.join(ROOT, "configs", f"{name}.yaml")
    exp = lg.load_experiment(path)
    for c in exp.configs:
        res = lg.resolve(exp, c["name"], q_cap=4)
        wl = lg.build_workload(res, 0, materialize=False)
        assert wl.top_check["pass"]
        if res.rate_unit == "x_total_qcap" and res.whale_share and res.expect_replication:
            assert res.whale_share * res.rate * res.n_workers > 1.0          # whale u > 1 -> k_b >= 2
        if res.expect_replication is False:
            assert res.whale_share * res.rate * res.n_workers <= 1.0
    if name != "E0" and name != "smoke":
        assert exp.raw.get("calibration_from") == "configs/E0.yaml" and "calibration" not in exp.raw


def test_repo_counts_one_seed():
    runs = 0
    for name in ["E1", "E2", "E3"]:
        exp = lg.load_experiment(os.path.join(ROOT, "configs", f"{name}.yaml"))
        runs += sum(len(exp.policies_for(c)) for c in exp.config_names())
    assert runs == 35 + 24 + 44          # E1 + E2 + E3 as of the final configs (more configs/policies added after the plan)


# --------------------------------------------------------------------------------- end to end (stub server)

def tiny_exp(tmp_path, **kw):
    return write_exp(tmp_path, [cfg("t", num_docs=8, prefix_len=512, rate=40, num_req=80, **kw)],
                     fname="tiny.yaml")


def test_run_end_to_end_ok(tmp_path):
    p = tiny_exp(tmp_path)
    out_csv, meta = tmp_path / "x.csv", tmp_path / "x.meta.json"
    meta.write_text(json.dumps({"policy": "rr", "group": "A", "loadgen": {"stale": 1}}))
    with StubServer("ok") as srv:
        r = run_cli("run", "--config", p, "--name", "t", "--seed", "0", "--out", str(out_csv),
                    "--meta", str(meta), "--url", srv.url, "--start-delay-s", "0.3")
        received = list(srv.received)
    assert r.returncode == 0, r.stderr
    header, rows = read_csv(out_csv)
    assert header == "req_id,t,key,prefix_len,ttft_ms,prompt_tokens,cached_tokens,failed"
    assert len(rows) == 80
    assert [row[0] for row in rows] == [f"s0-{i:06d}" for i in range(80)]
    for row in rows:
        assert row[7] == "0" and int(row[5]) == int(row[3]) + 256 and float(row[4]) > 0
        assert len(row[1].split(".")[1]) == 6 and len(row[4].split(".")[1]) == 3
    assert sum(int(row[6]) for row in rows) > 0                    # repeated docs hit the stub "cache"
    m = json.loads(meta.read_text())
    assert m["policy"] == "rr" and m["group"] == "A"                # other keys preserved (A13)
    lgm = m["loadgen"]
    assert "stale" not in lgm and lgm["valid_loadgen"] is True and lgm["format"] == "loadgen-1"
    assert lgm["send"]["n_rows"] == 80 and lgm["send"]["n_failed"] == 0
    assert lgm["send"]["n_token_mismatch"] == 0 and lgm["send"]["cached_all_zero"] is False
    assert lgm["send"]["t_start_unix"] < lgm["send"]["t_end_unix"]
    # the hash in meta equals the one from `plan`, and matches the bytes that were actually sent
    plan = json.loads(run_cli("plan", "--config", p, "--name", "t", "--seed", "0", "--json").stdout)
    assert plan["workload_sha256"] == lgm["workload_sha256"]
    by_id = {x["headers"]["x-req-id"]: x for x in received}
    assert len(by_id) == 80
    h = hashlib.sha256(lg.HASH_TAG)
    for row in rows:
        x = by_id[row[0]]
        assert x["headers"]["x-doc-key"] == row[2] and x["headers"]["x-prefix-len"] == row[3]
        h.update(f"{row[0]}\t{row[1]}\t{row[2]}\t{row[3]}\t{hashlib.sha256(x['body']).hexdigest()}\n".encode())
    assert h.hexdigest() == lgm["workload_sha256"]


def test_run_faults_timeout_and_500(tmp_path):
    p = write_exp(tmp_path, [cfg("t", num_docs=8, prefix_len=512, rate=50, num_req=100)], fname="f.yaml")
    out_csv, meta = tmp_path / "f.csv", tmp_path / "f.meta.json"
    with StubServer("fault", hang_s=6) as srv:
        r = run_cli("run", "--config", p, "--name", "t", "--seed", "0", "--out", str(out_csv),
                    "--meta", str(meta), "--url", srv.url, "--timeout-s", "1", "--start-delay-s", "0.3")
    assert r.returncode == 3, r.stderr                              # finished but invalid
    _, rows = read_csv(out_csv)
    assert len(rows) == 100
    for row in rows:
        i = int(row[0].split("-")[1])
        if i % 10 in (3, 7):
            assert row[4:] == ["", "", "", "1"]
        else:
            assert row[7] == "0"
    fr = json.loads(meta.read_text())["loadgen"]["send"]["fail_reasons"]
    assert fr["http_5xx"] == 10 and fr["timeout"] == 10 and sum(fr.values()) == 20
    assert json.loads(meta.read_text())["loadgen"]["valid_loadgen"] is False


def test_run_all500_aborts(tmp_path):
    p = write_exp(tmp_path, [cfg("t", num_docs=8, prefix_len=512, rate=100, num_req=300)], fname="a.yaml")
    out_csv, meta = tmp_path / "a.csv", tmp_path / "a.meta.json"
    with StubServer("all500") as srv:
        r = run_cli("run", "--config", p, "--name", "t", "--seed", "0", "--out", str(out_csv),
                    "--meta", str(meta), "--url", srv.url, "--start-delay-s", "0.3")
        n_recv = len(srv.received)
    assert r.returncode == 4, r.stderr
    _, rows = read_csv(out_csv)
    assert len(rows) == 300 and all(row[7] == "1" for row in rows)
    send = json.loads(meta.read_text())["loadgen"]["send"]
    assert send["aborted"] == "fail_frac" and send["fail_reasons"]["aborted"] > 0
    assert n_recv < 300
    assert send["fail_reasons"]["http_5xx"] + send["fail_reasons"]["aborted"] == 300


def test_open_loop_does_not_wait_for_responses(tmp_path):
    p = write_exp(tmp_path, [cfg("t", num_docs=4, prefix_len=512, rate=20, num_req=40)], fname="o.yaml")
    exp = lg.load_experiment(p)
    res = lg.resolve(exp, "t")
    wl = lg.build_workload(res, 0)
    with StubServer("delay", delay_s=1.5) as srv:
        t0 = time.perf_counter()
        sr = asyncio.run(lg.send_all(res, wl, srv.url, lg.SendOpts(start_delay_s=0.2, handle_signals=False)))
        elapsed = time.perf_counter() - t0
    assert not any(sr.failed)
    assert elapsed < wl.t[-1] + 0.2 + 1.5 + 1.5                     # serial would be 40 x 1.5 s
    assert all(ms >= 1400 for ms in sr.ttft_ms)
    assert sr.stats["lag_ms"]["p99"] < 50
    assert sr.stats["late_frac"] == 0


def test_no_usage_is_failure(tmp_path):
    p = write_exp(tmp_path, [cfg("t", num_docs=4, prefix_len=512, rate=50, num_req=20)], fname="u.yaml")
    exp = lg.load_experiment(p)
    res = lg.resolve(exp, "t")
    wl = lg.build_workload(res, 0)
    with StubServer("no_usage") as srv:
        sr = asyncio.run(lg.send_all(res, wl, srv.url, lg.SendOpts(start_delay_s=0.1, handle_signals=False)))
    assert all(sr.failed) and sr.stats["fail_reasons"]["no_usage"] == 20
    path = tmp_path / "u.csv"
    lg.write_csv(str(path), wl, sr, with_send_lag=True)
    header, rows = read_csv(path)
    assert header.endswith(",failed,send_lag_ms")
    assert rows[0][4:8] == ["", "", "", "1"] and rows[0][8] != ""


def test_connection_refused_is_transport_failure(tmp_path):
    p = write_exp(tmp_path, [cfg("t", num_docs=1, prefix_len=512, rate=100, num_req=10)], fname="c.yaml")
    exp = lg.load_experiment(p)
    res = lg.resolve(exp, "t")
    wl = lg.build_workload(res, 0)
    import loadgen_stub
    url = f"http://127.0.0.1:{loadgen_stub._free_port()}/v1/completions"
    sr = asyncio.run(lg.send_all(res, wl, url, lg.SendOpts(start_delay_s=0.05, handle_signals=False)))
    assert sr.stats["fail_reasons"]["transport"] == 10


def test_update_meta_creates_and_preserves(tmp_path):
    m = tmp_path / "sub" / "m.json"
    lg.update_meta(str(m), {"a": 1})
    assert json.loads(m.read_text()) == {"loadgen": {"a": 1}}
    d = json.loads(m.read_text())
    d["valid"] = True
    m.write_text(json.dumps(d))
    lg.update_meta(str(m), {"a": 2})
    assert json.loads(m.read_text()) == {"loadgen": {"a": 2}, "valid": True}
    assert not glob.glob(str(tmp_path / "sub" / "*.tmp*"))
