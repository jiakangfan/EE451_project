"""Plan 03 task H: tools/check_kb.py (analytical mode + --compare-p9). No GPU."""
import json

import pytest
import yaml

from tools import check_kb

H_24 = sum(i ** -1.2 for i in range(1, 25))


def write_exp(tmp_path, configs, *, n_workers=3, policies=("cacheroute", "ours_replicate"),
              q_cap=None, extra=None, name="exp.yaml"):
    q = {512: None, 2048: None, 8192: None, 16384: None}
    if q_cap:
        q.update(q_cap)
    doc = {"experiment": "EX", "n_workers": n_workers, "warmup_frac": 0.1, "q_len": 256,
           "control_period_s": 30, "configs": configs, "policies": list(policies),
           "seeds": [0], "calibration": {"kv_capacity_tokens": None, "q_cap": q}}
    doc.update(extra or {})
    p = tmp_path / name
    p.write_text(yaml.safe_dump(doc))
    return str(p)


def cfg(name="c", **kw):
    base = {"name": name, "num_docs": 24, "prefix_len": 8192, "zipf_s": 1.2,
            "whale_share": 0.0, "rate": 0.75, "rate_unit": "x_total_qcap", "num_req": 1200}
    base.update(kw)
    return base


def run(path, *args, tmp_path=None):
    out = tmp_path / "out.json"
    # unit tests use the built-in P9 defaults (theta 1), not the repo's calibrated policy_params
    code = check_kb.main([path, "--json", str(out), "--policy-params", "", *args])
    data = json.loads(out.read_text()) if out.exists() else None
    return code, data


def test_shares_definition():
    p = check_kb.doc_shares(24, 1.2, [])
    assert p[0] == pytest.approx(1 / H_24) and sum(p) == pytest.approx(1)
    p = check_kb.doc_shares(10, 0.8, [0.6])
    assert p[0] == 0.6 and sum(p[1:]) == pytest.approx(0.4)
    assert p[1] / p[2] == pytest.approx(2 ** 0.8)
    p = check_kb.doc_shares(10, 1.0, [0.4, 0.3])
    assert p[:2] == [0.4, 0.3] and p[2] / p[3] == pytest.approx(2.0)


def test_shares_match_load_gen():
    """check_kb's share computation must stay identical to load_gen's (single source of truth
    for the workload). Skipped if load_gen does not expose popularity()."""
    load_gen = pytest.importorskip("load_gen")
    if not hasattr(load_gen, "popularity"):
        pytest.skip("load_gen.popularity not available")
    for D, s, ws in [(24, 1.2, []), (30, 0.8, [0.6]), (36, 1.2, [0.4, 0.35]), (5, 0.0, [])]:
        ref = [float(x) for x in load_gen.popularity(D, s, ws)]
        assert check_kb.doc_shares(D, s, ws) == pytest.approx(ref, rel=1e-12, abs=1e-15)


def test_team_back_of_envelope(tmp_path, capsys):
    path = write_exp(tmp_path, [cfg()])
    code, data = run(path, tmp_path=tmp_path)
    err = capsys.readouterr().err
    assert code == 1
    r = data["results"][0]
    assert r["status"] == "fail" and r["relative"]
    top = r["top"][0]
    assert top["doc"] == 0
    assert top["share"] == pytest.approx(0.3385, abs=1e-3)
    assert top["u"] == pytest.approx(0.7616, abs=1e-3)
    assert top["k"] == 1
    assert "whale_share" in err and "0.511" in err and "0.444" in err


@pytest.mark.parametrize("w,u,k,status", [
    (0.0, 0.762, 1, "fail"),
    (0.40, 0.900, 1, "fail"),
    (0.45, 1.0125, 2, "warn"),
    (0.50, 1.125, 2, "warn"),
    (0.60, 1.350, 2, "pass"),
])
def test_whale_table(tmp_path, w, u, k, status):
    path = write_exp(tmp_path, [cfg(whale_share=w)])
    code, data = run(path, tmp_path=tmp_path)
    r = data["results"][0]
    assert r["hottest_u"] == pytest.approx(u, abs=1e-3)
    assert r["hottest_k"] == k and r["status"] == status
    assert code == (1 if status == "fail" else 0)


def test_two_workers(tmp_path, capsys):
    path = write_exp(tmp_path, [cfg(whale_share=0.6)], n_workers=2)
    code, data = run(path, tmp_path=tmp_path)
    r = data["results"][0]
    assert code == 1 and r["lower_bound_whale_share"] == pytest.approx(2 / 3, abs=1e-3)
    assert "0.667" in capsys.readouterr().err


def test_impossible_tier(tmp_path, capsys):
    path = write_exp(tmp_path, [cfg(whale_share=0.6, rate=0.25)])
    code, _ = run(path, tmp_path=tmp_path)
    err = capsys.readouterr().err
    assert code == 1 and "No whale_share can trigger" in err


def test_relative_mode_no_qcap(tmp_path):
    path = write_exp(tmp_path, [cfg(whale_share=0.6)])
    code, data = run(path, tmp_path=tmp_path)
    r = data["results"][0]
    assert code == 0 and r["relative"] and r["top"][0]["lam"] is None
    assert r["top"][0]["u"] == pytest.approx(1.35)


def test_needs_qcap(tmp_path):
    path = write_exp(tmp_path, [cfg(prefix_len=[16384, 512, 2048, 8192], num_docs=36,
                                    whale_share=0.6)])
    assert check_kb.main([path]) == 2
    path = write_exp(tmp_path, [cfg(rate=5, rate_unit="rps")], name="rps.yaml")
    assert check_kb.main([path]) == 2


def test_skip_without_replication_policies(tmp_path, capsys):
    path = write_exp(tmp_path, [cfg()], policies=("rr", "ours"))
    assert check_kb.main([path]) == 0
    assert "skipped" in capsys.readouterr().out


def test_allow_and_strict(tmp_path):
    path = write_exp(tmp_path, [cfg(name="lo_r0.25", rate=0.25), cfg(name="hi", whale_share=0.5)])
    assert check_kb.main([path]) == 1                              # lo fails
    assert check_kb.main([path, "--allow", "lo_*"]) == 0           # hi only warns
    assert check_kb.main([path, "--allow", "lo_*", "--strict"]) == 1
    path2 = write_exp(tmp_path, [cfg(name="lo", rate=0.25, expect_replication=False),
                                 cfg(name="hi", whale_share=0.6)], name="e2.yaml")
    code, data = run(path2, tmp_path=tmp_path)
    assert code == 0 and data["results"][0]["status"] == "allowed"


def test_multiple_whales_and_absolute(tmp_path):
    c = cfg(num_docs=36, prefix_len=[512, 2048, 8192, 16384], rate=1.0,
            whale_share=None, whales=[{"share": 0.4, "prefix_len": 512},
                                      {"share": 0.4, "prefix_len": 16384}])
    q = {512: 10.0, 2048: 8.0, 8192: 5.0, 16384: 4.0}
    path = write_exp(tmp_path, [c], q_cap=q)
    code, data = run(path, tmp_path=tmp_path)
    r = data["results"][0]
    assert not r["relative"]
    # q_eff: harmonic mean weighted by length share; whales are docs 0 and 1
    top = {t["doc"]: t for t in r["top"]}
    assert top[0]["n_prefix"] == 512 and top[1]["n_prefix"] == 16384
    lam0 = 0.4 * r["rate_rps"]
    assert top[0]["lam"] == pytest.approx(lam0)
    assert top[0]["u"] == pytest.approx(lam0 / 10.0)
    assert top[1]["u"] == pytest.approx(lam0 / 4.0)
    assert r["periods"] == pytest.approx(1200 / r["rate_rps"] / 30)


def test_calibration_from_and_duration(tmp_path):
    e0 = tmp_path / "E0.yaml"
    e0.write_text(yaml.safe_dump({"experiment": "E0", "configs": [cfg()],
                                  "calibration": {"q_cap": {8192: 4.0}}}))
    c = cfg(whale_share=0.6, num_req=None, duration_s=330)
    del c["num_req"]
    doc = {"experiment": "E2", "n_workers": 3, "control_period_s": 30, "q_len": 256,
           "configs": [c], "policies": ["cacheroute"], "calibration_from": str(e0)}
    p = tmp_path / "E2.yaml"
    p.write_text(yaml.safe_dump(doc))
    code, data = run(str(p), tmp_path=tmp_path)
    r = data["results"][0]
    assert code == 0 and not r["relative"] and r["rate_rps"] == pytest.approx(9.0)
    assert r["num_req"] == 3000 and r["periods"] == pytest.approx(3000 / 9 / 30)


def test_compare_p9(tmp_path, capsys):
    path = write_exp(tmp_path, [cfg(name="l8k", whale_share=0.6, num_docs=30),
                                cfg(name="l512", whale_share=0.6, prefix_len=512, num_docs=30)],
                     q_cap={8192: 4.0, 512: 4.0})
    code, data = run(path, "--compare-p9", tmp_path=tmp_path)
    assert code == 0
    by = {r["config"]: r["compare_p9"] for r in data["results"]}
    assert by["l8k"]["n_differ"] == 1 and not by["l8k"]["tables_equal"]
    assert by["l512"]["n_differ"] == 0 and by["l512"]["tables_equal"]
    d = by["l8k"]["decisions"][0]
    assert d["rhs_ms"] == pytest.approx(674.66, abs=0.01) and d["lhs_ms"] < d["rhs_ms"]
    # theta = 0 -> P9 == P7 everywhere
    code, data = run(path, "--compare-p9", "--params", '{"theta": 0}', tmp_path=tmp_path)
    assert all(r["compare_p9"]["n_differ"] == 0 and r["compare_p9"]["tables_equal"]
               for r in data["results"])
    # relative mode cannot compare
    path2 = write_exp(tmp_path, [cfg(whale_share=0.6)], name="rel.yaml")
    assert check_kb.main([path2, "--compare-p9", "--policy-params", ""]) == 2


def test_policy_params_default_merged(tmp_path):
    path = write_exp(tmp_path, [cfg(name="l8k", whale_share=0.6, num_docs=30)], q_cap={8192: 4.0})
    pp = tmp_path / "pp.yaml"
    pp.write_text("ours_replicate: {theta: 0}\n")
    out = tmp_path / "o.json"
    assert check_kb.main([path, "--json", str(out), "--compare-p9", "--policy-params", str(pp)]) == 0
    r = json.loads(out.read_text())["results"][0]["compare_p9"]
    assert r["n_differ"] == 0                       # theta 0 from the file -> P9 == P7
    assert check_kb.main([path, "--json", str(out), "--compare-p9", "--policy-params", str(pp),
                          "--params", '{"theta": 1}']) == 0
    assert json.loads(out.read_text())["results"][0]["compare_p9"]["n_differ"] == 1   # CLI wins


def test_replay_cut(tmp_path):
    path = write_exp(tmp_path, [cfg()])
    assert check_kb.main([path, "--replay"]) == 2
