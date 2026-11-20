"""Local self-test of the run scripts (plan 05 section 4.1, lean subset).

Runs scripts/run_one.sh / matrix.py end-to-end against fake_worker.py with --backend fake (no GPU).
Fake results go to results_fake/SELFTEST/ (removed afterwards) and are marked backend="fake".
Needs local ports 8000-8003 free; those tests are skipped otherwise.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "tools"))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import calibrate  # noqa: E402

FAKE_ROOT = os.path.join(REPO, "results_fake", "SELFTEST")

YAML = """experiment: SELFTEST
model: Qwen/Qwen3-8B
n_workers: 3
slo_ms: 2000
warmup_frac: 0.10
q_len: 256
control_period_s: 5
cost_model: configs/cost_model_v0.yaml
configs:
  - {{name: t, num_docs: 20, prefix_len: 256, zipf_s: 0.8, whale_share: 0.0, rate: 20, rate_unit: rps, num_req: {n}}}
policies: [rr, cache]
seeds: [0, 1]
calibration:
  kv_capacity_tokens: null
  q_cap: {{256: 5.0}}
"""


def _port_free(p):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(("127.0.0.1", p))
        return True
    except OSError:
        return False
    finally:
        s.close()


needs_ports = pytest.mark.skipif(not all(_port_free(p) for p in (8000, 8001, 8002, 8003)),
                                 reason="ports 8000-8003 busy")


@pytest.fixture
def env(tmp_path):
    import shutil
    shutil.rmtree(FAKE_ROOT, ignore_errors=True)
    e = dict(os.environ, LOGS_ROOT=str(tmp_path / "logs"), FAKE_TIME_SCALE="0.05", STOP_TIMEOUT_S="10")
    e.pop("COST_MODEL", None)
    yield e
    shutil.rmtree(FAKE_ROOT, ignore_errors=True)


def _yaml(tmp_path, n=150):
    p = tmp_path / "selftest.yaml"
    p.write_text(YAML.format(n=n))
    return str(p)


def _run_one(env, cfg, *extra, policy="rr", seed=0, **kw):
    cmd = [os.path.join(REPO, "scripts", "run_one.sh"), "--config", cfg, "--name", "t", "--policy", policy,
           "--seed", str(seed), "--group", "A", "--backend", "fake", *extra]
    return subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=180, **kw)


def _run_dirs(env):
    root = os.path.join(env["LOGS_ROOT"], "runs", "SELFTEST", "t")
    out = []
    for dp, dn, fn in os.walk(root):
        if "pids.tsv" in fn:
            out.append(dp)
    return sorted(out)


def _pgids_alive(pids_tsv):
    alive = []
    ps = subprocess.run(["ps", "-A", "-o", "pgid=,stat="], capture_output=True, text=True).stdout.split("\n")
    live = {ln.split()[0] for ln in ps if ln.strip() and not ln.split()[1].startswith("Z")}
    for ln in open(pids_tsv):
        pg = ln.split("\t")[2]
        if pg in live:
            alive.append(pg)
    return alive


@needs_ports
def test_run_one_fake_end_to_end(tmp_path, env):
    cfg = _yaml(tmp_path)
    r = _run_one(env, cfg)
    assert r.returncode == 0, r.stdout + r.stderr
    base = os.path.join(FAKE_ROOT, "t", "rr_seed0")
    for s in (".csv", ".jsonl", ".meta.json"):
        assert os.path.exists(base + s)
    m = json.load(open(base + ".meta.json"))
    assert m["backend"] == "fake" and m["valid"] is True, m["invalid_reasons"]
    assert m["counts"]["decision_lines"] == m["num_req"] == 150
    assert m["group"] == "A" and m["gpus"] == [0, 1, 2] and "loadgen" in m
    assert m["snapshots"]["pre"] and m["result_code_hash"]
    rd = _run_dirs(env)[0]
    assert _pgids_alive(os.path.join(rd, "pids.tsv")) == []
    # second call skips; a different group is refused for the same config
    r2 = _run_one(env, cfg)
    assert r2.returncode == 0 and "SKIP" in r2.stdout
    r3 = subprocess.run([os.path.join(REPO, "scripts", "run_one.sh"), "--config", cfg, "--name", "t",
                         "--policy", "cache", "--seed", "0", "--group", "B", "--backend", "fake"],
                        cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
    assert r3.returncode == 2 and "one group" in r3.stderr


@needs_ports
def test_port_taken_starts_nothing(tmp_path, env):
    s = socket.socket()
    s.bind(("127.0.0.1", 8002))
    s.listen()
    try:
        r = _run_one(env, _yaml(tmp_path))
        assert r.returncode == 10, r.stdout + r.stderr
        rd = _run_dirs(env)[0]
        assert open(os.path.join(rd, "pids.tsv")).read() == ""
    finally:
        s.close()
    assert not os.path.exists(os.path.join(FAKE_ROOT, "t", "rr_seed0.meta.json"))


@needs_ports
def test_sigterm_cleans_only_our_groups(tmp_path, env):
    bystander = subprocess.Popen(["sleep", "300"])
    try:
        p = subprocess.Popen([os.path.join(REPO, "scripts", "run_one.sh"), "--config", _yaml(tmp_path, n=3000),
                              "--name", "t", "--policy", "rr", "--seed", "0", "--group", "A", "--backend", "fake"],
                             cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        t0 = time.time()
        while time.time() - t0 < 60:
            dirs = _run_dirs(env)
            if dirs and os.path.exists(os.path.join(dirs[0], "phase")) and \
                    open(os.path.join(dirs[0], "phase")).read().strip() == "load":
                break
            time.sleep(0.5)
        else:
            p.kill()
            pytest.fail("never reached the load phase")
        time.sleep(2)
        p.send_signal(signal.SIGTERM)
        rc = p.wait(timeout=60)
        out = p.stdout.read()
        assert rc == 30, out
        rd = _run_dirs(env)[0]
        assert _pgids_alive(os.path.join(rd, "pids.tsv")) == []
        assert not os.path.exists(os.path.join(FAKE_ROOT, "t", "rr_seed0.meta.json"))
        assert bystander.poll() is None  # untouched
    finally:
        bystander.kill()


@needs_ports
def test_worker_startup_failure(tmp_path, env):
    env = dict(env, FAKE_WORKER_CMD="false")
    r = _run_one(env, _yaml(tmp_path))
    assert r.returncode == 12, r.stdout + r.stderr
    assert "exited during startup" in r.stdout


@needs_ports
def test_matrix_runs_resumes_and_stops(tmp_path, env):
    cfg = _yaml(tmp_path, n=100)
    cmd = [sys.executable, os.path.join(REPO, "scripts", "matrix.py"), "run", "--config", cfg, "--group", "A",
           "--backend", "fake", "--seeds", "0,1"]
    p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    status = os.path.join(env["LOGS_ROOT"], "matrix", "A", "status.json")
    t0 = time.time()
    while time.time() - t0 < 120:  # stop requested while the 1st item runs -> exits after it
        if os.path.exists(status) and (json.load(open(status)).get("current") or {}).get("index") == 1:
            break
        time.sleep(0.3)
    open(os.path.join(env["LOGS_ROOT"], "matrix", "A", "STOP"), "w").close()
    assert p.wait(timeout=180) == 2, p.stdout.read()
    assert json.load(open(status))["state"] == "stopped"
    done = [f for f in os.listdir(os.path.join(FAKE_ROOT, "t")) if f.endswith(".meta.json")]
    assert len(done) == 1
    # resume: runs the remaining 3 (2 policies x 2 seeds), skipping the finished one
    r = subprocess.run(cmd, cwd=REPO, env=env, capture_output=True, text=True, timeout=400)
    assert r.returncode == 0, r.stdout[-3000:]
    metas = [json.load(open(os.path.join(FAKE_ROOT, "t", f))) for f in os.listdir(os.path.join(FAKE_ROOT, "t"))
             if f.endswith(".meta.json")]
    assert len(metas) == 4 and all(m["valid"] and m["group"] == "A" and m["backend"] == "fake" for m in metas)
    prog = open(os.path.join(env["LOGS_ROOT"], "matrix", "A", "progress.log")).read().strip().split("\n")
    assert len(prog) == 4


def test_matrix_order_seed_major(tmp_path):
    import matrix
    from types import SimpleNamespace
    a = SimpleNamespace(config=_yaml(tmp_path), configs=None, policies=None, seeds="0,1")
    items = matrix.build_items(a)
    assert [i["seed"] for i in items] == [0, 0, 1, 1]
    assert items == matrix.build_items(a)


def test_preflight_gpu_busy_with_stub(tmp_path):
    stub = tmp_path / "nvidia-smi"
    stub.write_text("""#!/bin/sh
case "$*" in
  *query-gpu*) for i in 0 1 2 3 4 5 6 7; do
      if [ $i = 1 ]; then echo "$i, GPU-$i, RTX, 40000, 49140, 90"; else echo "$i, GPU-$i, RTX, 1, 49140, 0"; fi; done ;;
  *query-compute-apps*) echo "GPU-1, 4242, 40000, python" ;;
  *) echo "stub nvidia-smi" ;;
esac
""")
    stub.chmod(0o755)
    env = dict(os.environ, NVIDIA_SMI=str(stub))
    pre = os.path.join(REPO, "scripts", "preflight.sh")
    r = subprocess.run([pre, "--group", "A"], cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 11 and "GPU 1: BUSY" in r.stdout and "pid=4242" in r.stdout
    if all(_port_free(p) for p in (8010, 8011, 8012, 8013)):
        r = subprocess.run([pre, "--group", "B"], cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
        assert r.returncode == 0, r.stdout


# ------------------------------------------------------------------------------- calibrate (pure)

def L(rates_status):
    return [{"name": f"l{r}", "rate": r, "status": s} for r, s in rates_status]


def test_decide_normal_then_bisect():
    c = {"halve": 0, "extend": 0, "bisect": 0}
    assert calibrate.decide(L([(6, "pass"), (12, "none")]), c) == {"action": "run", "name": "l12"}
    d = calibrate.decide(L([(6, "pass"), (12, "pass"), (17, "fail"), (23, "none")]), c)
    assert d["action"] == "append" and d["kind"] == "bisect" and 12 < d["rate"] < 17
    d = calibrate.decide(L([(6, "pass"), (12, "pass"), (17, "fail")]), {"bisect": 2})
    assert d["action"] == "done" and d["q_cap"] == 12 and d["bound"] == "eq"


def test_decide_edges():
    assert calibrate.decide(L([(6, "fail"), (12, "none")]), {})["kind"] == "halve"
    assert calibrate.decide(L([(6, "fail")]), {"halve": 3})["action"] == "ask"
    assert calibrate.decide(L([(6, "pass"), (12, "pass")]), {})["kind"] == "extend"
    d = calibrate.decide(L([(6, "pass"), (12, "pass")]), {"extend": 2})
    assert d == {"action": "done", "q_cap": 12, "bound": "ge"}
    assert calibrate.decide(L([(6, "invalid2")]), {})["action"] == "ask"
    d = calibrate.decide(L([(6, "pass"), (12, "fail"), (17, "pass")]), {"bisect": 2})
    assert d["non_monotonic"] is True


def test_kv_parse_and_p99(tmp_path):
    log = "INFO GPU KV cache size: 196,608 tokens\nmax_num_batched_tokens=8192\n.../snapshots/" + "b" * 40 + "/x"
    met = 'vllm:cache_config_info{block_size="16",gpu_memory_utilization="0.92",enable_prefix_caching="True",num_gpu_blocks="12288"} 1.0\n'
    w = calibrate.parse_worker(log, met)
    assert w["kv_capacity_tokens"] == 196608 and w["source"] == "metrics" and w["kv_from_log"] == 196608
    assert w["max_num_batched_tokens"] == 8192 and w["gpu_memory_utilization"] == 0.92
    p = tmp_path / "r.csv"
    rows = ["req_id,t,key,prefix_len,ttft_ms,prompt_tokens,cached_tokens,failed"]
    rows += [f"r{i},{i * 0.1:.6f},d1,256,{100 + i}.000,512,256,0" for i in range(100)]
    rows[-1] = "r99,9.900000,d1,256,,,,1"
    p.write_text("\n".join(rows) + "\n")
    pc = calibrate.run_percentiles(str(p), 0.10)
    assert pc["n_measured"] == 90 and pc["p99"] == float("inf") and pc["p50"] == 154.0
