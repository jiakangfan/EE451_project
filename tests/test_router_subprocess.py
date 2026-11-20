"""End-to-end via real processes: env-only configuration, SIGTERM flushes the log."""
import os
import signal
import subprocess
import sys
import time

import httpx
import pytest

from conftest import REPO
from helpers import free_url, read_jsonl

pytestmark = pytest.mark.slow


def _spawn(module, port, env):
    return subprocess.Popen([sys.executable, "-m", "uvicorn", module, "--host", "127.0.0.1",
                             "--port", str(port), "--log-level", "warning",
                             "--timeout-graceful-shutdown", "5"],
                            cwd=REPO, env={**os.environ, **env},
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _wait_health(url, proc, timeout=15):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(proc.stderr.read().decode())
        try:
            r = httpx.get(url + "/health", timeout=1)
            if r.status_code == 200:
                return r.json()
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    raise TimeoutError(url)


def _port(url):
    return int(url.rsplit(":", 1)[1])


def test_env_and_sigterm_flush(tmp_path):
    w_urls = [free_url(), free_url()]
    procs = [_spawn("fake_worker:app", _port(u), {"FAKE_TIME_SCALE": "0.01"}) for u in w_urls]
    r_url = free_url()
    log = tmp_path / "d.jsonl"
    router = None
    try:
        for u, p in zip(w_urls, procs):
            assert _wait_health(u, p)["fake"] is True
        router = _spawn("router:app", _port(r_url),
                        {"WORKERS": ",".join(w_urls), "POLICY": "ours", "ROUTER_LOG": str(log),
                         "POLICY_PARAMS": '{"tie_seed": 1}'})
        assert _wait_health(r_url, router)["policy"] == "ours"
        with httpx.Client(timeout=10) as c:
            for k in range(20):
                r = c.post(r_url + "/v1/completions",
                           json={"prompt": str(k % 4) * 64 + "%032d" % k, "max_tokens": 1, "stream": True},
                           headers={"X-Doc-Key": f"d{k % 4}", "X-Req-Id": f"r{k}", "X-Prefix-Len": "64"})
                assert r.status_code == 200
        router.send_signal(signal.SIGTERM)
        # uvicorn >= 0.29 re-raises the signal after a graceful shutdown -> -SIGTERM
        assert router.wait(10) in (0, -signal.SIGTERM)
        assert b"Traceback" not in router.stderr.read()
        rows = read_jsonl(log)
        assert sum(x["type"] == "decision" for x in rows) == 20
        with httpx.Client(timeout=5) as c:
            assert sum(c.get(u + "/debug/state").json()["received"] for u in w_urls) == 20
    finally:
        for p in procs + ([router] if router else []):
            if p.poll() is None:
                p.terminate()
                try:
                    p.wait(5)
                except subprocess.TimeoutExpired:
                    p.kill()


@pytest.mark.parametrize("env,needle", [
    ({"POLICY": "nope"}, "nope"),
    ({"WORKERS": "ftp://x"}, "ftp://x"),
    ({"POLICY_PARAMS": '{"typo": 1}'}, "typo"),
    ({"COST_MODEL": "/no/such/file.yaml"}, "/no/such/file.yaml"),
])
def test_bad_env_fails_fast(env, needle):
    p = subprocess.run([sys.executable, "-c", "import router"], cwd=REPO,
                       env={**os.environ, **env}, capture_output=True, timeout=30)
    assert p.returncode != 0
    assert needle in p.stderr.decode()
