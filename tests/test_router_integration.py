"""Router + in-process fake workers over real HTTP. Logic checks only; no latency numbers."""
import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

import fake_worker
import policies
from helpers import free_url, read_jsonl, serve, stop, wait_until
from policies.base import Policy, register
from router import Settings, create_app

pytestmark = pytest.mark.anyio

DECISION_KEYS = {"type", "ts", "req_id", "key", "policy", "worker", "n", "matched", "est",
                 "in_flight", "pending_ms", "decision_us"}


@register("_test_probe")
class _Probe(Policy):
    def __init__(self, ctx):
        super().__init__(ctx)
        self.k = 0

    def pick(self, req, state, now):
        return 0

    def on_tick(self, state, now):
        self.k += 1
        return {"period": self.k}


class Cluster:
    def __init__(self):
        self.servers = []
        self.workers = []   # (url, app)
        self.router_url = None
        self.router_app = None
        self.log = None

    async def add_fake(self, n=1, **cfg):
        cfg.setdefault("time_scale", 0.01)
        for _ in range(n):
            app = fake_worker.create_app(fake_worker.FakeCfg(**cfg))
            s, t, p = await serve(app)
            self.servers.append((s, t))
            self.workers.append((f"http://127.0.0.1:{p}", app))

    async def add_app(self, app):
        s, t, p = await serve(app)
        self.servers.append((s, t))
        self.workers.append((f"http://127.0.0.1:{p}", app))

    async def start_router(self, tmp_path, policy="rr", params=None, urls=None, **kw):
        self.log = tmp_path / "decisions.jsonl"
        st = Settings(workers=tuple(urls or [u for u, _ in self.workers]), policy=policy,
                      params=params or {}, router_log=str(self.log), **kw)
        self.router_app = create_app(st)
        s, t, p = await serve(self.router_app)
        self._router = (s, t)
        self.router_url = f"http://127.0.0.1:{p}"
        return self.router_app

    async def stop_router(self):
        await stop(*self._router)
        self._router = None

    async def close(self):
        if getattr(self, "_router", None):
            await self.stop_router()
        for s, t in self.servers:
            await stop(s, t)

    @property
    def rs(self):
        return self.router_app.state.rs


@pytest.fixture
async def cluster():
    c = Cluster()
    yield c
    await c.close()


def body(prompt, max_tokens=1, **extra):
    d = {"model": "m", "prompt": prompt, "max_tokens": max_tokens, "stream": True}
    d.update(extra)
    return d


def hdrs(key, rid, plen):
    return {"X-Doc-Key": key, "X-Req-Id": rid, "X-Prefix-Len": str(plen)}


DOC = {k: str(k) * 128 for k in range(5)}


async def post(client, url, prompt, key=None, rid=None, plen=None, **kw):
    h = hdrs(key, rid, plen) if key is not None else {}
    return await client.post(url + "/v1/completions", json=body(prompt, **kw), headers=h)


@pytest.mark.parametrize("n", [2, 3])
async def test_forward_n_workers(cluster, tmp_path, n):
    await cluster.add_fake(n)
    await cluster.start_router(tmp_path, "rr")
    async with httpx.AsyncClient(timeout=10) as c:
        for k in range(12):
            r = await post(c, cluster.router_url, DOC[k % 5] + "q" * 32, f"d{k % 5}", f"r{k}", 128)
            assert r.status_code == 200
            assert r.headers["x-router-worker"] == str(k % n)
            assert r.text.startswith("data: ") and r.text.endswith("data: [DONE]\n\n")
    assert [len(app.state.fw.received) for _, app in cluster.workers] == [12 // n] * n


async def test_body_bytes_untouched(cluster, tmp_path):
    await cluster.add_fake(1)
    await cluster.start_router(tmp_path, "ours")
    raw = ('{ "max_tokens":1,  "prompt" : "1234567890\\u4e2d", "temperature": 0.0, '
           '"stream_options": {"include_usage": true}, "stream": true , "model":"m"}').encode()
    async with httpx.AsyncClient(timeout=10) as c:
        r = await c.post(cluster.router_url + "/v1/completions", content=raw,
                         headers={"content-type": "application/json", **hdrs("d", "r1", 8)})
    assert r.status_code == 200
    got = cluster.workers[0][1].state.fw.received[-1]
    assert got["body"] == raw
    for h, v in (("content-type", "application/json"), ("x-doc-key", "d"), ("x-req-id", "r1"),
                 ("x-prefix-len", "8")):
        assert got["headers"][h] == v
    assert '"usage"' in r.text and '"cached_tokens"' in r.text


async def test_missing_headers_fallback(cluster, tmp_path):
    await cluster.add_fake(2)
    app = await cluster.start_router(tmp_path, "rr")
    async with httpx.AsyncClient(timeout=10) as c:
        r = await post(c, cluster.router_url, DOC[0] + "q" * 300)
        assert r.status_code == 200
        info = (await c.get(cluster.router_url + "/router/info")).json()
    for k in ("missing_req_id", "missing_doc_key", "missing_prefix_len"):
        assert info["counters"][k] == 1
    await cluster.stop_router()
    rec = [x for x in read_jsonl(cluster.log) if x["type"] == "decision"][0]
    assert rec["req_id"].startswith("auto-") and rec["key"].startswith("h:")


async def test_bad_request(cluster, tmp_path):
    await cluster.add_fake(1)
    await cluster.start_router(tmp_path, "rr")
    async with httpx.AsyncClient(timeout=10) as c:
        r1 = await c.post(cluster.router_url + "/v1/completions", content=b"not json")
        r2 = await c.post(cluster.router_url + "/v1/completions", json={"prompt": [1.5, "x"], "max_tokens": 1})
    assert r1.status_code == 400 and r2.status_code == 400
    assert cluster.workers[0][1].state.fw.received == []
    assert cluster.rs.in_flight == [0]
    await cluster.stop_router()
    assert read_jsonl(cluster.log) == []


async def test_state_lifecycle(cluster, tmp_path):
    await cluster.add_fake(2)
    await cluster.start_router(tmp_path, "rr")
    fw = cluster.workers[0][1].state.fw
    fw.hold_prefill, fw.hold_decode = asyncio.Event(), asyncio.Event()
    prompt = DOC[1] + "q" * 32
    async with httpx.AsyncClient(timeout=10) as c:
        task = asyncio.create_task(post(c, cluster.router_url, prompt, "d1", "r1", 128))
        await wait_until(lambda: fw.started == 1)
        rs = cluster.rs
        assert rs.in_flight == [1, 0] and rs.pending_tok[0] == len(prompt)
        assert rs.pending_ms[0] == rs.cost.prefill_ms(len(prompt), 0)
        fw.hold_prefill.set()
        await wait_until(lambda: rs.pending_cnt[0] == 0)
        assert rs.pending_ms[0] == 0.0 and rs.in_flight[0] == 1
        fw.hold_decode.set()
        r = await task
        assert r.status_code == 200
        await wait_until(lambda: rs.in_flight == [0, 0])
    assert rs.pending_ms == [0.0, 0.0] and rs.pending_tok == [0, 0]


def _stub_app(mode):
    app = FastAPI()

    @app.post("/v1/completions")
    async def comp():
        if mode == "http500":
            return JSONResponse({"error": "boom"}, status_code=500)

        async def gen():
            if mode == "drop_after_first":
                yield b"data: {}\n\n"
            raise RuntimeError("drop")
        return StreamingResponse(gen(), media_type="text/event-stream")
    return app


async def test_upstream_500_passthrough(cluster, tmp_path):
    await cluster.add_app(_stub_app("http500"))
    await cluster.start_router(tmp_path, "rr")
    async with httpx.AsyncClient(timeout=10) as c:
        r = await post(c, cluster.router_url, DOC[0], "d", "r1", 64)
    assert r.status_code == 500 and r.json() == {"error": "boom"}
    await wait_until(lambda: cluster.rs.in_flight == [0])
    await cluster.stop_router()
    rows = read_jsonl(cluster.log)
    assert sum(x["type"] == "decision" for x in rows) == 1
    assert [x["status"] for x in rows if x["type"] == "done"] == [500]


@pytest.mark.parametrize("mode", ["drop_before_first", "drop_after_first"])
async def test_upstream_drop(cluster, tmp_path, mode):
    await cluster.add_app(_stub_app(mode))
    await cluster.add_fake(1)
    await cluster.start_router(tmp_path, "rr")
    async with httpx.AsyncClient(timeout=10) as c:
        try:
            await post(c, cluster.router_url, DOC[0], "d", "r1", 64)
        except httpx.HTTPError:
            pass
        await wait_until(lambda: cluster.rs.in_flight == [0, 0])
        r = await post(c, cluster.router_url, DOC[0], "d", "r2", 64)   # rr -> worker 1
        assert r.status_code == 200
    assert cluster.rs.pending_ms == [0.0, 0.0]


async def test_upstream_unreachable(cluster, tmp_path):
    await cluster.add_fake(1)
    await cluster.start_router(tmp_path, "rr", urls=[free_url(), cluster.workers[0][0]])
    async with httpx.AsyncClient(timeout=10) as c:
        r = await post(c, cluster.router_url, DOC[0], "d", "r1", 64)
        assert r.status_code == 502
        assert cluster.rs.in_flight == [0, 0] and cluster.rs.pending_ms == [0.0, 0.0]
        r = await post(c, cluster.router_url, DOC[0], "d", "r2", 64)
        assert r.status_code == 200
    await cluster.stop_router()
    assert sum(x["type"] == "decision" for x in read_jsonl(cluster.log)) == 2


async def test_client_disconnect(cluster, tmp_path):
    await cluster.add_fake(1)
    await cluster.start_router(tmp_path, "rr")
    async with httpx.AsyncClient(timeout=10) as c:
        async with c.stream("POST", cluster.router_url + "/v1/completions",
                            json=body(DOC[0], max_tokens=200), headers=hdrs("d", "r1", 64)) as r:
            async for line in r.aiter_lines():
                if line.startswith("data:"):
                    break
    await wait_until(lambda: cluster.rs.in_flight == [0], timeout=3)
    assert cluster.rs.pending_ms == [0.0]


async def test_log_count_schema_and_done_rows(cluster, tmp_path):
    await cluster.add_fake(3)
    await cluster.start_router(tmp_path, "ours")
    async with httpx.AsyncClient(timeout=10) as c:
        rs = await asyncio.gather(*(post(c, cluster.router_url, DOC[k % 5] + "%032d" % k, f"d{k % 5}",
                                         f"r{k}", 128) for k in range(50)))
        assert all(r.status_code == 200 for r in rs)
        info = (await c.get(cluster.router_url + "/router/info")).json()
    assert info["decision_us"]["n"] == 50 and info["parse_us"]["mean"] is not None
    assert info["state"]["in_flight"] == [0, 0, 0]
    await cluster.stop_router()
    rows = read_jsonl(cluster.log)
    dec = [x for x in rows if x["type"] == "decision"]
    done = [x for x in rows if x["type"] == "done"]
    assert len(dec) == 50 and len(done) == 50
    assert {x["req_id"] for x in dec} == {f"r{k}" for k in range(50)}
    for x in dec:
        assert set(x) == DECISION_KEYS
        assert all(len(x[k]) == 3 for k in ("matched", "est", "in_flight", "pending_ms"))
        assert 0 < x["decision_us"] < 1000
    assert min(dec, key=lambda x: x["ts"])["in_flight"] == [0, 0, 0]
    for x in done:
        assert set(x) == {"type", "req_id", "worker", "ttft_router_ms", "status"}
        assert x["status"] == 200 and x["ttft_router_ms"] > 0


ALL_POLICIES = sorted(p for p in policies.REGISTRY if not p.startswith("_"))


@pytest.mark.parametrize("policy", ALL_POLICIES)
async def test_est_for_every_policy(cluster, tmp_path, policy):
    await cluster.add_fake(2)
    await cluster.start_router(tmp_path, policy, q_cap_raw="1.0", control_period_s=30.0)
    cm = cluster.rs.cost
    async with httpx.AsyncClient(timeout=10) as c:
        for k in range(8):
            r = await post(c, cluster.router_url, DOC[k % 3] + "%032d" % k, f"d{k % 3}", f"r{k}", 128)
            assert r.status_code == 200
    await cluster.stop_router()
    dec = [x for x in read_jsonl(cluster.log) if x["type"] == "decision"]
    assert len(dec) == 8
    for x in dec:
        assert x["policy"] == policy
        for i in range(2):
            ref = x["pending_ms"][i] + cm.prefill_ms(x["n"], x["matched"][i], x["in_flight"][i])
            assert abs(x["est"][i] - ref) < 2e-3


async def test_tick_writes_control(cluster, tmp_path):
    await cluster.add_fake(1)
    app = await cluster.start_router(tmp_path, "_test_probe", control_period_s=0.1)
    await asyncio.sleep(0.3)
    assert app.state.rt["ticker"] is None                       # starts at first request
    async with httpx.AsyncClient(timeout=10) as c:
        await post(c, cluster.router_url, DOC[0], "d", "r1", 64)
    await asyncio.sleep(0.35)
    await cluster.stop_router()
    ctl = [x for x in read_jsonl(cluster.log) if x["type"] == "control"]
    assert len(ctl) >= 2
    assert ctl[0]["period"] == 1 and ctl[0]["policy"] == "_test_probe" and "ts" in ctl[0]


async def test_no_ticker_for_static_policies(cluster, tmp_path):
    await cluster.add_fake(1)
    app = await cluster.start_router(tmp_path, "rr", control_period_s=0.05)
    async with httpx.AsyncClient(timeout=10) as c:
        await post(c, cluster.router_url, DOC[0], "d", "r1", 64)
        h = (await c.get(cluster.router_url + "/health")).json()
    assert h == {"ok": True, "policy": "rr", "n_workers": 1}
    await asyncio.sleep(0.15)
    assert app.state.rt["ticker"] is None
    await cluster.stop_router()
    assert not [x for x in read_jsonl(cluster.log) if x["type"] == "control"]


async def test_lru_capacity_matches_fake_eviction(cluster, tmp_path):
    """Router estimate vs fake worker usage: unbounded estimator overestimates after eviction."""
    plen, q = 256, 32
    docs = {k: str(k) * plen for k in (1, 2, 3)}
    cap = 2 * (plen + q)

    async def run(params):
        c2 = Cluster()
        await c2.add_fake(1, kv_capacity_tokens=cap)
        await c2.start_router(tmp_path, "rr", params)
        out = []
        async with httpx.AsyncClient(timeout=10) as c:
            for j, k in enumerate((1, 2, 3, 1)):
                r = await post(c, c2.router_url, docs[k] + "%032d" % j, f"d{k}", f"r{j}", plen,
                               stream_options={"include_usage": True})
                usage = [json.loads(l[6:]) for l in r.text.splitlines()
                         if l.startswith("data: {") and '"usage"' in l][0]["usage"]
                out.append(usage["prompt_tokens_details"]["cached_tokens"])
        await c2.close()
        dec = [x for x in read_jsonl(c2.log) if x["type"] == "decision"]
        return [d["matched"][0] for d in dec], out

    m, a = await run({})
    assert m[3] - a[3] > 64                                     # no capacity: false hit
    m, a = await run({"kv_capacity_tokens": cap, "kv_block_tokens": 16})
    assert abs(m[3] - a[3]) <= 16
