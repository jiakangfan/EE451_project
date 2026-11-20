"""KV-cache-aware request router (plan 02). Entry point: ``uvicorn router:app``.

Environment (contract §4; plan 02 T1):
  WORKERS            comma-separated worker URLs (fallback: N_WORKERS, ports 8001+i)
  POLICY             registered policy name (default rr)
  POLICY_PARAMS      JSON object: policy params + router reserved keys (policies.base.ROUTER_PARAM_DEFAULTS)
  COST_MODEL         cost model YAML (default configs/cost_model_v0.yaml)
  ROUTER_LOG         decision log JSONL path (default router_decisions.jsonl)
  CONTROL_PERIOD_S   on_tick period in seconds (default 30)
  Q_CAP              scalar req/s per worker (required by P7-P9)
  ROUTER_LOG_DONE    1/0: also write a {"type":"done"} row per request (default 1, PLAN §6 item 10)

Request headers: X-Doc-Key, X-Req-Id, X-Prefix-Len.  The request body is forwarded byte-for-byte;
upstream status codes are passed through.  Endpoints: POST /v1/completions, GET /health,
GET /router/info.
"""
from __future__ import annotations

import asyncio
import atexit
import json
import os
import sys
import time
import traceback
import zlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Mapping

import anyio
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

import policies
from cost_model import load_cost_model
from policies.base import (Req, make_policy, make_state, overrides_on_tick, parse_q_cap,
                           route_once, split_params)

FWD_HEADERS = ("content-type", "accept", "authorization", "x-doc-key", "x-req-id", "x-prefix-len")


def _warn(msg: str) -> None:
    print(f"[router] warning: {msg}", file=sys.stderr)


# --------------------------------------------------------------------------------------------
# T1 Settings
# --------------------------------------------------------------------------------------------


def parse_workers(env: Mapping[str, str]) -> tuple[str, ...]:
    raw = (env.get("WORKERS") or "").strip()
    if raw:
        ws = [w.strip().rstrip("/") for w in raw.split(",")]
        ws = [w for w in ws if w]
        nw = env.get("N_WORKERS")
        if nw and nw.strip().isdigit() and int(nw) != len(ws):
            _warn(f"WORKERS has {len(ws)} entries but N_WORKERS={nw}; using WORKERS")
    else:
        nw = (env.get("N_WORKERS") or "2").strip()
        try:
            n = int(nw)
        except ValueError:
            raise ValueError(f"N_WORKERS must be an integer, got {nw!r}")
        ws = ["http://localhost:%d" % (8001 + i) for i in range(n)]
    if not ws:
        raise ValueError("no workers configured (WORKERS / N_WORKERS)")
    for w in ws:
        if not (w.startswith("http://") or w.startswith("https://")):
            raise ValueError(f"WORKERS entry must start with http:// or https://: {w!r}")
    if len(set(ws)) != len(ws):
        raise ValueError(f"WORKERS has duplicate entries: {ws}")
    if len(ws) not in (2, 3):
        _warn(f"{len(ws)} workers configured (experiments use 2 or 3)")
    return tuple(ws)


@dataclass(frozen=True)
class Settings:
    workers: tuple[str, ...]
    policy: str = "rr"
    params: dict = field(default_factory=dict)
    cost_model_path: str = "configs/cost_model_v0.yaml"
    router_log: str = "router_decisions.jsonl"
    control_period_s: float = 30.0
    q_cap_raw: str | None = None
    log_done: bool = True

    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings":
        raw_params = env.get("POLICY_PARAMS") or "{}"
        try:
            params = json.loads(raw_params)
        except json.JSONDecodeError as e:
            raise ValueError(f"POLICY_PARAMS is not valid JSON: {e}")
        if not isinstance(params, dict):
            raise ValueError("POLICY_PARAMS must be a JSON object")
        cps = env.get("CONTROL_PERIOD_S") or "30"
        try:
            cp = float(cps)
        except ValueError:
            raise ValueError(f"CONTROL_PERIOD_S must be a number, got {cps!r}")
        if not cp > 0:
            raise ValueError(f"CONTROL_PERIOD_S must be > 0, got {cps!r}")
        ld = (env.get("ROUTER_LOG_DONE") or "1").strip().lower()
        if ld not in ("0", "1", "true", "false"):
            raise ValueError(f"ROUTER_LOG_DONE must be 0/1, got {ld!r}")
        return cls(workers=parse_workers(env), policy=env.get("POLICY") or "rr", params=params,
                   cost_model_path=env.get("COST_MODEL") or "configs/cost_model_v0.yaml",
                   router_log=env.get("ROUTER_LOG") or "router_decisions.jsonl",
                   control_period_s=cp, q_cap_raw=env.get("Q_CAP") or None,
                   log_done=ld in ("1", "true"))


# --------------------------------------------------------------------------------------------
# T2 headers -> Req
# --------------------------------------------------------------------------------------------

F_MISSING_REQ_ID, F_MISSING_DOC_KEY, F_MISSING_PREFIX_LEN, F_BAD_PREFIX_LEN, F_PREFIX_CLIPPED = 1, 2, 4, 8, 16
FLAG_NAMES = {F_MISSING_REQ_ID: "missing_req_id", F_MISSING_DOC_KEY: "missing_doc_key",
              F_MISSING_PREFIX_LEN: "missing_prefix_len", F_BAD_PREFIX_LEN: "bad_prefix_len",
              F_PREFIX_CLIPPED: "prefix_len_clipped"}


def normalize_prompt(prompt):
    """str stays str; a list of ints becomes a tuple; anything else -> None (400)."""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in prompt):
        return tuple(prompt)
    return None


def make_req(headers: Mapping[str, str], prompt, seq: int) -> tuple[Req, int]:
    flags = 0
    n = len(prompt)
    is_str = isinstance(prompt, str)
    raw = headers.get("x-prefix-len")
    if raw is None:
        flags |= F_MISSING_PREFIX_LEN
        plen = max(0, n - 256) if is_str else 0
    else:
        s = raw.strip()
        if s.isdigit():
            plen = int(s)
            if plen > n:
                plen = n
                flags |= F_PREFIX_CLIPPED
        else:
            flags |= F_BAD_PREFIX_LEN
            plen = max(0, n - 256) if is_str else 0
    key = headers.get("x-doc-key")
    if not key:
        flags |= F_MISSING_DOC_KEY
        head = prompt[:plen] if plen > 0 else prompt[:1024]
        data = head.encode() if is_str else repr(tuple(head)).encode()
        key = "h:%08x" % zlib.crc32(data)
    rid = headers.get("x-req-id")
    if not rid:
        flags |= F_MISSING_REQ_ID
        rid = "auto-%08d" % seq
    return Req(req_id=rid, key=key, n=n, prefix_len=plen, prompt=prompt), flags


# --------------------------------------------------------------------------------------------
# T7 decision logger (buffered; disk I/O on a single worker thread)
# --------------------------------------------------------------------------------------------


class _Stat:
    __slots__ = ("n", "sum", "max")

    def __init__(self):
        self.n, self.sum, self.max = 0, 0.0, 0.0

    def add(self, x: float) -> None:
        self.n += 1
        self.sum += x
        if x > self.max:
            self.max = x

    def as_dict(self) -> dict:
        return {"mean": round(self.sum / self.n, 2) if self.n else None, "max": round(self.max, 2), "n": self.n}


class DecisionLogger:
    def __init__(self, path: str, flush_interval_s: float = 1.0, flush_lines: int = 256):
        self.path = path
        self.flush_interval_s = flush_interval_s
        self.flush_lines = flush_lines
        self._buf: list[str] = []
        self._f = None
        self._ex: ThreadPoolExecutor | None = None
        self._task: asyncio.Task | None = None
        self._wake: asyncio.Event | None = None
        self.lines_written = 0
        self.log_us = _Stat()

    def open(self) -> None:
        d = os.path.dirname(os.path.abspath(self.path))
        os.makedirs(d, exist_ok=True)
        self._f = open(self.path, "w", encoding="utf-8")
        self._ex = ThreadPoolExecutor(max_workers=1, thread_name_prefix="router-log")
        self._wake = asyncio.Event()
        self._task = asyncio.get_running_loop().create_task(self._flusher())
        atexit.register(self._atexit)

    def write(self, rec: dict) -> None:
        t0 = time.perf_counter_ns()
        self._buf.append(json.dumps(rec, separators=(",", ":")))
        self.log_us.add((time.perf_counter_ns() - t0) / 1000)
        if len(self._buf) >= self.flush_lines and self._wake is not None:
            self._wake.set()

    def _write(self, lines: list[str]) -> None:
        self._f.write("\n".join(lines) + "\n")
        self._f.flush()
        self.lines_written += len(lines)

    async def _flusher(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            try:
                await asyncio.wait_for(self._wake.wait(), self.flush_interval_s)
            except asyncio.TimeoutError:
                pass
            self._wake.clear()
            if self._buf:
                lines, self._buf = self._buf, []
                await loop.run_in_executor(self._ex, self._write, lines)

    async def aclose(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
        if self._ex is not None:
            self._ex.shutdown(wait=True)  # let an in-progress batch finish (keeps order)
            self._ex = None
        self._close_sync()

    def _close_sync(self) -> None:
        if self._f is None:
            return
        if self._buf:
            lines, self._buf = self._buf, []
            self._write(lines)
        self._f.flush()
        try:
            os.fsync(self._f.fileno())
        except OSError:
            pass
        self._f.close()
        self._f = None

    def _atexit(self) -> None:
        try:
            self._close_sync()
        except Exception:
            pass


# --------------------------------------------------------------------------------------------
# T6.2 streaming relay with deterministic cleanup
# --------------------------------------------------------------------------------------------


class RelayResponse(StreamingResponse):
    def __init__(self, up: httpx.Response, ticket, state, on_first, **kw):
        self._up, self._ticket, self._state, self._on_first = up, ticket, state, on_first
        super().__init__(self._relay(), **kw)

    async def _relay(self):
        first = True
        async for chunk in self._up.aiter_bytes():
            if not chunk:
                continue
            if first:
                first = False
                self._state.first_token(self._ticket)
                self._on_first()
            yield chunk

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._state.finish(self._ticket)  # synchronous, idempotent, before any await
            with anyio.CancelScope(shield=True):
                await self._up.aclose()


# --------------------------------------------------------------------------------------------
# App factory
# --------------------------------------------------------------------------------------------


def create_app(settings: Settings) -> FastAPI:
    cost = load_cost_model(settings.cost_model_path)
    n = len(settings.workers)
    router_params, policy_params = split_params(settings.policy, settings.params)
    q_cap = parse_q_cap(settings.q_cap_raw)
    state = make_state(n, cost, router_params)
    policy = make_policy(settings.policy, n_workers=n, params=settings.params, cost=cost,
                         control_period_s=settings.control_period_s, q_cap=q_cap)
    if router_params["cache_model"] == "lru" and router_params["kv_capacity_tokens"] is None:
        _warn("kv_capacity_tokens not set: cache-hit estimator never evicts")
    has_tick = overrides_on_tick(policy)
    logger = DecisionLogger(settings.router_log)
    counters = {k: 0 for k in FLAG_NAMES.values()}
    counters.update(requests=0, decisions=0, bad_request=0, policy_errors=0,
                    upstream_errors=0, tick_errors=0, control_rows=0)
    status_counts: dict[str, int] = {}
    parse_us, decision_us = _Stat(), _Stat()
    warned: set[str] = set()
    rt = {"seq": 0, "client": None, "ticker": None, "first_arrival": None}

    async def ticker(m_first: float) -> None:
        T = settings.control_period_s
        k = 1
        while True:
            await asyncio.sleep(max(0.0, m_first + k * T - time.monotonic()))
            now = time.time()
            try:
                rec = policy.on_tick(state, now)
                if rec is not None:
                    rec.setdefault("type", "control")
                    rec.setdefault("ts", now)
                    rec.setdefault("policy", policy.name)
                    logger.write(rec)
                    counters["control_rows"] += 1
            except Exception:
                counters["tick_errors"] += 1
                traceback.print_exc()
            k += 1

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.open()
        rt["client"] = httpx.AsyncClient(
            timeout=httpx.Timeout(None),
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=100))
        try:
            yield
        finally:
            t = rt["ticker"]
            if t is not None:
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
            await logger.aclose()
            await rt["client"].aclose()

    app = FastAPI(lifespan=lifespan)
    app.state.settings = settings
    app.state.rs = state
    app.state.policy = policy
    app.state.logger = logger
    app.state.counters = counters
    app.state.rt = rt

    def bad_request(msg: str) -> JSONResponse:
        counters["bad_request"] += 1
        return JSONResponse({"error": {"message": msg, "type": "router_bad_request"}}, status_code=400)

    @app.post("/v1/completions")
    async def completions(request: Request):
        raw = await request.body()
        t_arrive = time.perf_counter()
        p0 = time.perf_counter_ns()
        try:
            body = json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            return bad_request(f"body is not valid JSON: {e}")
        if not isinstance(body, dict):
            return bad_request("body must be a JSON object")
        prompt = normalize_prompt(body.get("prompt"))
        if prompt is None:
            return bad_request("'prompt' must be a string or a list of token ids")
        req, flags = make_req(request.headers, prompt, rt["seq"])
        rt["seq"] += 1
        counters["requests"] += 1
        for bit, nm in FLAG_NAMES.items():
            if flags & bit:
                counters[nm] += 1
                if nm not in warned:
                    warned.add(nm)
                    _warn(f"request without valid header ({nm}); falling back")
        parse_us.add((time.perf_counter_ns() - p0) / 1000)

        # ---- atomic region: no await until the decision row is written ----
        now = time.time()
        try:
            ticket, rec = route_once(state, policy, req, now)
        except Exception as e:
            counters["policy_errors"] += 1
            traceback.print_exc()
            return JSONResponse({"error": {"message": f"policy error: {e!r}", "type": "router_policy_error"}},
                                status_code=500)
        w = ticket.worker
        decision_us.add(rec["decision_us"])
        logger.write(rec)
        counters["decisions"] += 1
        if has_tick and rt["ticker"] is None:
            rt["first_arrival"] = now
            rt["ticker"] = asyncio.get_running_loop().create_task(ticker(time.monotonic()))
        # ---- end atomic region ----

        def log_done(status: int, ttft_ms):
            status_counts[str(status)] = status_counts.get(str(status), 0) + 1
            if settings.log_done:
                logger.write({"type": "done", "req_id": req.req_id, "worker": w,
                              "ttft_router_ms": ttft_ms, "status": status})

        fwd = {k: request.headers[k] for k in FWD_HEADERS if k in request.headers}
        fwd.setdefault("content-type", "application/json")
        client: httpx.AsyncClient = rt["client"]
        try:
            up_req = client.build_request("POST", settings.workers[w] + "/v1/completions",
                                          content=raw, headers=fwd)
            up = await client.send(up_req, stream=True)
        except (httpx.HTTPError, OSError) as e:
            state.finish(ticket)
            counters["upstream_errors"] += 1
            log_done(502, None)
            return JSONResponse({"error": {"message": f"{type(e).__name__}: {e}",
                                           "type": "router_upstream_error", "worker": w}},
                                status_code=502, headers={"X-Router-Worker": str(w)})
        except BaseException:
            state.finish(ticket)
            raise

        def on_first():
            log_done(up.status_code, round((time.perf_counter() - t_arrive) * 1000, 3))

        return RelayResponse(up, ticket, state, on_first, status_code=up.status_code,
                             media_type=up.headers.get("content-type", "text/event-stream"),
                             headers={"X-Router-Worker": str(w)})

    @app.get("/health")
    async def health():
        return {"ok": True, "policy": policy.name, "n_workers": n}

    @app.get("/router/info")
    async def info():
        return {
            "workers": list(settings.workers),
            "policy": policy.name,
            "policy_params": policy_params,
            "router_params": router_params,
            "params_raw": settings.params,
            "cost_model": cost.describe(),
            "cache_model": state.cache.describe(),
            "control_period_s": settings.control_period_s,
            "q_cap": q_cap,
            "router_log": os.path.abspath(settings.router_log),
            "log_done": settings.log_done,
            "has_ticker": has_tick,
            "ticker_started": rt["ticker"] is not None,
            "first_arrival_ts": rt["first_arrival"],
            "counters": counters,
            "status_counts": status_counts,
            "parse_us": parse_us.as_dict(),
            "decision_us": decision_us.as_dict(),
            "log_us": logger.log_us.as_dict(),
            "registered_policies": sorted(policies.REGISTRY),
            "policy_import_errors": dict(policies.IMPORT_ERRORS),
            "state": state.snapshot(),
        }

    return app


app = create_app(Settings.from_env())
