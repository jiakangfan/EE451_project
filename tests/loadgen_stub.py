"""Tiny vLLM-like stub for load_gen / real_ttft tests (independent of router.py and fake_worker.py).

StubServer(mode=...) runs uvicorn in a background thread on a free localhost port.
Modes (per request index r taken from X-Req-Id "s<seed>-<r>", else an arrival counter):
  ok         stream one token chunk, a usage chunk, [DONE]
  fault      r % 10 == 3 -> HTTP 500;  r % 10 == 7 -> hang (never answers);  else ok
  all500     every request -> HTTP 500
  no_usage   ok but without the usage chunk
  delay      ok after `delay_s` seconds (open-loop check)
cached_tokens = longest common prefix with any earlier prompt, floored to 16 and capped at
((n - 1) // 16) * 16 (vLLM recomputes the last block of an identical resend).
"""
import asyncio
import json
import os
import socket
import threading
import time

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def make_app(server):
    app = FastAPI()

    @app.post("/v1/completions")
    async def completions(request: Request):
        raw = await request.body()
        rid = request.headers.get("x-req-id")
        with server.lock:
            idx = server.counter
            server.counter += 1
        if rid and "-" in rid:
            try:
                idx = int(rid.rsplit("-", 1)[1])
            except ValueError:
                pass
        server.received.append({"t": time.perf_counter(), "headers": dict(request.headers), "body": raw,
                                "idx": idx})
        mode = server.mode
        if mode == "all500" or (mode == "fault" and idx % 10 == 3):
            return JSONResponse({"error": "injected"}, status_code=500)
        body = json.loads(raw)
        prompt = body["prompt"]
        n = len(prompt)
        with server.lock:
            lcp = max((len(os.path.commonprefix([old, prompt])) for old in server.seen), default=0)
            server.seen.append(prompt)
        cached = min(lcp // 16 * 16, (n - 1) // 16 * 16)
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

        async def gen():
            if mode == "fault" and idx % 10 == 7:
                await asyncio.sleep(server.hang_s)
                return
            await asyncio.sleep(server.delay_s if mode == "delay" else server.base_s)
            yield "data: " + json.dumps({"choices": [{"text": "7", "index": 0}]}) + "\n\n"
            if include_usage and mode != "no_usage":
                yield "data: " + json.dumps({"choices": [], "usage": {
                    "prompt_tokens": n, "completion_tokens": 1,
                    "prompt_tokens_details": {"cached_tokens": cached}}}) + "\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app


class StubServer:
    def __init__(self, mode="ok", base_s=0.002, delay_s=1.0, hang_s=8.0):
        self.mode, self.base_s, self.delay_s, self.hang_s = mode, base_s, delay_s, hang_s
        self.received, self.seen, self.counter = [], [], 0
        self.lock = threading.Lock()
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}/v1/completions"
        cfg = uvicorn.Config(make_app(self), host="127.0.0.1", port=self.port, log_level="warning",
                             lifespan="off", timeout_graceful_shutdown=1)
        self.server = uvicorn.Server(cfg)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        t0 = time.time()
        while not self.server.started:
            if time.time() - t0 > 10:
                raise RuntimeError("stub server did not start")
            time.sleep(0.02)
        return self

    def __exit__(self, *exc):
        self.server.should_exit = True
        self.thread.join(timeout=5)
