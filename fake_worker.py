"""TEST-ONLY fake vLLM worker. Never use it to produce reported numbers: its latency IS the cost
model (prefill_ms sleep behind one global lock), so any measurement on it is circular.

`uvicorn fake_worker:app` with no FAKE_* env vars behaves as before (plus /health "fake": true
and an optional usage block).  Test extensions (plan 02 T12): per-instance state via
create_app(cfg), recorded requests, hold gates, usage block, optional FIFO eviction.
"""
import asyncio, json, os
from dataclasses import dataclass
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

def cached_chars(seen, prompt):  # 和处理过的 prompt，最长相同开头有几个字符
    best = 0
    for old in seen:
        best = max(best, len(os.path.commonprefix([old, prompt])))
    return best

def prefill_ms(n, c):  # independent copy on purpose: must not follow COST_MODEL
    m = n - c          # 要重新算的 token 数：n 减 c
    floor = 28 + 0.0018 * n      # 下限：28 + 0.0018 × n
    compute = 5 + 0.067 * m + 0.0000036 * (m * c + m*m / 2)    # 计算量
    return max(floor, compute)       # floor 和 compute 取较大的，用 max()


@dataclass
class FakeCfg:
    time_scale: float = 1.0                 # FAKE_TIME_SCALE: every sleep is multiplied by this
    kv_capacity_tokens: int | None = None   # FAKE_KV_CAPACITY: None = never evict

    @classmethod
    def from_env(cls):
        cap = os.environ.get("FAKE_KV_CAPACITY")
        return cls(time_scale=float(os.environ.get("FAKE_TIME_SCALE", "1.0")),
                   kv_capacity_tokens=int(cap) if cap else None)


class FwState:
    def __init__(self, cfg):
        self.cfg = cfg
        self.seen = []                  # 处理过的 prompt，相当于假的 KV cache
        self.lock = asyncio.Lock()      # 一把锁：同一时间只有一个请求能做 prefill
        self.received = []              # [{"headers": dict, "body": bytes}]
        self.started = self.first_token = self.completed = self.aborted = 0
        self.hold_prefill = None        # asyncio.Event | None: wait before the prefill sleep
        self.hold_decode = None         # asyncio.Event | None: wait after the first token

    def remember(self, prompt):
        self.seen.append(prompt)
        cap = self.cfg.kv_capacity_tokens
        if cap is not None:
            while len(self.seen) > 1 and sum(len(p) for p in self.seen) > cap:
                self.seen.pop(0)


def create_app(cfg=None):
    cfg = cfg or FakeCfg()
    app = FastAPI()
    fw = app.state.fw = FwState(cfg)

    @app.get("/health")
    async def health():
        return {"ok": True, "fake": True}

    @app.get("/debug/state")
    async def debug_state():
        return {"started": fw.started, "first_token": fw.first_token, "completed": fw.completed,
                "aborted": fw.aborted, "received": len(fw.received)}

    @app.post("/v1/completions")
    async def completions(request: Request):
        raw = await request.body()
        fw.received.append({"headers": dict(request.headers), "body": raw})
        body = json.loads(raw)
        prompt = body["prompt"]
        max_tokens = body["max_tokens"]
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        fw.started += 1

        async def generate():
            done = False
            try:
                if fw.hold_prefill is not None:
                    await fw.hold_prefill.wait()
                async with fw.lock:
                    n = len(prompt)            # 数字 prompt 一个字符就是一个 token
                    c = cached_chars(fw.seen, prompt)
                    await asyncio.sleep(prefill_ms(n, c) / 1000 * cfg.time_scale)
                    fw.remember(prompt)
                for i in range(max_tokens):
                    if i != 0:
                        await asyncio.sleep(0.01 * cfg.time_scale)
                    chunk = {"choices": [{"text": f" tok{i}"}]}
                    yield "data: " + json.dumps(chunk) + "\n\n"
                    if i == 0:
                        fw.first_token += 1
                        if fw.hold_decode is not None:
                            await fw.hold_decode.wait()
                if include_usage:
                    usage = {"choices": [], "usage": {"prompt_tokens": n, "completion_tokens": max_tokens,
                                                      "prompt_tokens_details": {"cached_tokens": c}}}
                    yield "data: " + json.dumps(usage) + "\n\n"
                yield "data: [DONE]\n\n"
                done = True
                fw.completed += 1
            finally:
                if not done:
                    fw.aborted += 1

        return StreamingResponse(generate(), media_type="text/event-stream")

    return app


app = create_app(FakeCfg.from_env())
