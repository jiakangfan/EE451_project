import os
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()
client = httpx.AsyncClient(timeout=None)
WORKERS = ["http://localhost:8001", "http://localhost:8002"]
POLICY = os.environ.get("POLICY", "rr")

next_worker = 0
in_flight = [0] * len(WORKERS)      # 每个 worker 手上正在处理几个请求

def pick_round_robin(prompt):
    global next_worker
    i = next_worker
    next_worker = (next_worker + 1) % len(WORKERS)
    return i

def pick_least_loaded(prompt):
    return in_flight.index(min(in_flight))

seen = [[] for _ in WORKERS]        # 每个 worker 收到过的 prompt，一个 worker 一个列表

def matched_chars(prompt, i):       # 这个 prompt 在第 i 个 worker 上命中多少字符
    best = 0
    for old in seen[i]:
        best = max(best, len(os.path.commonprefix([old, prompt])))
    return best        

def pick_cache_only(prompt):
    best = 0
    for i in range(len(WORKERS)):
        mi = matched_chars(prompt, i)          # worker i 命中多少
        mb = matched_chars(prompt, best) 

        if mi > mb:
            best = i
        elif mi == mb and in_flight[i] < in_flight[best]:
            best = i
    return best

PICK = {"rr": pick_round_robin, "ll": pick_least_loaded, "cache": pick_cache_only}[POLICY]

@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()
    prompt = body["prompt"]                 # 从 body 里取出 prompt
    i = PICK(prompt)
    in_flight[i] += 1
    seen[i].append(prompt)       # 记下：worker i 现在有这个 prompt 的 cache

    async def relay():
        try:
            async with client.stream("POST", WORKERS[i] + "/v1/completions", json=body) as r:
                async for chunk in r.aiter_text():
                    yield chunk
        finally:
            in_flight[i] -= 1       # 请求结束（包括中途断开）就减回去

    return StreamingResponse(relay(), media_type="text/event-stream")