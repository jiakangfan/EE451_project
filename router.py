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

def pick_round_robin():
    global next_worker
    i = next_worker
    next_worker = (next_worker + 1) % len(WORKERS)
    return i

def pick_least_loaded():
    return in_flight.index(min(in_flight))                

PICK = {"rr": pick_round_robin, "ll": pick_least_loaded}[POLICY]

@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()

    i = PICK()
    in_flight[i] += 1

    async def relay():
        try:
            async with client.stream("POST", WORKERS[i] + "/v1/completions", json=body) as r:
                async for chunk in r.aiter_text():
                    yield chunk
        finally:
            in_flight[i] -= 1       # 请求结束（包括中途断开）就减回去

    return StreamingResponse(relay(), media_type="text/event-stream")