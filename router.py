import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()
WORKERS = ["http://localhost:8001", "http://localhost:8002"]
next_worker = 0

@app.post("/v1/completions")
async def completions(request: Request):
    global next_worker
    body = await request.json()

    worker = ...        # 从 WORKERS 里取第 next_worker 个
    next_worker = ...   # 加 1，到末尾后回到 0（提示：用 %）

    async def relay():
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", worker + "/v1/completions", json=body) as r:
                async for chunk in r.aiter_text():
                    yield chunk

    return StreamingResponse(relay(), media_type="text/event-stream")