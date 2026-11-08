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

    worker = WORKERS[next_worker]    
    next_worker = (next_worker + 1) % len(WORKERS)

    async def relay():
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream("POST", worker + "/v1/completions", json=body) as r:
                async for chunk in r.aiter_text():
                    yield chunk

    return StreamingResponse(relay(), media_type="text/event-stream")
