import asyncio, json, os
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()
SEEN = []                       # 处理过的 prompt，相当于假的 KV cache
PREFILL_LOCK = asyncio.Lock()   # 一把锁：同一时间只有一个请求能做 prefill

def cached_chars(prompt):       # 和处理过的 prompt，最长相同开头有几个字符
    best = 0
    for old in SEEN:
        best = max(best, len(os.path.commonprefix([old, prompt])))
    return best

@app.get("/health")
async def health():
    return {"ok": True}

@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()
    prompt = body["prompt"]
    max_tokens = body["max_tokens"]

    async def generate():
        await asyncio.sleep(0.05)
        async with PREFILL_LOCK:
            missing_chars = len(prompt) - cached_chars(prompt)         # prompt 总字符数 减去 cached_chars(prompt)
            await asyncio.sleep(missing_chars / 4 * 0.000035)
            SEEN.append(prompt)
        for i in range(max_tokens):
            await asyncio.sleep(0.01)
            chunk = {"choices": [{"text": f" tok{i}"}]}
            yield "data: " + json.dumps(chunk) + "\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")