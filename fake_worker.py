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

def prefill_ms(n, c):
    m = n - c          # 要重新算的 token 数：n 减 c
    floor = 28 + 0.0018 * n      # 下限：28 + 0.0018 × n
    compute = 5 + 0.067 * m + 0.0000036 * (m * c + m*m / 2)    # 计算量：5 + 0.067 × m + 0.0000036 × (m × c + m² / 2)
    return max(floor, compute)       # floor 和 compute 取较大的，用 max()

@app.get("/health")
async def health():
    return {"ok": True}

@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()
    prompt = body["prompt"]
    max_tokens = body["max_tokens"]

    async def generate():
            async with PREFILL_LOCK:
                 n = len(prompt)                    # prompt 的 token 数：数字 prompt 一个字符就是一个 token
                 c = cached_chars(prompt)               # 命中 cache 的 token 数：用 cached_chars()
                 await asyncio.sleep(prefill_ms(n,c)/1000)   # 睡 prefill_ms(n, c) 毫秒，注意 sleep 的单位是秒
                 SEEN.append(prompt)
            for i in range(max_tokens):
                if (i != 0):
                    await asyncio.sleep(0.01)
                chunk = {"choices": [{"text": f" tok{i}"}]}
                yield "data: " + json.dumps(chunk) + "\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")