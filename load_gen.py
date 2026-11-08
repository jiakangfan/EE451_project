import asyncio, time, httpx

URL = "http://localhost:8000/v1/completions"

async def send_one(client, prompt, max_tokens):
    body = {"model": "Qwen/Qwen3-1.7B", "prompt": prompt, "max_tokens": max_tokens, "stream": True}
    t0 = time.perf_counter()                     # 现在的时间：time.perf_counter()
    ttft = None
    async with client.stream("POST", URL, json=body) as r:
        async for line in r.aiter_lines():
            if line.startswith("data:") and ttft is None:
                ttft = time.perf_counter() - t0
    return ttft

async def main():
    async with httpx.AsyncClient(timeout=None) as client:
        for n in [1000, 4000, 16000]:
            ttft = await send_one(client, "a" * n, 5)
            print(n, "chars, TTFT =", round(ttft * 1000, 1), "ms")

asyncio.run(main())