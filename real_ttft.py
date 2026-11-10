import asyncio, time, random, httpx

URL = "http://localhost:8001/v1/completions"
MODEL = "Qwen/Qwen3-1.7B"
LENGTHS = [1000, 4000, 16000]
REPEATS = 5

def make_prompt(n):
    return "".join(random.choices("0123456789", k=n))

async def ttft(client, prompt):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": 1, "stream": ...}
    t0 = time.perf_counter()
    async with client.stream("POST", URL, json=body) as r:
        async for line in r.aiter_lines():
            if line.startswith("data:"):
                return (time.perf_counter() - t0) * 1000

async def main():
    async with httpx.AsyncClient(timeout=None) as client:
        await ttft(client, make_prompt(100))    # 第一个请求不算
        for n in LENGTHS:
            for i in range(REPEATS):
                p = ...
                cold = await ttft(client, p)
                hot = await ttft(client, ...)
                print(n, i, round(cold, 1), round(hot, 1), flush=True)

asyncio.run(main())