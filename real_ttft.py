import asyncio, time, random, json, httpx

URL = "http://localhost:8001/v1/completions"
MODEL = "Qwen/Qwen3-8B"
LENGTHS = [1024, 2048, 4096, 8192, 16384]
REPEATS = 5

def make_prompt(n):   #生成n个随机数字代表n个token
    return "".join(random.choices("0123456789", k=n))

async def ttft(client, prompt):    
    body = {"model": MODEL, "prompt": prompt, "max_tokens": 1, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    first, tokens, cached = None, None, None
    async with client.stream("POST", URL, json=body) as r:
        async for line in r.aiter_lines():
            if not line.startswith("data:") or "[DONE]" in line:
                continue
            if first is None:
                first = (time.perf_counter() - t0) * 1000
            usage = json.loads(line[5:]).get("usage")
            if usage:
                tokens = usage["prompt_tokens"]
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return first, tokens, cached  #从发请求到收到第一个tooken的时间TTFT

async def main():
    async with httpx.AsyncClient(timeout=None) as client:
        await ttft(client, make_prompt(100))    # 第一个请求不算
        print("n i tokens cold_ms cold_cached hot_ms hot_cached", flush=True)
        for n in LENGTHS:
            for i in range(REPEATS):
                p = make_prompt(n)
                cold, tokens, cold_cached = await ttft(client, p)
                hot, _, hot_cached = await ttft(client, p)
                print(n, i, tokens, round(cold, 1), cold_cached, round(hot, 1), hot_cached, flush=True)

asyncio.run(main())
