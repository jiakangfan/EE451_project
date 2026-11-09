import asyncio, time, httpx

async def ttft(client, url, prompt):
    body = {"prompt": prompt, "max_tokens": 5}
    t0 = time.perf_counter()
    async with client.stream("POST", url, json=body) as r:
        async for line in r.aiter_lines():
            if line.startswith("data:"):
                return (time.perf_counter() - t0) * 1000

async def main():
    url = "http://localhost:8001/v1/completions"
    p = "x" * 64000     # 约 16K token
    async with httpx.AsyncClient(timeout=None) as client:
        print("cold:", round(await ttft(client, url, p)), "ms")
        print("hot :", round(await ttft(client, url, p)), "ms")
        a, b = await asyncio.gather(ttft(client, url, "a" * 64000), ttft(client, url, "b" * 64000))
        print("同时发两个:", round(min(a, b)), "和", round(max(a, b)), "ms")

asyncio.run(main())