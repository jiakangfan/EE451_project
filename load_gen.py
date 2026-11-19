import asyncio, os, time, random, sys, statistics, httpx

URL = "http://localhost:8000/v1/completions"
MODEL = "Qwen/Qwen3-8B"
NUM_DOCS = int(sys.argv[2]) if len(sys.argv) > 2 else 16   # 文档篇数，可以在命令后面指定
DOC_LEN = 8192     # 每篇文档多少 token
Q_LEN = 256        # 每个问题多少 token
NUM_REQ = 200      # 一共发多少个请求
RATE = float(os.environ.get("RATE", "4.0"))   # 平均每秒到几个请求
LABEL = sys.argv[1] if len(sys.argv) > 1 else "test"   # 这次跑的是哪种策略，只用来起文件名

random.seed(0)     # 固定随机数：每种策略收到的请求一模一样

def digits(k):
    return "".join(random.choices("0123456789", k=k))

docs = [digits(DOC_LEN) for _ in range(NUM_DOCS)]

workload = []      # 每个请求：(第几秒发出, 用哪篇文档, prompt)
t = 0.0
for _ in range(NUM_REQ):
    t += random.expovariate(RATE)      # 和上一个请求隔多久，平均 1/RATE 秒
    d = random.randrange(NUM_DOCS)     # 随机选一篇文档
    workload.append((t, d, docs[d] + digits(Q_LEN)))

print(len(workload), "requests over", round(t, 1), "s")

async def ttft(client, prompt):          # 发一个请求，返回 TTFT（毫秒）
    body = {"model": MODEL, "prompt": prompt, "max_tokens": 1, "stream": True}
    t0 = time.perf_counter()
    async with client.stream("POST", URL, json=body) as r:
        async for line in r.aiter_lines():
            if line.startswith("data:"):
                return (time.perf_counter() - t0) * 1000

async def main():
    limits = httpx.Limits(max_connections=1000)    # httpx 默认最多同时 100 个连接，调大，免得请求在本地排队
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        start = time.perf_counter()

        async def one(t, d, prompt):     # 等到第 t 秒再发
            await asyncio.sleep(start + t - time.perf_counter())
            return d, await ttft(client, prompt)

        results = await asyncio.gather(*(one(t, d, p) for t, d, p in workload))

    ttfts = [ms for d, ms in results]
    print(LABEL, "mean", round(statistics.mean(ttfts), 1),
          "p50", round(statistics.median(ttfts), 1),
          "p99", round(statistics.quantiles(ttfts, n=100)[98], 1), "ms")

    with open(f"load_{LABEL}.csv", "w") as f:       # 每个请求一行，之后画图用
        f.write("t,doc,ttft_ms\n")
        for (t, d, p), (_, ms) in zip(workload, results):
            f.write(f"{t:.3f},{d},{ms:.1f}\n")

asyncio.run(main())