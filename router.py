import os
import bisect
import random
import zlib
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()
client = httpx.AsyncClient(timeout=None)
N_WORKERS = int(os.environ.get("N_WORKERS", "2"))
WORKERS = ["http://localhost:%d" % (8001 + i) for i in range(N_WORKERS)]
POLICY = os.environ.get("POLICY", "rr")

next_worker = 0
in_flight = [0] * len(WORKERS)      # 每个 worker 手上正在处理几个请求

def pick_round_robin(prompt):
    global next_worker
    i = next_worker
    next_worker = (next_worker + 1) % len(WORKERS)
    return i

def pick_least_loaded(prompt):
    return in_flight.index(min(in_flight))

pending_tok = [0] * len(WORKERS)    # 每个 worker 排队中还没算完的 token 数

def pick_least_tokens(prompt):      # 队列按 token 算，不按请求个数算
    return pending_tok.index(min(pending_tok))

def pick_p2c(prompt):               # 随机看两个，选负载轻的那个
    a, b = random.sample(range(len(WORKERS)), 2)
    return a if in_flight[a] <= in_flight[b] else b

def pick_hash(prompt):              # 零状态：同一篇文档永远哈希到同一个 worker
    return zlib.crc32(prompt[:1024].encode()) % len(WORKERS)

seen = [[] for _ in WORKERS]        # 每个 worker 收到过的 prompt，一个 worker 一个列表

def matched_chars(prompt, i):       # 这个 prompt 在第 i 个 worker 上命中多少字符
    s = seen[i]                     # seen[i] 保持排序：公共前缀最长的一定是左右邻居之一
    j = bisect.bisect_left(s, prompt)
    best = 0
    for k in (j - 1, j):
        if 0 <= k < len(s):
            best = max(best, len(os.path.commonprefix([s[k], prompt])))
    return best

def pick_cache_only(prompt):
    best = 0
    for i in range(len(WORKERS)):
        mi = matched_chars(prompt, i)          # worker i 命中多少
        mb = matched_chars(prompt, best) 

        if mi > mb:
            best = i
        elif mi == mb and in_flight[i] < in_flight[best]:
            best = i
    return best

pending_ms = [0.0] * len(WORKERS)

def prefill_ms(n, c):
    m = n - c          # 要重新算的 token 数：n 减 c
    floor = 28 + 0.0018 * n      # 下限：28 + 0.0018 × n
    compute = 5 + 0.067 * m + 0.0000036 * (m * c + m*m / 2)    # 计算量：5 + 0.067 × m + 0.0000036 × (m × c + m² / 2)
    return max(floor, compute)       # floor 和 compute 取较大的，用 max()


def pick_ours(prompt):
    best, best_est = 0, None
    for i in range(len(WORKERS)):
        est = prefill_ms(len(prompt), matched_chars(prompt,i)) + pending_ms[i]                    # 排队时间 + 这个请求在 worker i 上的 prefill 时间
        if best_est is None or est < best_est:
            best, best_est = i, est
    return best
PICK = {"rr": pick_round_robin, "ll": pick_least_loaded, "lt": pick_least_tokens,
        "p2c": pick_p2c, "hash": pick_hash,
        "cache": pick_cache_only, "ours": pick_ours}[POLICY]

@app.post("/v1/completions")
async def completions(request: Request):
    body = await request.json()
    prompt = body["prompt"]                 # 从 body 里取出 prompt
    i = PICK(prompt)
    cost = prefill_ms(len(prompt), matched_chars(prompt, i))
    pending_ms[i] += cost
    pending_tok[i] += len(prompt)
    in_flight[i] += 1
    bisect.insort(seen[i], prompt)   # 记下：worker i 现在有这个 prompt 的 cache

    async def relay():
        done = False
        try:
            async with client.stream("POST", WORKERS[i] + "/v1/completions", json=body) as r:
                async for chunk in r.aiter_text():
                    if not done:              # 第一个 token 回来，prefill 做完了
                        pending_ms[i] -= cost
                        pending_tok[i] -= len(prompt)
                        done = True
                    yield chunk
        finally:
            if not done:                      # 出错或中途断开，也要减掉
                pending_ms[i] -= cost
                pending_tok[i] -= len(prompt)
            in_flight[i] -= 1

    return StreamingResponse(relay(), media_type="text/event-stream")