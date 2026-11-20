"""Cold / hot TTFT profile against ONE vLLM worker (plan 04 T9).

With no arguments it behaves like the original script: serial cold/hot pairs for
1024..16384 tokens, 5 repeats, printed as
    n i tokens cold_ms cold_cached hot_ms hot_cached
(the same format as ttft_8b_13955170.txt).  The only change is a fixed seed.

E0 concurrency profile (direct to one worker, not through the router):
    python real_ttft.py --url http://localhost:8001/v1/completions --lengths 512,2048,8192,16384 \
        --concurrency 1,2,4,8 --modes cold,hot,mixed --q-len 256 --repeats 5 --seed 0 \
        --out results/E0/profile_conc.csv

For each (n, k, rep): k new documents; `cold` burst = k requests sent at once (document + new
question); `hot` burst = the same k documents with new questions (identical resend when q_len = 0);
`mixed` (k >= 2) = 1 new document (slot 0) + k-1 of the hot documents.  --out writes one row per
request: n,q_len,conc,mode,rep,slot,send_off_ms,prompt_tokens,cached_tokens,ttft_ms
"""
import argparse
import asyncio
import json
import os
import sys
import time

import httpx
import numpy as np

URL = "http://localhost:8001/v1/completions"
MODEL = "Qwen/Qwen3-8B"
LENGTHS = [1024, 2048, 4096, 8192, 16384]
REPEATS = 5
CSV_COLS = "n,q_len,conc,mode,rep,slot,send_off_ms,prompt_tokens,cached_tokens,ttft_ms"
# RNG stream ids inside SeedSequence(seed, spawn_key=(n, k, rep, slot, stream))
S_DOC, S_Q_COLD, S_Q_HOT, S_DOC_MIXED, S_Q_MIXED = 0, 1, 2, 3, 4


def digits(seed, key, n):
    """n random digits (one digit = one token) from stream `key`."""
    if n <= 0:
        return ""
    g = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy=seed, spawn_key=tuple(key))))
    return (np.minimum(np.floor(g.random(n) * 10), 9).astype(np.uint8) + 48).tobytes().decode("ascii")


async def ttft(client, url, model, prompt):
    """Return (ttft_ms, prompt_tokens, cached_tokens, send_time)."""
    body = {"model": model, "prompt": prompt, "max_tokens": 1, "stream": True,
            "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    first, tokens, cached = None, None, None
    async with client.stream("POST", url, json=body) as r:
        async for line in r.aiter_lines():
            if not line.startswith("data:") or "[DONE]" in line:
                continue
            obj = json.loads(line[5:])
            if first is None and obj.get("choices"):
                first = (time.perf_counter() - t0) * 1000
            usage = obj.get("usage")
            if usage:
                tokens = usage["prompt_tokens"]
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return first, tokens, cached, t0


async def burst(client, url, model, prompts):
    """Send all prompts at once; return [(slot, send_off_ms, tokens, cached, ttft_ms)]."""
    t_start = time.perf_counter()
    res = await asyncio.gather(*(ttft(client, url, model, p) for p in prompts))
    return [(i, (t0 - t_start) * 1000, tok, c, f) for i, (f, tok, c, t0) in enumerate(res)]


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default=URL)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--concurrency", default=None, help="comma list, e.g. 1,2,4,8 (default: legacy serial mode)")
    ap.add_argument("--modes", default="cold,hot", help="subset of cold,hot,mixed")
    ap.add_argument("--q-len", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gap-s", type=float, default=None, help="pause between bursts (default 0 legacy, 0.5 bursts)")
    ap.add_argument("--out", default=None, help="long-format CSV, one row per request")
    a = ap.parse_args(argv)
    a.lengths = [int(x) for x in a.lengths.split(",") if x]
    a.modes = [m for m in a.modes.split(",") if m]
    bad = set(a.modes) - {"cold", "hot", "mixed"}
    if bad:
        ap.error(f"unknown modes {sorted(bad)}")
    a.legacy = a.concurrency is None and a.modes == ["cold", "hot"]
    a.conc = [int(x) for x in (a.concurrency or "1").split(",") if x]
    if a.gap_s is None:
        a.gap_s = 0.0 if a.legacy else 0.5
    return a


async def main(argv=None):
    a = parse_args(argv)
    rows = []
    limits = httpx.Limits(max_connections=max(64, 4 * max(a.conc)))
    async with httpx.AsyncClient(timeout=None, limits=limits, trust_env=False) as client:
        await ttft(client, a.url, a.model, digits(a.seed, (0,), 100))    # 第一个请求不算
        if a.legacy:
            print("n i tokens cold_ms cold_cached hot_ms hot_cached", flush=True)
        for n in a.lengths:
            for k in a.conc:
                for rep in range(a.repeats):
                    docs = [digits(a.seed, (n, k, rep, s, S_DOC), n) for s in range(k)]
                    got = {}
                    for mode in ("cold", "hot", "mixed"):
                        if mode not in a.modes or (mode == "mixed" and k < 2):
                            continue
                        if mode == "cold":
                            prompts = [d + digits(a.seed, (n, k, rep, s, S_Q_COLD), a.q_len)
                                       for s, d in enumerate(docs)]
                        elif mode == "hot":
                            prompts = [d + digits(a.seed, (n, k, rep, s, S_Q_HOT), a.q_len)
                                       for s, d in enumerate(docs)]
                        else:
                            new = digits(a.seed, (n, k, rep, 0, S_DOC_MIXED), n)
                            prompts = [new + digits(a.seed, (n, k, rep, 0, S_Q_MIXED), a.q_len)]
                            prompts += [docs[s] + digits(a.seed, (n, k, rep, s, S_Q_MIXED), a.q_len)
                                        for s in range(1, k)]
                        res = await burst(client, a.url, a.model, prompts)
                        got[mode] = res
                        for slot, off, tok, cached, f in res:
                            rows.append((n, a.q_len, k, mode, rep, slot, off, tok, cached, f))
                            if mode == "hot" and cached is not None and cached < n - 16:
                                print(f"WARNING: hot n={n} conc={k} rep={rep} slot={slot}: cached_tokens "
                                      f"{cached} < n-16 (eviction between bursts?)", file=sys.stderr)
                        if not a.legacy:
                            ms = " ".join(f"{r[4]:.1f}" for r in res)
                            cs = " ".join(str(r[3]) for r in res)
                            print(f"n={n} conc={k} rep={rep} mode={mode} ttft_ms=[{ms}] cached=[{cs}]",
                                  flush=True)
                        if a.gap_s > 0:
                            await asyncio.sleep(a.gap_s)
                    if a.legacy:
                        _, _, tok, cold_cached, cold = got["cold"][0]
                        _, _, _, hot_cached, hot = got["hot"][0]
                        print(n, rep, tok, round(cold, 1), cold_cached, round(hot, 1), hot_cached, flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        tmp = a.out + ".tmp"
        with open(tmp, "w") as f:
            f.write(CSV_COLS + "\n")
            for (n, q, k, mode, rep, slot, off, tok, cached, ms) in rows:
                f.write(f"{n},{q},{k},{mode},{rep},{slot},{off:.3f},{tok},{cached},{ms:.3f}\n")
        os.replace(tmp, a.out)
    return rows


if __name__ == "__main__":
    asyncio.run(main())
