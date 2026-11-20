#!/usr/bin/env bash
# scripts/b0_g1_checks.sh -- B0/G1 measurements against ONE already-running worker (plan 01 T8.3, T9, T10).
#
#   scripts/workers.sh start --group A --gpus 0        # (needs owner approval; this script starts NO worker)
#   scripts/b0_g1_checks.sh [--url http://127.0.0.1:8001] [--out results/stage0/G1] [--gpu 0] [--skip-bench]
#   scripts/workers.sh stop --group A
#
# Steps: cached_tokens cold/hot check (8192 digits) -> /metrics snapshot -> real_ttft run 1 ->
# vllm bench serve (2K/8K/16K x cold/hot, concurrency 1) -> real_ttft run 2 -> compare to the L40S profile
# and to the bench.  A read-only nvidia-smi clock sampler runs in the background; only its own PID is
# signalled at the end.  Client processes run with CUDA_VISIBLE_DEVICES="" (they never touch a GPU).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
cd "$EE451_ROOT" || exit 2
export CUDA_VISIBLE_DEVICES=""

BASE="http://127.0.0.1:8001"; OUT="results/stage0/G1"; GPU=0; BENCH=1; BENCH_SEED_BASE="${BENCH_SEED_BASE:-1000}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --url) BASE="${2%/}"; shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        --gpu) GPU="$2"; shift 2 ;;
        --skip-bench) BENCH=0; shift ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
URL="$BASE/v1/completions"
# Offline + pinned revision: the HF cache has no refs/main, so tokenizer loads by repo name fail.  Give the
# bench the snapshot directory instead (the served model name stays $MODEL).
TOK="${HF_HOME:-$HOME/.cache/huggingface}/hub/models--${MODEL//\//--}/snapshots/$MODEL_REVISION"
[[ -d "$TOK" ]] || TOK="$MODEL"
mkdir -p "$OUT/bench"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/g1.log"; }

curl -sf "$BASE/health" >/dev/null || { echo "worker at $BASE is not healthy; start it first" >&2; exit 12; }
{ echo "commit $(git rev-parse HEAD)"; echo "dirty $(git status --porcelain | wc -l)"; } > "$OUT/git.txt"
sha256sum real_ttft.py > "$OUT/real_ttft.sha256" 2>/dev/null || shasum -a 256 real_ttft.py > "$OUT/real_ttft.sha256"
log "B0/G1 checks against $BASE (GPU $GPU), out=$OUT, commit $(git rev-parse --short HEAD)"

# background clock/power sampler (read-only); remember our own PID only
SAMPLER=""
if command -v nvidia-smi >/dev/null && [[ -z "${NVIDIA_SMI:-}" ]]; then
    nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active \
        --format=csv -l 1 -i "$GPU" > "$OUT/clocks.csv" 2>&1 &
    SAMPLER=$!
fi
cleanup() { [[ -n "$SAMPLER" ]] && kill "$SAMPLER" 2>/dev/null; wait "$SAMPLER" 2>/dev/null; }
trap cleanup EXIT

# 1. cached_tokens (T8.3): same 8192-digit prompt twice
log "step 1: cached_tokens cold/hot"
"$PY" -B - "$URL" "$MODEL" "$OUT" <<'EOF' | tee -a "$OUT/g1.log"
import json, random, sys, time, httpx
url, model, out = sys.argv[1:4]
random.seed(0); p = "".join(random.choices("0123456789", k=8192))
body = {"model": model, "prompt": p, "max_tokens": 1, "stream": True, "stream_options": {"include_usage": True}}
res = {}
for k in ("cold", "hot"):
    t0 = time.perf_counter(); first = None; usage = None
    with httpx.stream("POST", url, json=body, timeout=120) as r:
        for line in r.iter_lines():
            if not line.startswith("data:") or "[DONE]" in line: continue
            o = json.loads(line[5:])
            if first is None and o.get("choices"): first = (time.perf_counter() - t0) * 1000
            if o.get("usage"): usage = o["usage"]
    res[k] = {"ttft_ms": first, "usage": usage}
    print(f"{k}: ttft_ms={first:.1f} usage={json.dumps(usage)}")
c = lambda k: ((res[k]["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
ok = c("cold") == 0 and isinstance(c("hot"), int) and c("hot") >= 8192 - 32
res["pass"] = ok
json.dump(res, open(f"{out}/cached_tokens.json", "w"), indent=1)
print("cached_tokens check:", "PASS" if ok else f"FAIL (cold={c('cold')}, hot={c('hot')})")
EOF

# 2. /metrics snapshot: KV capacity / cache config / counter names
log "step 2: /metrics snapshot"
curl -s "$BASE/metrics" > "$OUT/metrics_start.txt"
grep -E '^vllm:cache_config_info|prefix_cache|num_gpu_blocks|batched' "$OUT/metrics_start.txt" | cut -c1-400 | tee -a "$OUT/g1.log"

prefix_counters() { curl -s "$BASE/metrics" | grep -E '^vllm:(gpu_)?prefix_cache_(queries|hits)_total' ; }

# 3. real_ttft run 1 (serial legacy format, same as ttft_8b_13955170.txt)
log "step 3: real_ttft run 1"
"$PY" -B real_ttft.py --url "$URL" --model "$MODEL" > "$OUT/ttft_8b_indus_run1.txt" 2> "$OUT/ttft_run1.err"
tail -n +2 "$OUT/ttft_8b_indus_run1.txt" | awk '{c[$1]+=$4; h[$1]+=$6; k[$1]++} END{for(n in c) printf "  n=%s cold=%.1f hot=%.1f\n", n, c[n]/k[n], h[n]/k[n]}' | sort -t= -k2 -n | tee -a "$OUT/g1.log"

# 4. vllm bench serve (T10): concurrency 1, 21 prompts, output 1 token
if (( BENCH )); then
    log "step 4: vllm bench serve"
    for n in 2048 8192 16384; do
        for mode in cold hot; do
            if [[ $mode == cold ]]; then IN=$n; PRE=0; else IN=16; PRE=$((n - 16)); fi
            name="${mode}_$n"
            # distinct seed per group: with one shared seed the random prompts of different groups start with the
            # same tokens, and "cold" 8K hit ~2.3K cached tokens per request in the first G1 (51,136 hits).
            SEED=$(( BENCH_SEED_BASE + n )); [[ $mode == hot ]] && SEED=$(( SEED + 1 ))
            prefix_counters > "$OUT/bench/metrics_before_$name.txt"
            "$VLLM_BIN" bench serve --backend vllm --base-url "$BASE" --endpoint /v1/completions \
                --model "$MODEL" --tokenizer "$TOK" \
                --dataset-name random --random-input-len "$IN" --random-prefix-len "$PRE" --random-output-len 1 \
                --random-range-ratio 0 --ignore-eos --num-prompts 21 --num-warmups 1 --max-concurrency 1 \
                --request-rate inf --seed "$SEED" --percentile-metrics ttft --metric-percentiles 50,90,99 \
                --save-result --save-detailed --result-dir "$OUT/bench" --result-filename "$name.json" \
                > "$OUT/bench/$name.log" 2>&1 || log "  bench $name failed (see $OUT/bench/$name.log)"
            prefix_counters > "$OUT/bench/metrics_after_$name.txt"
            grep -E 'Median TTFT|Mean TTFT' "$OUT/bench/$name.log" | sed "s/^/  $name: /" | tee -a "$OUT/g1.log"
        done
    done
fi

# 5. real_ttft run 2
log "step 5: real_ttft run 2"
# --seed 1: real_ttft.py has a fixed seed, so a second run with seed 0 would resend run 1's prompts and its
# "cold" requests would all hit the prefix cache (seen with the fake worker).
"$PY" -B real_ttft.py --url "$URL" --model "$MODEL" --seed 1 > "$OUT/ttft_8b_indus_run2.txt" 2> "$OUT/ttft_run2.err"
curl -s "$BASE/metrics" > "$OUT/metrics_end.txt"

# 6. comparisons
log "step 6: compare with the L40S profile (tools/compare_profile.py)"
for r in 1 2; do
    echo "--- run $r" | tee -a "$OUT/g1.log"
    "$PY" -B tools/compare_profile.py ttft_8b_13955170.txt "$OUT/ttft_8b_indus_run$r.txt" 2>&1 | tee "$OUT/profile_compare_run$r.txt" | tee -a "$OUT/g1.log"
done
if (( BENCH )); then
    log "step 6b: ours vs vllm bench (median TTFT, first request dropped)"
    "$PY" -B - "$OUT" <<'EOF' | tee "$OUT/bench_compare.txt" | tee -a "$OUT/g1.log"
import json, os, statistics, sys
out = sys.argv[1]
ours = {}
for r in (1, 2):
    p = f"{out}/ttft_8b_indus_run{r}.txt"
    if not os.path.exists(p): continue
    for line in open(p):
        s = line.split()
        if len(s) != 7 or not s[0].isdigit(): continue
        ours.setdefault((int(s[0]), "cold"), []).append(float(s[3]))
        ours.setdefault((int(s[0]), "hot"), []).append(float(s[5]))
worst = 0.0; missing = 0
print(f"{'cell':>12} {'ours_ms':>8} {'bench_ms':>8} {'dev%':>6} {'bench_in_len':>12}")
for n in (2048, 8192, 16384):
    for mode in ("cold", "hot"):
        p = f"{out}/bench/{mode}_{n}.json"
        if not os.path.exists(p) or (n, mode) not in ours:
            print(f"{mode}_{n:>6}  missing"); missing += 1; continue
        d = json.load(open(p))
        t = d.get("ttfts") or []
        t = [x * 1000 if x < 50 else x for x in t[1:]]          # seconds -> ms
        if not t: print(f"{mode}_{n:>6}  no ttfts"); missing += 1; continue
        b = statistics.median(t); o = statistics.median(ours[(n, mode)])
        dev = (o - b) / b * 100; worst = max(worst, abs(dev))
        il = d.get("input_lens") or []
        print(f"{mode+'_'+str(n):>12} {o:8.1f} {b:8.1f} {dev:6.1f} {statistics.mean(il) if il else float('nan'):12.0f}")
print("bench check (|dev| <= 10% in all 6 cells):",
      f"FAIL ({missing} cells missing)" if missing else ("PASS" if worst <= 10 else f"FAIL (worst {worst:.1f}%)"))
EOF
fi
log "done; files in $OUT"
