#!/usr/bin/env bash
# scripts/b0_g2_run.sh -- batch B0/G2 (GPUs 0-2, group A; plan 01 T11).  Run it under scripts/watch_batch.sh.
# Two start/stop cycles of the three workers: health, KV capacity per GPU, restart timing; in cycle 1 also
# cached_tokens on every worker, /metrics counter names and the POST /reset_prefix_cache status code.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
cd "$EE451_ROOT" || exit 2
OUT="results/stage0/G2"; mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/driver.log"; }
trap 'log "signal: stopping our workers"; scripts/workers.sh stop --group A; exit 30' INT TERM HUP
log "B0/G2 start; commit $(git rev-parse --short HEAD)"
timing="{"
for cycle in 1 2; do
    t=$(date +%s); scripts/workers.sh start --group A 2>&1 | tee -a "$OUT/driver.log"
    rc=${PIPESTATUS[0]}; ts=$(( $(date +%s) - t ))
    d="$(cd logs/workers/A/current && pwd -P)"; mkdir -p "$OUT/cycle$cycle"
    cp "$d"/*.log "$d"/*.json "$d"/*.txt "$d"/pids.tsv "$OUT/cycle$cycle/" 2>/dev/null
    log "cycle $cycle start rc=$rc t=${ts}s"
    (( rc == 0 )) || { scripts/workers.sh stop --group A; exit "$rc"; }
    for p in 8001 8002 8003; do
        echo "port $p health $(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$p/health)" | tee -a "$OUT/driver.log"
    done
    if (( cycle == 1 )); then
        for p in 8001 8002 8003; do
            CUDA_VISIBLE_DEVICES="" "$PY" -B - "$p" "$MODEL" "$OUT" <<'EOF' | tee -a "$OUT/driver.log"
import json, random, sys, httpx
port, model, out = sys.argv[1:4]
random.seed(int(port)); p = "".join(random.choices("0123456789", k=8192))
body = {"model": model, "prompt": p, "max_tokens": 1, "stream": True, "stream_options": {"include_usage": True}}
res = {}
for k in ("cold", "hot"):
    u = None
    with httpx.stream("POST", f"http://127.0.0.1:{port}/v1/completions", json=body, timeout=120) as r:
        for line in r.iter_lines():
            if line.startswith("data:") and "[DONE]" not in line:
                o = json.loads(line[5:]); u = o.get("usage") or u
    res[k] = ((u or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
ok = res["cold"] == 0 and res["hot"] == 8176
json.dump({"port": port, **res, "pass": ok}, open(f"{out}/cached_tokens_{port}.json", "w"))
print(f"port {port} cached_tokens cold={res['cold']} hot={res['hot']} {'PASS' if ok else 'FAIL'}")
EOF
        done
        curl -s http://127.0.0.1:8001/metrics | grep -E '^# (HELP|TYPE) vllm:' | awk '{print $3}' | sort -u > "$OUT/metrics_names.txt"
        echo "reset_prefix_cache POST -> $(curl -s -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:8001/reset_prefix_cache)" | tee "$OUT/reset_prefix_cache.txt" | tee -a "$OUT/driver.log"
    fi
    t=$(date +%s); scripts/workers.sh stop --group A 2>&1 | tee -a "$OUT/driver.log"; tp=$(( $(date +%s) - t ))
    log "cycle $cycle stop t=${tp}s"
    timing+="\"start${cycle}_s\": $ts, \"stop${cycle}_s\": $tp, "
done
echo "${timing%, }}" > "$OUT/restart_timing.json"
log "done: $(cat "$OUT/restart_timing.json")"
CUDA_VISIBLE_DEVICES="" "$PY" -B - "$OUT" <<'EOF' | tee -a "$OUT/driver.log"
import json, sys
out = sys.argv[1]
for c in (1, 2):
    w = json.load(open(f"{out}/cycle{c}/kv_capacity.json"))["workers"]
    kv = [x.get("kv_capacity_tokens") for x in w]
    print(f"cycle {c} KV capacity per GPU: {kv}  spread {(max(kv) - min(kv)) / max(kv) * 100:.2f}%")
EOF
