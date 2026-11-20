#!/usr/bin/env bash
# scripts/b1_run.sh -- batch B1 (GPUs 0-5): smoke on both groups, a repeat run, an interrupt test, and the
# interference pair (MASTER_PLAN section 4, B1).  Start it under watch_batch.sh via `setsid`, so this driver
# leads its own process group: on a stop signal it signals that group (only our own descendants), and each
# run_one.sh's trap stops the worker/router groups it recorded.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
cd "$EE451_ROOT" || exit 2
OUT="results/stage0/B1"; mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/driver.log"; }
trap 'log "signal: stopping our process group"; trap - INT TERM HUP; kill -TERM -- -$$ 2>/dev/null; wait; exit 30' INT TERM HUP
STEPS=" ${B1_STEPS:-1 2 3 4} "     # e.g. B1_STEPS="3 4" to redo only the interrupt test and the pair
want() { [[ "$STEPS" == *" $1 "* ]]; }
log "B1 start (steps:$STEPS); commit $(git rev-parse --short HEAD); pgid $(ps -o pgid= $$ | tr -d " ")"

if want 1; then
log "step 1: smoke matrices (A: smoke_8k_rps2,smoke_8k_whale; B: smoke_8k_drift), policies rr,cache,cacheroute"
scripts/run_matrix.sh start --foreground --config configs/smoke.yaml --group A --configs 'smoke_8k_rps2,smoke_8k_whale' >> "$OUT/matrix_A.log" 2>&1 &
MA=$!
scripts/run_matrix.sh start --foreground --config configs/smoke.yaml --group B --configs 'smoke_8k_drift' >> "$OUT/matrix_B.log" 2>&1 &
MB=$!
wait "$MA"; ra=$?; wait "$MB"; rb=$?
log "step 1 done: matrix A rc=$ra, B rc=$rb"
scripts/run_matrix.sh status --group A | tee -a "$OUT/driver.log"
scripts/run_matrix.sh status --group B | tee -a "$OUT/driver.log"
fi

if want 2; then
log "step 2: repeat smoke_8k_rps2 / cache / seed 0 on A (separate out-root, for the workload-hash comparison)"
scripts/run_one.sh --config configs/smoke.yaml --name smoke_8k_rps2 --policy cache --seed 0 --group A \
    --out-root results/repeat >> "$OUT/repeat.log" 2>&1
log "step 2 done rc=$?"
fi

if want 3; then
log "step 3: interrupt test (SIGTERM to our own run_one.sh during the load phase)"
scripts/run_one.sh --config configs/smoke.yaml --name smoke_8k_rps2 --policy rr --seed 0 --group A \
    --out-root results/_attempts/interrupt --force >> "$OUT/interrupt.log" 2>&1 &
P=$!
for _ in $(seq 120); do grep -q "load:" "$OUT/interrupt.log" 2>/dev/null && grep -q "healthy" "$OUT/interrupt.log" && break; sleep 2; done
sleep 30
kill -TERM "$P"; wait "$P"; ri=$?
{ echo "run_one exit after SIGTERM: $ri (expect 30)"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | head -3
  echo "compute apps on any GPU: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
  echo "ports: $(ss -ltn | grep -c -E ':(8000|8001|8002|8003)\b') listening (expect 0)"; } | tee "$OUT/interrupt_check.txt" | tee -a "$OUT/driver.log"
fi

if want 4; then
log "step 4: interference pair (scripts/run_pair.sh)"
scripts/run_pair.sh >> "$OUT/pair.log" 2>&1
log "step 4 done rc=$?"
tail -8 "$OUT/pair.log" | tee -a "$OUT/driver.log"
fi
log "B1 done"
