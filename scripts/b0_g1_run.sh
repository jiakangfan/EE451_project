#!/usr/bin/env bash
# scripts/b0_g1_run.sh -- batch B0/G1 driver (GPU 0 only).  Needs the owner's approval for B0-G1.
#   tmux new-session -d -s ee451_b0 'scripts/b0_g1_run.sh'
# 1) start worker on GPU 0 (cold compile cache), 2) b0_g1_checks.sh, 3) stop, 4) start again (warm) to time
# a restart and re-read KV capacity, 5) stop.  tools/gpu_watch.py runs alongside: if any foreign GPU
# process appears (any GPU) or the 75-min cap is reached, it stops our workers and this driver.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
cd "$EE451_ROOT" || exit 2
OUT="results/stage0/G1"; CAP_S="${CAP_S:-4500}"
mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/driver.log"; }
STOP="scripts/workers.sh stop --group A"

CUDA_VISIBLE_DEVICES="" "$PY" -B tools/gpu_watch.py --pids-file 'logs/workers/A/*/pids.tsv' \
    --pids-file 'logs/workers/A/*/members.tsv' --driver-pid $$ --cap-s "$CAP_S" --stop-cmd "$STOP" \
    --log "$OUT/watch.log" > /dev/null 2>&1 &
WATCH=$!
trap 'log "driver got a signal: stopping our workers"; $STOP; exit 30' INT TERM HUP

copy_run() {  # copy the current worker run dir's small files into $OUT/$1
    local d; d="$(cd logs/workers/A/current && pwd -P)"
    mkdir -p "$OUT/$1"; cp "$d"/*.log "$d"/*.json "$d"/*.txt "$d"/pids.tsv "$OUT/$1/" 2>/dev/null
}

log "B0/G1 start; commit $(git rev-parse --short HEAD); watcher pid $WATCH; cap ${CAP_S}s"
nvidia-smi >> "$OUT/driver.log"

t=$(date +%s); scripts/workers.sh start --group A --gpus 0 2>&1 | tee -a "$OUT/driver.log"
rc=${PIPESTATUS[0]}; T_START1=$(( $(date +%s) - t )); copy_run start1
log "start1 rc=$rc t=${T_START1}s"
(( rc == 0 )) || { log "worker start failed"; $STOP; exit "$rc"; }

scripts/b0_g1_checks.sh --out "$OUT" --gpu 0 2>&1 | tail -n +1 > "$OUT/checks_stdout.txt"
log "checks finished (rc=${PIPESTATUS[0]})"
curl -s http://127.0.0.1:8001/metrics > "$OUT/start1/metrics_after_checks.txt"

t=$(date +%s); $STOP 2>&1 | tee -a "$OUT/driver.log"; T_STOP=$(( $(date +%s) - t ))
log "stop t=${T_STOP}s"

t=$(date +%s); scripts/workers.sh start --group A --gpus 0 2>&1 | tee -a "$OUT/driver.log"
rc=${PIPESTATUS[0]}; T_START2=$(( $(date +%s) - t )); copy_run start2
log "start2 (warm) rc=$rc t=${T_START2}s"
t=$(date +%s); $STOP 2>&1 | tee -a "$OUT/driver.log"; T_STOP2=$(( $(date +%s) - t ))
printf '{"t_start_cold_s": %s, "t_stop_s": %s, "t_start_warm_s": %s, "t_stop2_s": %s}\n' \
    "$T_START1" "$T_STOP" "$T_START2" "$T_STOP2" > "$OUT/restart_timing.json"
log "done: $(cat "$OUT/restart_timing.json")"
nvidia-smi >> "$OUT/driver.log"
kill "$WATCH" 2>/dev/null
