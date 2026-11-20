#!/usr/bin/env bash
# scripts/b2_run.sh -- batch B2 = E0 calibration (one worker per group: GPU 0 and GPU 3).
# Start under watch_batch.sh via `setsid` (own process group; a stop signal is passed to the whole group and
# every run_one.sh / run_e0.sh trap stops only the process groups it recorded).
#   chain A (GPU 0): concurrency profile -> sweep 8192 -> sweep 512 -> sweep 8192 qcapfull_len
#   chain B (GPU 3): sweep 2048 -> sweep 16384
#   then: run_e0.sh kv, run_e0.sh summary
# A sweep that exits 3 ("STOP AND ASK") ends its chain; the other chain continues.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
cd "$EE451_ROOT" || exit 2
OUT="results/stage0/B2"; mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/driver.log"; }
trap 'log "signal: stopping our process group"; trap - INT TERM HUP; kill -TERM -- -$$ 2>/dev/null; wait; exit 30' INT TERM HUP
STEPS_A="${B2_STEPS_A-profile s8192 s512 full8192}"   # set-but-empty = run nothing
STEPS_B="${B2_STEPS_B-s2048 s16384}"
log "B2 start; commit $(git rev-parse --short HEAD); A: $STEPS_A; B: $STEPS_B"

chain() {   # chain GROUP STEPS...
    local g=$1; shift
    local s rc
    for s in "$@"; do
        log "[$g] $s start"
        case $s in
            profile)  scripts/run_e0.sh profile --group "$g" >> "$OUT/chain_$g.log" 2>&1 ;;
            full8192) scripts/run_e0.sh sweep --group "$g" --length 8192 --family qcapfull_len >> "$OUT/chain_$g.log" 2>&1 ;;
            s*)       scripts/run_e0.sh sweep --group "$g" --length "${s#s}" >> "$OUT/chain_$g.log" 2>&1 ;;
        esac
        rc=$?
        log "[$g] $s exit $rc"
        if (( rc == 3 )); then log "[$g] STOP AND ASK in $s: chain $g ends"; return 3; fi
        if (( rc != 0 )); then log "[$g] $s failed (exit $rc): chain $g ends"; return "$rc"; fi
    done
}
# shellcheck disable=SC2086
chain A $STEPS_A & CA=$!
# shellcheck disable=SC2086
chain B $STEPS_B & CB=$!
wait "$CA"; ra=$?; wait "$CB"; rb=$?
log "chains done: A exit $ra, B exit $rb"
scripts/run_e0.sh kv >> "$OUT/driver.log" 2>&1
scripts/run_e0.sh summary >> "$OUT/driver.log" 2>&1
tail -20 "$OUT/driver.log"
log "B2 done"
