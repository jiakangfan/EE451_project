#!/usr/bin/env bash
# scripts/e3_full_run.sh -- E3 with the combined version (2026-11-20, owner: combine P6 and P9, compare it
# with P7 / P8, do not run P6 / P9).  Same approved window as day_run.sh (GPU 0-5, ends 12:40 PST).
# Runs already done by day_run.sh (P3, P7 on the two-whale configs) are kept, not rerun.
# Start under watch_batch.sh via `setsid`.  Two queues (one per group); all policies and seeds of a config
# stay in one group.  No new matrix starts after DEADLINE_EPOCH; at the deadline the running matrices are
# asked to stop gracefully (finish the current run).  
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
cd "$EE451_ROOT" || exit 2
DEADLINE_EPOCH=${DEADLINE_EPOCH:?epoch seconds}
OUT="results/stage0/day1b"; mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/driver.log"; }
trap 'log "signal: stopping our process group"; trap - INT TERM HUP; kill -TERM -- -$$ 2>/dev/null; wait; exit 30' INT TERM HUP
log "day1b start; commit $(git rev-parse --short HEAD); deadline $(date -d @"$DEADLINE_EPOCH" 2>/dev/null || echo "$DEADLINE_EPOCH")"

step() {   # step GROUP CONFIG CONFIGS SEEDS [POLICIES]
    local g=$1 cfg=$2 cs=$3 seeds=$4 pol=${5:-}
    if (( $(date +%s) >= DEADLINE_EPOCH )); then log "[$g] deadline passed: skip $cfg $cs seeds $seeds"; return 0; fi
    log "[$g] start $cfg $cs seeds $seeds ${pol:+policies $pol}"
    scripts/run_matrix.sh start --foreground --config "$cfg" --group "$g" --configs "$cs" --seeds "$seeds" \
        ${pol:+--policies "$pol"} >> "$OUT/$g.log" 2>&1
    local rc=$?
    log "[$g] done $cfg $cs seeds $seeds: exit $rc"
    scripts/run_matrix.sh status --group "$g" | sed -n 2p | tee -a "$OUT/driver.log"
    return 0
}
E3=configs/E3.yaml
queue_A() {
    step A $E3 tw512x16k_drift90_r0.75 0 ours_full,cacheroute_affinity
    step A $E3 lenmix_s1.2_w0.6_r0.5 0 ours_full,cacheroute,cacheroute_affinity,cache
    step A $E3 tw512x16k_drift90_r0.75 1 ours_full,cacheroute          # extra seed if time allows
}
queue_B() {
    step B $E3 tw512x16k_drift90_r1.0 0 ours_full,cacheroute_affinity
    step B $E3 lenmix_s1.2_w0.6_r1.0 0 ours_full,cacheroute,cacheroute_affinity,cache
    step B $E3 lenmix_s1.2_w0.6_r1.0 1 ours_full,cacheroute            # extra seed if time allows
}
( while (( $(date +%s) < DEADLINE_EPOCH )); do sleep 30; done
  log "deadline reached: asking both matrices to stop after their current run"
  scripts/run_matrix.sh stop --group A >> "$OUT/driver.log" 2>&1
  scripts/run_matrix.sh stop --group B >> "$OUT/driver.log" 2>&1 ) &
DL=$!
queue_A & QA=$!
queue_B & QB=$!
wait "$QA"; wait "$QB"
kill "$DL" 2>/dev/null
log "day1b done"
scripts/run_matrix.sh status --group A | head -3 | tee -a "$OUT/driver.log"
scripts/run_matrix.sh status --group B | head -3 | tee -a "$OUT/driver.log"
