#!/usr/bin/env bash
# scripts/day_run.sh -- owner-approved daytime batch (2026-11-20, "同意，开始跑"): E3 seed 0, then E1Q
# (P6 with the queue-aware cost model q1).  GPU 0-5, at most 2 h.
# Start under watch_batch.sh via `setsid`.  Two queues (one per group); all policies and seeds of a config
# stay in one group.  No new matrix starts after DEADLINE_EPOCH; at the deadline the running matrices are
# asked to stop gracefully (finish the current run).  
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
cd "$EE451_ROOT" || exit 2
DEADLINE_EPOCH=${DEADLINE_EPOCH:?epoch seconds}
OUT="results/stage0/day1"; mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/driver.log"; }
trap 'log "signal: stopping our process group"; trap - INT TERM HUP; kill -TERM -- -$$ 2>/dev/null; wait; exit 30' INT TERM HUP
log "day1 start; commit $(git rev-parse --short HEAD); deadline $(date -d @"$DEADLINE_EPOCH" 2>/dev/null || echo "$DEADLINE_EPOCH")"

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
E3=configs/E3.yaml; E1Q=configs/E1Q.yaml
P4=cache,ours,cacheroute,ours_replicate      # P3 P6 P7 P9 (team: P7, P9 + P3, P6 as reference)
queue_A() {
    step A $E3 tw512x16k_drift90_r0.75 0 $P4     # P9 != P7 expected (theta 100)
    step A $E3 lenmix_s1.2_w0.6_r0.5 0 $P4       # P9 != P7 expected
    step A $E1Q len8k_s0.8_r0.5 0,1,2
    step A $E1Q len8k_s0.8_r1.0 0,1,2
    step A $E1Q len8k_s0.8_r0.25 0,1,2
}
queue_B() {
    step B $E3 tw512x16k_drift90_r1.0 0 $P4      # control: both replicate
    step B $E3 lenmix_s1.2_w0.6_r1.0 0 $P4       # P9 stops at k=2, P7 k=3
    step B $E1Q len8k_s0.8_r0.75 0,1,2
    step B $E1Q len8k_s0.8_r0.1 0,1,2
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
log "day1 done"
scripts/run_matrix.sh status --group A | head -3 | tee -a "$OUT/driver.log"
scripts/run_matrix.sh status --group B | head -3 | tee -a "$OUT/driver.log"
