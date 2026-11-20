#!/usr/bin/env bash
# scripts/night_run.sh -- owner-approved overnight queue (2026-11-20, "如果没有其他人跑就跑到早上8点吧").
# Start under watch_batch.sh via `setsid`.  Two queues (one per group); all policies and seeds of a config
# stay in one group.  No new matrix starts after DEADLINE_EPOCH; at the deadline the running matrices are
# asked to stop gracefully (finish the current run).  E3 is NOT run (needs the team's E2 decision).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
cd "$EE451_ROOT" || exit 2
DEADLINE_EPOCH=${DEADLINE_EPOCH:?epoch seconds}
OUT="results/stage0/night"; mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/driver.log"; }
trap 'log "signal: stopping our process group"; trap - INT TERM HUP; kill -TERM -- -$$ 2>/dev/null; wait; exit 30' INT TERM HUP
log "night start; commit $(git rev-parse --short HEAD); deadline $(date -d @"$DEADLINE_EPOCH" 2>/dev/null || echo "$DEADLINE_EPOCH")"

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
E1=configs/E1.yaml; E2=configs/E2.yaml
NOQ=cache,sglang,sglang_tuned,dynamo,ours     # rr/ll overload at >= 0.75 (B3 pilot): not retried there
# one config per step: a matrix that blocks (3 invalid in a row) only ends that config
queue_A() {
    step A $E1 len8k_s0.8_r0.75 0 $NOQ
    step A $E1 len8k_s0.8_r0.1 0
    step A $E1 len8k_s0.8_r0.25 0
    step A $E2 len512_s1.2_w0.6_r0.75 1,2
    step A $E2 len512_s0.8_w0.6_r0.75 0
    step A $E2 len2k_s0.8_w0.6_r0.75 0
    step A $E1 len8k_s0.8_r0.75 1,2 $NOQ
    step A $E1 len8k_s0.8_r0.1 1,2
    step A $E2 len512_s0.8_w0.6_r0.75 1,2
    step A $E2 len2k_s0.8_w0.6_r0.75 1,2
    step A $E1 len8k_s0.8_r0.25 1,2
}
queue_B() {
    step B $E1 len8k_s0.8_r0.5 0
    step B $E1 len8k_s0.8_r1.0 0
    step B $E2 len8k_s1.2_w0.6_r0.75 1,2
    step B $E2 len2k_s1.2_w0.6_r0.75 0
    step B $E2 len8k_s0.8_w0.6_r0.75 0
    step B $E1 len8k_s0.8_r0.5 1,2
    step B $E1 len8k_s0.8_r1.0 1,2 $NOQ
    step B $E2 len2k_s1.2_w0.6_r0.75 1,2
    step B $E2 len8k_s0.8_w0.6_r0.75 1,2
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
log "night done"
scripts/run_matrix.sh status --group A | head -3 | tee -a "$OUT/driver.log"
scripts/run_matrix.sh status --group B | head -3 | tee -a "$OUT/driver.log"
