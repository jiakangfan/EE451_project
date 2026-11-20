#!/usr/bin/env bash
# scripts/e3_more_run.sh -- replaces the E1F queue (owner 2026-11-20: figure 2 only on hot-prefix workloads; E1 has no hot doc).
# Same window (ends 12:40 PST).  More seeds for P6 (best so far), P3, P7 on the two-whale configs + P4/P5 seed 0.
# One run per step; most important first; the deadline drops the tail.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
cd "$EE451_ROOT" || exit 2
DEADLINE_EPOCH=${DEADLINE_EPOCH:?epoch seconds}
OUT="results/stage0/day1c"; mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/driver.log"; }
trap 'log "signal: stopping our process group"; trap - INT TERM HUP; kill -TERM -- -$$ 2>/dev/null; wait; exit 30' INT TERM HUP
log "day1c start; commit $(git rev-parse --short HEAD); deadline $(date -d @"$DEADLINE_EPOCH" 2>/dev/null || echo "$DEADLINE_EPOCH")"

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
    local c=tw512x16k_drift90_r0.75
    step A $E3 $c 1 ours; step A $E3 $c 1 cache
    step A $E3 $c 2 ours; step A $E3 $c 2 cache; step A $E3 $c 2 cacheroute
    step A $E3 $c 0 dynamo; step A $E3 $c 0 sglang
}
queue_B() {
    local c=tw512x16k_drift90_r1.0
    step B $E3 $c 1 ours; step B $E3 $c 1 cache; step B $E3 $c 1 cacheroute
    step B $E3 $c 2 ours; step B $E3 $c 2 cache; step B $E3 $c 2 cacheroute
    step B $E3 $c 0 dynamo; step B $E3 $c 0 sglang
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
log "day1c done"
scripts/run_matrix.sh status --group A | head -3 | tee -a "$OUT/driver.log"
scripts/run_matrix.sh status --group B | head -3 | tee -a "$OUT/driver.log"
