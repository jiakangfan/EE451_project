#!/usr/bin/env bash
# scripts/e2_s05b_run.sh -- E2 512/2K/16K with Zipf 0.5 (level 0.75), P7 vs P8, seeds 0-2.  One config: all seeds/policies
# Each config stays in one group (A: 512 + 2K, B: 16K).  ~1.5 h.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
cd "$EE451_ROOT" || exit 2
DEADLINE_EPOCH=${DEADLINE_EPOCH:?epoch seconds}
OUT="results/stage0/day5"; mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/driver.log"; }
trap 'log "signal: stopping our process group"; trap - INT TERM HUP; kill -TERM -- -$$ 2>/dev/null; wait; exit 30' INT TERM HUP
log "day5 start; commit $(git rev-parse --short HEAD); deadline $(date -d @"$DEADLINE_EPOCH" 2>/dev/null || echo "$DEADLINE_EPOCH")"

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
E2=configs/E2.yaml
queue_A() { for sd in 0 1 2; do step A $E2 len512_s0.5_w0.6_r0.75 $sd; step A $E2 len2k_s0.5_w0.6_r0.75 $sd; done; }
queue_B() { for sd in 0 1 2; do step B $E2 len16k_s0.5_w0.6_r0.75 $sd; done; }
( while (( $(date +%s) < DEADLINE_EPOCH )); do sleep 30; done
  log "deadline reached: asking both matrices to stop after their current run"
  scripts/run_matrix.sh stop --group A >> "$OUT/driver.log" 2>&1
  scripts/run_matrix.sh stop --group B >> "$OUT/driver.log" 2>&1 ) &
DL=$!
queue_A & QA=$!
queue_B & QB=$!
wait "$QA"; wait "$QB"
kill "$DL" 2>/dev/null
log "day5 done"
scripts/run_matrix.sh status --group A | head -3 | tee -a "$OUT/driver.log"
scripts/run_matrix.sh status --group B | head -3 | tee -a "$OUT/driver.log"
