#!/usr/bin/env bash
# scripts/e2l_run.sh -- H1 extended to long prefixes (owner 2026-11-20 "Yes, right after"; ~1.5 h on GPU 0-5).
# A: E0 q_cap sweep at 32K (GPU 0), write the result back into configs/E0.yaml (indus working tree; the
#    laptop commits the same change afterwards), then E2L 32K seeds 0-2.  If the sweep does not converge,
#    32K is skipped (needs a human decision).  B: E2L 8K and 16K seeds 0-2.  One run per step.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
cd "$EE451_ROOT" || exit 2
DEADLINE_EPOCH=${DEADLINE_EPOCH:?epoch seconds}
OUT="results/stage0/day2"; mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/driver.log"; }
trap 'log "signal: stopping our process group"; trap - INT TERM HUP; kill -TERM -- -$$ 2>/dev/null; wait; exit 30' INT TERM HUP
log "day2 start; commit $(git rev-parse --short HEAD); deadline $(date -d @"$DEADLINE_EPOCH" 2>/dev/null || echo "$DEADLINE_EPOCH")"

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
E2L=configs/E2L.yaml
PY=${PY:-python}
queue_A() {
    if (( $(date +%s) >= DEADLINE_EPOCH )); then log "[A] deadline passed: skip 32K sweep"; return 0; fi
    log "[A] start E0 q_cap sweep L=32768"
    scripts/run_e0.sh sweep --group A --length 32768 --max-runs 8 >> "$OUT/A.log" 2>&1
    local rc=$?
    log "[A] E0 sweep 32K exit $rc: $(grep -h 'RESULT\|STOP AND ASK\|max runs' "$OUT/A.log" 2>/dev/null | tail -1)"
    if (( rc != 0 )); then log "[A] 32K q_cap not settled: E2L 32K skipped (ask the team)"; return 0; fi
    scripts/run_e0.sh summary >> "$OUT/A.log" 2>&1
    "$PY" tools/calibrate.py writeback --summary results/E0/qcap_summary.json --apply >> "$OUT/A.log" 2>&1 \
        || { log "[A] writeback failed: E2L 32K skipped"; return 0; }
    log "[A] calibration q_cap now: $(grep -m1 '  q_cap:' configs/E0.yaml)"
    for sd in 0 1 2; do step A $E2L len32k_s1.2_w0.6_r0.6 $sd; done
}
queue_B() {
    for sd in 0 1 2; do
        step B $E2L len8k_s1.2_w0.6_r0.6 $sd
        step B $E2L len16k_s1.2_w0.6_r0.6 $sd
    done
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
log "day2 done"
scripts/run_matrix.sh status --group A | head -3 | tee -a "$OUT/driver.log"
scripts/run_matrix.sh status --group B | head -3 | tee -a "$OUT/driver.log"
