#!/usr/bin/env bash
# scripts/b34_run.sh -- batch B3 (pilot) or B4 (E1 seed 0) on both groups.  Start under watch_batch.sh via
# `setsid` (own process group; on a stop signal the group is signalled and each run_one.sh trap stops only
# the process groups it recorded).
#   scripts/b34_run.sh pilot   B3: A = E1 r0.75 {rr,ll} + E2 len512_s1.2 {P7,P8};
#                                  B = E2 len8k_s1.2 {P7,P8,P9} + one repeat of P7 (results/repeat/)
#   scripts/b34_run.sh e1      B4: E1 seed 0, all 7 policies.  A = r0.75 (resumes B3), r0.25; B = r0.5, r1.0
# All policies of one config run in the same group (00_contracts 6a).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
cd "$EE451_ROOT" || exit 2
MODE=${1:?pilot|e1}
OUT="results/stage0/${MODE}"; mkdir -p "$OUT"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$OUT/driver.log"; }
trap 'log "signal: stopping our process group"; trap - INT TERM HUP; kill -TERM -- -$$ 2>/dev/null; wait; exit 30' INT TERM HUP
log "$MODE start; commit $(git rev-parse --short HEAD)"
M() { scripts/run_matrix.sh start --foreground "$@"; }
R3=cacheroute,cacheroute_affinity

case $MODE in
pilot)
    ( M --config configs/E1.yaml --group A --configs len8k_s0.8_r0.75 --policies rr,ll
      M --config configs/E2.yaml --group A --configs len512_s1.2_w0.6_r0.75 --policies $R3 ) >> "$OUT/A.log" 2>&1 &
    PA=$!
    # P9 is not in E2's policy list (E3 tests it); the pilot runs it once here via run_one (warns only)
    ( M --config configs/E2.yaml --group B --configs len8k_s1.2_w0.6_r0.75 --policies $R3
      scripts/run_one.sh --config configs/E2.yaml --name len8k_s1.2_w0.6_r0.75 --policy ours_replicate --seed 0 --group B
      scripts/run_one.sh --config configs/E2.yaml --name len8k_s1.2_w0.6_r0.75 --policy cacheroute --seed 0 \
          --group B --out-root results/repeat ) >> "$OUT/B.log" 2>&1 &
    PB=$!
    ;;
e1)
    M --config configs/E1.yaml --group A --configs 'len8k_s0.8_r0.75,len8k_s0.8_r0.25' >> "$OUT/A.log" 2>&1 &
    PA=$!
    M --config configs/E1.yaml --group B --configs 'len8k_s0.8_r0.5,len8k_s0.8_r1.0' >> "$OUT/B.log" 2>&1 &
    PB=$!
    ;;
*) echo "usage: $0 pilot|e1" >&2; exit 2 ;;
esac
wait "$PA"; ra=$?; wait "$PB"; rb=$?
log "$MODE done: A exit $ra, B exit $rb"
scripts/run_matrix.sh status --group A | tail -3 | tee -a "$OUT/driver.log"
scripts/run_matrix.sh status --group B | tail -3 | tee -a "$OUT/driver.log"
