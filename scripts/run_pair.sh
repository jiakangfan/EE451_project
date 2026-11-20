#!/usr/bin/env bash
# scripts/run_pair.sh -- simplified interference test (PLAN 5a): the same config once alone on group A,
# then once on A and B at the same time (load phases aligned with a barrier).  Uses GPUs 0-5.
#
#   scripts/run_pair.sh [--config configs/interference.yaml] [--policy rr] [--seed 0] [--backend vllm|fake]
#
# Configs used: itf_A_alone (A), then itf_A_par (A) + itf_B_par (B) in parallel.  Prints the three P99s.
# Parallel groups are OK if P99(A_par) is within the normal re-run noise of P99(A_alone) (team decides;
# a single pair gives no noise estimate, so treat <~10% as fine and anything larger as "go single-group").
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
# shellcheck source=lib.sh
source "$HERE/lib.sh"
cd "$EE451_ROOT" || exit 2
CONFIG=configs/interference.yaml POLICY=rr SEED=0 BACKEND=vllm
while (( $# )); do
    case "$1" in
        --config) CONFIG=$2; shift 2 ;;
        --policy) POLICY=$2; shift 2 ;;
        --seed) SEED=$2; shift 2 ;;
        --backend) BACKEND=$2; shift 2 ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
common=(--config "$CONFIG" --policy "$POLICY" --seed "$SEED" --backend "$BACKEND")
log "=== interference pair: step 1 itf_A_alone on group A (GPUs ${GROUP_A_GPUS[*]}); step 2 itf_A_par on A + itf_B_par on B (GPUs ${GROUP_B_GPUS[*]}) ==="
"$HERE/run_one.sh" "${common[@]}" --name itf_A_alone --group A || { log "alone run failed (exit $?)"; exit 1; }

BAR="$LOGS_ROOT/itf/barrier_$(date -u +%Y%m%dT%H%M%SZ)"
"$HERE/run_one.sh" "${common[@]}" --name itf_A_par --group A --start-barrier "$BAR" --barrier-peers 2 &
PA=$!
"$HERE/run_one.sh" "${common[@]}" --name itf_B_par --group B --start-barrier "$BAR" --barrier-peers 2 &
PB=$!
trap 'kill -TERM $PA $PB 2>/dev/null; wait; exit 30' INT TERM HUP   # our own child run_one.sh processes
wait "$PA"; RA=$?
wait "$PB"; RB=$?
trap - INT TERM HUP
log "parallel runs: A exit $RA, B exit $RB"

if [[ "$BACKEND" == fake ]]; then ROOT="$FAKE_RESULTS_ROOT"; else ROOT="$RESULTS_ROOT"; fi
EXP=$("$PY" -c 'import sys,yaml; print(yaml.safe_load(open(sys.argv[1]))["experiment"])' "$CONFIG")
"$PY" - "$ROOT/$EXP" "$POLICY" "$SEED" <<'EOF'
import json, os, sys
sys.path.insert(0, "tools")
from calibrate import run_percentiles
d, pol, seed = sys.argv[1:]
res = {}
for n in ("itf_A_alone", "itf_A_par", "itf_B_par"):
    base = os.path.join(d, n, f"{pol}_seed{seed}")
    try:
        m = json.load(open(base + ".meta.json"))
        pc = run_percentiles(base + ".csv")
        res[n] = pc["p99"]
        t = m.get("timing", {})
        print(f"{n:12s} valid={m.get('valid')} p99={pc['p99']:.1f} ms p50={pc['p50']:.1f} ms "
              f"load {t.get('t_load_start')}..{t.get('t_load_end')}")
    except (OSError, ValueError) as e:
        print(f"{n:12s} missing ({e})")
if "itf_A_alone" in res and "itf_A_par" in res:
    print(f"A: parallel vs alone P99 change {100 * (res['itf_A_par'] / res['itf_A_alone'] - 1):+.1f}%")
if "itf_A_alone" in res and "itf_B_par" in res:
    print(f"B(par) vs A(alone) P99 difference {100 * (res['itf_B_par'] / res['itf_A_alone'] - 1):+.1f}% "
          "(includes any group-to-group difference)")
EOF
