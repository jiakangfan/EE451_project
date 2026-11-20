#!/usr/bin/env bash
# scripts/run_matrix.sh -- run config x policy x seed for ONE group, inside tmux (plan 05 T3, lean).
#
#   scripts/run_matrix.sh plan   --config configs/E1.yaml --group A [--configs 'len8k_*_r0.25,len8k_*_r0.5']
#                                [--seeds 0] [--policies rr,ll] [--backend fake] [--redo-stale]
#   scripts/run_matrix.sh start  (same arguments) [--foreground]
#   scripts/run_matrix.sh status --group A
#   scripts/run_matrix.sh stop   --group A [--now]
#
# start: prints the plan (what runs on which GPUs), then launches tmux session ee451_mx_<group> running
#        the driver (scripts/matrix.py run) and returns; output is in logs/matrix/<group>/driver.log.
#        Inside an existing tmux pane, or with --foreground, the driver runs in the current shell.
#        Each run goes through scripts/run_one.sh (preflight, fresh workers, ...).  Runs that already
#        have valid results are skipped, so `start` again resumes.
# stop:  the driver finishes the current run, then exits.  --now: SIGTERM the driver; the current run is
#        aborted and cleaned up (only its own recorded process groups).
# Static assignment: give each group its own --configs globs; all policies of a config stay in one group.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
# shellcheck source=lib.sh
source "$HERE/lib.sh"
cd "$EE451_ROOT" || exit 2

CMD=${1:-}; shift || true
GROUP="" FG=0 NOW=0 BACKEND=vllm GPUSEL=""
ARGS=()
while (( $# )); do
    case "$1" in
        --group) GROUP=$2; ARGS+=("$1" "$2"); shift 2 ;;
        --foreground) FG=1; shift ;;
        --now) NOW=1; shift ;;
        --backend) BACKEND=$2; ARGS+=("$1" "$2"); shift 2 ;;
        --gpus) GPUSEL=$2; ARGS+=("$1" "$2"); shift 2 ;;
        --redo-stale) ARGS+=("$1"); shift ;;
        --config|--configs|--seeds|--policies|--policy-params) ARGS+=("$1" "$2"); shift 2 ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$GROUP" && -n "$CMD" ]] || { sed -n '2,20p' "$0"; exit 2; }
GD="$LOGS_ROOT/matrix/$GROUP"
SESSION="ee451_mx_$GROUP"
mkdir -p "$GD"

case "$CMD" in
plan)
    exec "$PY" "$HERE/matrix.py" plan "${ARGS[@]}"
    ;;
status)
    "$PY" "$HERE/matrix.py" status --group "$GROUP"
    command -v tmux > /dev/null && tmux has-session -t "$SESSION" 2>/dev/null && echo "  tmux session $SESSION is running (tmux attach -t $SESSION)"
    exit 0
    ;;
stop)
    touch "$GD/STOP"
    echo "STOP requested for group $GROUP: the driver exits after the current run"
    if (( NOW )) && [[ -f "$GD/driver.pid" ]]; then
        pid=$(cat "$GD/driver.pid")
        if ps -o command= -p "$pid" 2>/dev/null | grep -q 'matrix.py run'; then
            echo "sending SIGTERM to driver $pid (current run will be aborted and cleaned up)"
            kill -TERM "$pid"
        else
            echo "driver pid $pid is not running"
        fi
    fi
    exit 0
    ;;
start)
    resolve_group "$GROUP" 3 "" > /dev/null || exit 2
    if [[ -n "$GPUSEL" ]]; then gpus_msg="$GPUSEL"; else gpus_msg="first n_workers of ${GPUS[*]}"; fi
    echo "=== matrix start: group $GROUP, backend $BACKEND, GPUs: $gpus_msg (ports from the group table) ==="
    "$PY" "$HERE/matrix.py" plan "${ARGS[@]}" || exit 2
    if [[ "$BACKEND" == vllm ]]; then
        echo "Every run starts vLLM workers on these GPUs after its own preflight. GPU use must be approved by the owner first."
    fi
    if (( FG )) || [[ -n "${TMUX:-}" ]]; then
        "$PY" "$HERE/matrix.py" run "${ARGS[@]}" 2>&1 | tee -a "$GD/driver.log"
        exit "${PIPESTATUS[0]}"
    fi
    command -v tmux > /dev/null || { echo "tmux not found; use --foreground" >&2; exit 2; }
    if tmux has-session -t "$SESSION" 2>/dev/null; then
        echo "tmux session $SESSION already exists; refusing (status: scripts/run_matrix.sh status --group $GROUP)" >&2
        exit 2
    fi
    q=$(printf '%q ' "$HERE/run_matrix.sh" start --foreground "${ARGS[@]}")
    tmux new-session -d -s "$SESSION" "cd $(printf '%q' "$EE451_ROOT") && $q"
    echo "started tmux session $SESSION  (attach: tmux attach -t $SESSION; detach: Ctrl-b d)"
    echo "status: scripts/run_matrix.sh status --group $GROUP    stop: scripts/run_matrix.sh stop --group $GROUP"
    ;;
*) echo "unknown command $CMD (plan|start|status|stop)" >&2; exit 2 ;;
esac
