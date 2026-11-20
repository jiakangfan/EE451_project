#!/usr/bin/env bash
# scripts/workers.sh -- start / stop / status / health of ONE group's vLLM workers (plan 01 T7.3).
# For manual bring-up and checks (B0); experiment runs use scripts/run_one.sh, which shares lib.sh.
#
#   scripts/workers.sh start  --group A|B [--gpus 0[,1]] [--backend vllm|fake] [--dry-run]
#   scripts/workers.sh stop   --group A|B
#   scripts/workers.sh status --group A|B
#   scripts/workers.sh health --group A|B
#
# start: prints the exact commands and GPUs, runs preflight (refuses on failure), starts one worker per
#        GPU in its own process group, waits for /health, extracts KV capacity, then RETURNS with the
#        workers left running.  PIDs: logs/workers/<group>/current/pids.tsv
# stop:  signals only the process groups recorded in that pids.tsv (TERM, then KILL after 60 s).
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
# shellcheck source=lib.sh
source "$HERE/lib.sh"
cd "$EE451_ROOT" || exit 2

CMD=${1:-}; shift || true
GROUP="" SEL="" BACKEND=vllm DRY=0
while (( $# )); do
    case "$1" in
        --group) GROUP=$2; shift 2 ;;
        --gpus) SEL=$2; shift 2 ;;
        --backend) BACKEND=$2; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$GROUP" && -n "$CMD" ]] || { sed -n '2,15p' "$0"; exit 2; }
N=3; [[ -n "$SEL" ]] && N=$(awk -F, '{print NF}' <<< "$SEL")
resolve_group "$GROUP" "$N" "$SEL" || exit 2
GDIR="$LOGS_ROOT/workers/$GROUP"
CUR="$GDIR/current"

live_groups() {   # prints recorded pgids of CUR that are still ours
    local role pid pgid lstart cmd
    [[ -f "$CUR/pids.tsv" ]] || return 0
    while IFS=$'\t' read -r role pid pgid lstart cmd; do
        is_ours "$pgid" "$lstart" && echo "$role $pgid"
    done < "$CUR/pids.tsv"
}

case "$CMD" in
start)
    if [[ -n "$(live_groups)" ]]; then
        echo "group $GROUP already has running workers (see $CUR/pids.tsv); stop them first" >&2; exit 2
    fi
    announce_workers
    if (( DRY )); then echo "(dry run: nothing started)"; exit 0; fi
    "$HERE/preflight.sh" --group "$GROUP" --n "$N" ${SEL:+--gpus "$SEL"} --backend "$BACKEND" || {
        rc=$?; echo "preflight failed (rc=$rc): refusing to start anything" >&2; exit "$rc"; }
    RUN_DIR="$GDIR/$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "$RUN_DIR"
    ln -sfn "$RUN_DIR" "$CUR"
    PIDS_FILE="$RUN_DIR/pids.tsv"; MEMBERS_FILE="$RUN_DIR/members.tsv"; : > "$PIDS_FILE"
    "$PY" "$HERE/sysinfo.py" snapshot --gpus "$(join_by , "${GPUS[@]}")" --out "$RUN_DIR/pre.json"
    trap 'warn "interrupted during start: stopping what was started"; stop_groups "$STOP_TIMEOUT_S" "^worker"; exit 30' INT TERM HUP
    if ! start_workers; then
        stop_groups "$STOP_TIMEOUT_S" '^worker'
        die 12 "worker startup failed; logs in $RUN_DIR"
    fi
    trap - INT TERM HUP
    if [[ "$BACKEND" == vllm ]]; then
        kv_capacity --expect-gmu "$GPU_MEM_UTIL" --expect-revision "$MODEL_REVISION" || warn "KV/config check reported problems"
    fi
    log "workers up: group $GROUP GPUs ${GPUS[*]} ports ${PORTS[*]}; stop with: scripts/workers.sh stop --group $GROUP"
    ;;
stop)
    [[ -f "$CUR/pids.tsv" ]] || { echo "no recorded workers for group $GROUP"; exit 0; }
    RUN_DIR="$(cd "$CUR" && pwd -P)"
    PIDS_FILE="$CUR/pids.tsv"; MEMBERS_FILE="$CUR/members.tsv"
    stop_groups "$STOP_TIMEOUT_S" '^worker'
    if [[ "$BACKEND" == vllm && -f "$CUR/pre.json" ]]; then
        "$PY" "$HERE/sysinfo.py" release --gpus "$(join_by , "${GPUS[@]}")" --baseline "$CUR/pre.json" \
            --timeout "$GPU_RELEASE_TIMEOUT_S" || exit 14
    fi
    log "stopped group $GROUP"
    ;;
status)
    if [[ ! -f "$CUR/pids.tsv" ]]; then echo "no recorded workers for group $GROUP"; exit 0; fi
    while IFS=$'\t' read -r role pid pgid lstart cmd; do
        if is_ours "$pgid" "$lstart"; then st=RUNNING; else st=gone; fi
        echo "$role pgid=$pgid $st  started=$lstart"
    done < "$CUR/pids.tsv"
    ;;
health)
    for i in "${!PORTS[@]}"; do
        if body=$(curl -sf -m 3 "http://127.0.0.1:${PORTS[$i]}/health" 2>/dev/null); then
            echo "port ${PORTS[$i]} (GPU ${GPUS[$i]}): healthy ${body}"
        else
            echo "port ${PORTS[$i]} (GPU ${GPUS[$i]}): DOWN"
        fi
        curl -s -m 3 "http://127.0.0.1:${PORTS[$i]}/metrics" 2>/dev/null | grep -E '^vllm:cache_config_info' | head -1
    done
    ;;
*) echo "unknown command $CMD (start|stop|status|health)" >&2; exit 2 ;;
esac
