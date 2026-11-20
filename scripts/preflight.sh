#!/usr/bin/env bash
# scripts/preflight.sh -- READ-ONLY pre-start check for one group (plan 05 T5, plan 01 gpu_gate pre).
#
#   scripts/preflight.sh --group A|B [--gpus 0,1] [--n N] [--backend vllm|fake]
#
# Starts nothing, signals nothing.  Reports: all GPUs, the target GPUs' state, the group's ports,
# uptime/loadavg, disk, ee451_ tmux sessions, git HEAD.  Paste the output into the GPU request.
# Exit codes: 0 all clear | 11 a target GPU is busy (process, memory or utilisation) |
#             10 a port is taken | 3 nvidia-smi unusable | 2 usage error.
# It NEVER picks other GPUs or ports: if anything is taken, stop and report to the owner.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
# shellcheck source=lib.sh
source "$HERE/lib.sh"

GROUP="" SEL="" N="" BACKEND=vllm
while (( $# )); do
    case "$1" in
        --group) GROUP=$2; shift 2 ;;
        --gpus) SEL=$2; shift 2 ;;
        --n) N=$2; shift 2 ;;
        --backend) BACKEND=$2; shift 2 ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$GROUP" ]] || { echo "--group A|B is required" >&2; exit 2; }
if [[ -z "$N" ]]; then
    if [[ -n "$SEL" ]]; then N=$(awk -F, '{print NF}' <<< "$SEL"); else N=3; fi
fi
resolve_group "$GROUP" "$N" "$SEL" || exit 2

rc=0
echo "=== preflight $(ts_utc)  host=$(hostname)  user=$(id -un)  group=$GROUP  backend=$BACKEND ==="
echo "target GPUs: ${GPUS[*]}   worker ports: ${PORTS[*]}   router port: $ROUTER_PORT"

echo "--- all GPUs (index, uuid, name, mem used/total MiB, util %) ---"
if [[ "$BACKEND" == fake ]]; then
    echo "(fake backend: no GPU is used; GPU checks skipped)"
else
    if ! "${NVIDIA_SMI:-nvidia-smi}" --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu \
            --format=csv,noheader 2>&1; then
        echo "nvidia-smi failed"
    fi
    echo "--- compute processes (all GPUs) ---"
    "${NVIDIA_SMI:-nvidia-smi}" --query-compute-apps=gpu_uuid,pid,used_memory,process_name \
        --format=csv,noheader 2>&1 || true
    echo "--- target GPU check ---"
    "$PY" "$HERE/sysinfo.py" check --gpus "$(join_by , "${GPUS[@]}")"
    g=$?
    (( g != 0 )) && rc=$g
fi

echo "--- ports ---"
"$PY" "$HERE/sysinfo.py" ports --ports "$(join_by , "$ROUTER_PORT" "${PORTS[@]}")"
p=$?
(( p != 0 && rc == 0 )) && rc=$p

echo "--- load / disk ---"
uptime
load1=$("$PY" "$HERE/sysinfo.py" load1)
if awk -v l="$load1" -v w="$LOAD1_WARN" 'BEGIN{exit !(l > w)}'; then
    echo "WARN: 1-min load $load1 > $LOAD1_WARN (shared machine busy; runs may be marked disturbed)"
fi
free_gb=$(df -Pk "$EE451_ROOT" | awk 'NR==2 {printf "%d", $4/1024/1024}')
echo "disk free under repo: ${free_gb} GB"
(( free_gb < DISK_MIN_GB )) && echo "WARN: less than ${DISK_MIN_GB} GB free"

echo "--- tmux (ee451_ sessions only are ours) ---"
if command -v tmux > /dev/null; then tmux ls 2>/dev/null | grep '^ee451_' || echo "(no ee451_ sessions)"; fi

echo "--- code ---"
echo "git HEAD: $(git -C "$EE451_ROOT" rev-parse --short HEAD 2>/dev/null)  dirty files: $(git -C "$EE451_ROOT" status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
echo "vLLM: $VLLM_BIN serve $MODEL --revision $MODEL_REVISION --gpu-memory-utilization $GPU_MEM_UTIL --enable-prefix-caching --host $VLLM_HOST $VLLM_EXTRA_FLAGS"

case $rc in
    0) echo "=== PREFLIGHT OK ===" ;;
    11) echo "=== PREFLIGHT FAILED: a target GPU is in use. Do NOT switch GPUs; report to the owner. ===" ;;
    10) echo "=== PREFLIGHT FAILED: a port is taken. Do NOT switch ports; report. ===" ;;
    3) echo "=== PREFLIGHT FAILED: cannot read nvidia-smi ===" ;;
    *) echo "=== PREFLIGHT FAILED (rc=$rc) ===" ;;
esac
exit $rc
