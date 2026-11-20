# shellcheck shell=bash
# scripts/lib.sh -- shared bash functions for run_one.sh, workers.sh, run_e0.sh, preflight.sh.
# Callers: `set -uo pipefail`, source env.sh, then this file.
#
# Process rule (00_contracts 6a, plan 01 3.0.3-7): we only ever signal process groups that THIS tool
# created with setsid and recorded in a pids.tsv file (role, pid=pgid, start time, command).
# No pkill / killall / fuser -k / kill-by-GPU / kill-by-port / nvidia-smi --gpu-reset, ever.

# ---------------------------------------------------------------- logging
ts_utc() { date -u +%Y-%m-%dT%H:%M:%SZ; }
log() {
    local m
    m="[$(ts_utc)] $*"
    echo "$m"
    if [[ -n "${RUN_DIR:-}" && -d "${RUN_DIR:-}" ]]; then echo "$m" >> "$RUN_DIR/run.log"; fi
    return 0
}
warn() { log "WARN: $*" >&2; }
die() { local code=$1; shift; log "ERROR: $*" >&2; exit "$code"; }

# ---------------------------------------------------------------- groups
# resolve_group GROUP N [GPU_CSV]  -> sets GPUS=(..) PORTS=(..) ROUTER_PORT ; returns 2 on bad input
resolve_group() {
    local g=$1 n=$2 sel=${3:-} i j found
    local -a all_g all_p
    case "$g" in
        A) all_g=("${GROUP_A_GPUS[@]}"); all_p=("${GROUP_A_PORTS[@]}"); ROUTER_PORT=$GROUP_A_ROUTER ;;
        B) all_g=("${GROUP_B_GPUS[@]}"); all_p=("${GROUP_B_PORTS[@]}"); ROUTER_PORT=$GROUP_B_ROUTER ;;
        *) echo "unknown group '$g' (expected A or B)" >&2; return 2 ;;
    esac
    GPUS=(); PORTS=()
    if [[ -n "$sel" ]]; then
        IFS=',' read -r -a _sel <<< "$sel"
        for i in "${_sel[@]}"; do
            found=""
            for j in "${!all_g[@]}"; do
                if [[ "${all_g[$j]}" == "$i" ]]; then found=$j; fi
            done
            if [[ -z "$found" ]]; then
                echo "GPU $i does not belong to group $g (${all_g[*]}); crossing groups is not allowed" >&2
                return 2
            fi
            GPUS+=("${all_g[$found]}"); PORTS+=("${all_p[$found]}")
        done
    else
        if (( n < 1 || n > ${#all_g[@]} )); then echo "n_workers=$n does not fit group $g" >&2; return 2; fi
        GPUS=("${all_g[@]:0:n}"); PORTS=("${all_p[@]:0:n}")
    fi
    if (( ${#GPUS[@]} != n )); then
        echo "--gpus gives ${#GPUS[@]} GPU(s) but n_workers=$n" >&2; return 2
    fi
    return 0
}

join_by() { local IFS="$1"; shift; echo "$*"; }

# ---------------------------------------------------------------- process groups
proc_lstart() { ps -o lstart= -p "$1" 2>/dev/null | sed 's/^ *//; s/ *$//'; }
proc_pgid()   { ps -o pgid= -p "$1" 2>/dev/null | tr -d ' '; }

# group_alive PGID : any non-zombie process still in this process group?
group_alive() {
    ps -A -o pgid=,stat= 2>/dev/null | awk -v g="$1" '$1==g && $2 !~ /^Z/ {f=1} END {exit !f}'
}

# spawn ROLE LOGFILE CMD...  -> new session/process group (leader pid == pgid), appended to $PIDS_FILE.
# Sets SPAWNED_PID.  Uses python's os.setsid so it works on macOS (no setsid(1)) and Linux alike.
spawn() {
    local role=$1 logf=$2; shift 2
    : "${PIDS_FILE:?PIDS_FILE not set}"
    "$PY" -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' "$@" \
        > "$logf" 2>&1 < /dev/null &
    local pid=$! k pg=""
    for k in $(seq 1 30); do
        pg=$(proc_pgid "$pid")
        [[ -z "$pg" || "$pg" == "$pid" ]] && break
        sleep 0.1
    done
    if [[ -n "$pg" && "$pg" != "$pid" ]]; then
        kill -TERM "$pid" 2>/dev/null   # our direct child, never became a group leader
        echo "spawn: $role pid $pid did not become a process-group leader" >&2
        return 1
    fi
    local lstart
    lstart=$(proc_lstart "$pid")
    printf '%s\t%s\t%s\t%s\t%s\n' "$role" "$pid" "$pid" "${lstart:-gone}" "$*" >> "$PIDS_FILE"
    SPAWNED_PID=$pid
    return 0
}

# is_ours PGID LSTART : true if the recorded group still exists and is the one we started.
# Leader alive -> start time must match (guards against PID reuse).  Leader gone but group members
# left (e.g. vLLM EngineCore orphans) -> the PGID cannot have been reused while members exist.
is_ours() {
    local pgid=$1 lstart=$2 now
    now=$(proc_lstart "$pgid")
    if [[ -n "$now" ]]; then
        [[ "$now" == "$lstart" && "$(proc_pgid "$pgid")" == "$pgid" ]]
        # explicit status: a bare `return` inside a trap handler (EXIT after SIGTERM) returns the status of the
        # command run before the trap (e.g. `exit 30`), so is_ours was always false during signal cleanup and
        # run_one left its workers running (B1 interrupt test, 2026-11-20).
        return $?
    fi
    group_alive "$pgid"
}

# record_members ROLE PGID FILE : snapshot all descendants of PGID (pid, pgid, lstart) so that a child
# which left the group via setsid can still be stopped (it is still a process we started).
record_members() {
    local role=$1 root=$2 out=$3
    ps -A -o pid=,ppid=,pgid= 2>/dev/null | awk -v r="$root" '
        { pid[$1]=$1; par[$1]=$2; pg[$1]=$3 }
        END { for (p in pid) { q=p; d=0; while (q!="" && q!=0 && q!=1 && d<64) { if (q==r || pg[p]==r) { print p; break } q=par[q]; d++ } } }' |
    while read -r p; do
        printf '%s\t%s\t%s\t%s\n' "$role" "$p" "$(proc_pgid "$p")" "$(proc_lstart "$p")"
    done >> "$out"
}

# stop_groups TIMEOUT ROLE_REGEX : TERM every recorded group whose role matches, wait, then KILL.
stop_groups() {
    local timeout=$1 re=$2 role pid pgid lstart cmd
    local -a targets=()
    [[ -f "${PIDS_FILE:-}" ]] || return 0
    while IFS=$'\t' read -r role pid pgid lstart cmd; do
        [[ "$role" =~ $re ]] || continue
        if is_ours "$pgid" "$lstart"; then
            log "stop: TERM $role (pgid $pgid)"
            kill -TERM -- "-$pgid" 2>/dev/null
            targets+=("$pgid")
        fi
    done < "$PIDS_FILE"
    (( ${#targets[@]} )) || return 0
    local t0=$SECONDS alive
    while :; do
        alive=()
        for pgid in "${targets[@]}"; do group_alive "$pgid" && alive+=("$pgid"); done
        (( ${#alive[@]} == 0 )) && break
        if (( SECONDS - t0 >= timeout )); then
            for pgid in "${alive[@]}"; do
                warn "stop: pgid $pgid still alive after ${timeout}s, sending KILL"
                kill -KILL -- "-$pgid" 2>/dev/null
            done
            sleep 2
            break
        fi
        sleep 0.5
    done
    # escaped descendants (recorded by record_members): only exact pid + start-time matches
    if [[ -f "${MEMBERS_FILE:-}" ]]; then
        local mpid mpg mls
        while IFS=$'\t' read -r role mpid mpg mls; do
            [[ "$role" =~ $re ]] || continue
            if [[ -n "$mls" && "$(proc_lstart "$mpid")" == "$mls" ]]; then
                warn "stop: recorded member $mpid ($role) survived its group; TERM then KILL"
                kill -TERM "$mpid" 2>/dev/null; sleep 3
                [[ "$(proc_lstart "$mpid")" == "$mls" ]] && kill -KILL "$mpid" 2>/dev/null
            fi
        done < "$MEMBERS_FILE"
    fi
    return 0
}

# our_pgids : comma list of recorded pgids that are still ours
our_pgids() {
    local role pid pgid lstart cmd out=()
    [[ -f "${PIDS_FILE:-}" ]] || { echo ""; return; }
    while IFS=$'\t' read -r role pid pgid lstart cmd; do
        is_ours "$pgid" "$lstart" && out+=("$pgid")
    done < "$PIDS_FILE"
    join_by , "${out[@]+"${out[@]}"}"
}

# ---------------------------------------------------------------- readiness
FATAL_RE='CUDA out of memory|Address already in use|address already in use|Traceback \(most recent call last\)|Engine core initialization failed'

show_tail() {   # show_tail FILE : last 40 lines to stdout and run.log
    local t
    t=$(tail -40 "$1" 2>/dev/null | sed 's/^/    /')
    echo "$t"
    if [[ -n "${RUN_DIR:-}" && -d "${RUN_DIR:-}" ]]; then echo "$t" >> "$RUN_DIR/run.log"; fi
}

# wait_up PORT PGID LOGFILE TIMEOUT ROLE  (adapted from run_router.sl wait_up)
wait_up() {
    local port=$1 pgid=$2 logf=$3 timeout=$4 role=$5 t0=$SECONDS
    while :; do
        if ! group_alive "$pgid"; then
            log "FATAL: $role on port $port exited during startup; tail of $logf:"
            show_tail "$logf"
            return 1
        fi
        if grep -Eq "$FATAL_RE" "$logf" 2>/dev/null; then
            log "FATAL: $role on port $port logged a fatal error; tail of $logf:"
            show_tail "$logf"
            return 1
        fi
        if curl -sf -m 3 "http://127.0.0.1:$port/health" > /dev/null 2>&1; then
            log "$role on port $port healthy after $((SECONDS - t0))s"
            return 0
        fi
        if (( SECONDS - t0 > timeout )); then
            log "FATAL: $role on port $port not healthy after ${timeout}s; tail of $logf:"
            show_tail "$logf"
            return 1
        fi
        sleep 2
    done
}

# ---------------------------------------------------------------- workers
# worker_cmd GPU PORT -> sets WCMD array
worker_cmd() {
    local gpu=$1 port=$2
    if [[ "${BACKEND:-vllm}" == fake ]]; then
        WCMD=(env)
        [[ -n "${FAKE_TIME_SCALE:-}" ]] && WCMD+=("FAKE_TIME_SCALE=$FAKE_TIME_SCALE")
        [[ -n "${FAKE_KV_CAPACITY:-}" ]] && WCMD+=("FAKE_KV_CAPACITY=$FAKE_KV_CAPACITY")
        WCMD+=("$PY" -m uvicorn fake_worker:app --host 127.0.0.1 --port "$port" --log-level warning)
        if [[ -n "${FAKE_WORKER_CMD:-}" ]]; then   # tests only: e.g. a command that exits immediately
            # shellcheck disable=SC2206
            WCMD=($FAKE_WORKER_CMD)
        fi
    else
        # shellcheck disable=SC2206
        local extra=($VLLM_EXTRA_FLAGS) wenv=(${VLLM_WORKER_ENV:-})
        WCMD=(env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" "${wenv[@]+"${wenv[@]}"}"
              "$VLLM_BIN" serve "$MODEL" --revision "$MODEL_REVISION" --tokenizer-revision "$MODEL_REVISION"
              --host "$VLLM_HOST" --port "$port" --gpu-memory-utilization "$GPU_MEM_UTIL"
              --enable-prefix-caching "${extra[@]+"${extra[@]}"}")
    fi
}

# announce_workers : print exactly what will be started and where (required before any GPU start)
announce_workers() {
    local i
    log "=== will start ${#GPUS[@]} ${BACKEND:-vllm} worker(s), group ${GROUP:-?} ==="
    for i in "${!GPUS[@]}"; do
        worker_cmd "${GPUS[$i]}" "${PORTS[$i]}"
        if [[ "${BACKEND:-vllm}" == fake ]]; then
            log "  fake worker (no GPU) port ${PORTS[$i]}: ${WCMD[*]}"
        else
            log "  GPU ${GPUS[$i]} port ${PORTS[$i]}: ${WCMD[*]}"
        fi
    done
}

# start_workers : spawn one worker per GPUS[i]/PORTS[i] into $RUN_DIR, wait for health.
# Sets WORKER_PGIDS=(..), WORKER_STARTUP_S=(..).  Returns 1 on any startup failure.
start_workers() {
    local i t0
    WORKER_PGIDS=(); WORKER_STARTUP_S=()
    t0=$SECONDS
    for i in "${!GPUS[@]}"; do
        worker_cmd "${GPUS[$i]}" "${PORTS[$i]}"
        spawn "worker${PORTS[$i]}" "$RUN_DIR/worker_${PORTS[$i]}.log" "${WCMD[@]}" || return 1
        WORKER_PGIDS+=("$SPAWNED_PID")
    done
    for i in "${!GPUS[@]}"; do
        wait_up "${PORTS[$i]}" "${WORKER_PGIDS[$i]}" "$RUN_DIR/worker_${PORTS[$i]}.log" \
            "$STARTUP_TIMEOUT_S" "worker(GPU ${GPUS[$i]})" || return 1
        WORKER_STARTUP_S+=("$((SECONDS - t0))")
    done
    for i in "${!GPUS[@]}"; do
        record_members "worker${PORTS[$i]}" "${WORKER_PGIDS[$i]}" "$MEMBERS_FILE"
    done
    return 0
}

# kv_capacity : parse each worker's KV capacity (vllm backend) into $RUN_DIR/kv_capacity.json
kv_capacity() {
    local i args=()
    for i in "${!PORTS[@]}"; do
        curl -s -m 5 "http://127.0.0.1:${PORTS[$i]}/metrics" > "$RUN_DIR/worker_metrics_start_${PORTS[$i]}.txt" 2>/dev/null
        args+=(--worker "gpu=${GPUS[$i]},port=${PORTS[$i]},log=$RUN_DIR/worker_${PORTS[$i]}.log,metrics=$RUN_DIR/worker_metrics_start_${PORTS[$i]}.txt")
    done
    "$PY" "$EE451_ROOT/tools/calibrate.py" kv "${args[@]}" --out "$RUN_DIR/kv_capacity.json" "$@"
}

# ---------------------------------------------------------------- locks (mkdir: portable, no flock on macOS)
take_lock() {   # take_lock DIR  -> 0 ok, 1 held by a live process
    local d=$1 holder
    mkdir -p "$(dirname "$d")"
    if mkdir "$d" 2>/dev/null; then echo $$ > "$d/pid"; return 0; fi
    holder=$(cat "$d/pid" 2>/dev/null || true)
    if [[ -n "$holder" ]] && kill -0 "$holder" 2>/dev/null; then return 1; fi
    rm -rf "$d"   # stale lock (holder gone)
    mkdir "$d" 2>/dev/null && { echo $$ > "$d/pid"; return 0; }
    return 1
}
release_lock() { local d=$1; [[ "$(cat "$d/pid" 2>/dev/null)" == "$$" ]] && rm -rf "$d"; return 0; }
