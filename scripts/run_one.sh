#!/usr/bin/env bash
# scripts/run_one.sh -- ONE experiment run (plan 05 T2, lean).
#
#   scripts/run_one.sh --config configs/E1.yaml --name len8k_s0.8_r0.75 --policy ours --seed 0 --group A
#       [--gpus 0[,1,2]]            subset of the group's GPUs (E0: n_workers=1 -> first GPU of the group)
#       [--backend vllm|fake]       fake = fake_worker.py, no GPU, results forced to results_fake/
#       [--policy-params JSON]      merged last into POLICY_PARAMS
#       [--cost-model PATH]         overrides the YAML's cost_model
#       [--rate X] [--rate-unit rps|x_total_qcap] [--num-req N] [--duration-s S]   load_gen overrides
#       [--out-root DIR]            default results/ (ignored for fake)
#       [--start-barrier DIR --barrier-peers K]   wait for K groups' routers before load (run_pair.sh)
#       [--allow-uncalibrated] [--force] [--dry-run]
#
# Flow: resolve -> preflight (refuse if any target GPU/port busy) -> start the group's workers fresh ->
# wait healthy -> start router (env from the contract) -> load_gen run -> collect -> stop router, then
# workers -> wait for GPU memory release -> judge -> meta.json -> results/<exp>/<config>/<policy>_seed<k>.*
#
# Exit: 0 valid (or SKIP) | 2 usage/config | 10 port taken | 11 target GPU busy | 12 worker startup |
#       13 router startup | 14 our GPU memory not released | 20 finished but invalid | 21 disturbed |
#       30 interrupted (SIGINT/SIGTERM/SIGHUP)
# Cleanup only touches process groups recorded in this run's pids.tsv.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
# shellcheck source=lib.sh
source "$HERE/lib.sh"
cd "$EE451_ROOT" || exit 2

CONFIG="" NAME="" POLICY="" SEED="" GROUP="" SEL="" BACKEND=vllm PP="" CM="" OUT_ROOT=""
FORCE=0 DRY=0 ALLOW_UNCAL=0 BARRIER="" PEERS=2
LG_OV=(); OV_JSON="{}"
add_ov() { LG_OV+=("--$1" "$2"); OV_JSON=$("$PY" -c 'import json,sys; d=json.loads(sys.argv[1]); d[sys.argv[2]]=sys.argv[3]; print(json.dumps(d))' "$OV_JSON" "$1" "$2"); }
while (( $# )); do
    case "$1" in
        --config) CONFIG=$2; shift 2 ;;
        --name) NAME=$2; shift 2 ;;
        --policy) POLICY=$2; shift 2 ;;
        --seed) SEED=$2; shift 2 ;;
        --group) GROUP=$2; shift 2 ;;
        --gpus) SEL=$2; shift 2 ;;
        --backend) BACKEND=$2; shift 2 ;;
        --policy-params) PP=$2; shift 2 ;;
        --cost-model) CM=$2; shift 2 ;;
        --rate|--rate-unit|--num-req|--duration-s) add_ov "${1#--}" "$2"; shift 2 ;;
        --out-root) OUT_ROOT=$2; shift 2 ;;
        --start-barrier) BARRIER=$2; shift 2 ;;
        --barrier-peers) PEERS=$2; shift 2 ;;
        --allow-uncalibrated) ALLOW_UNCAL=1; shift ;;
        --force) FORCE=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
for v in CONFIG NAME POLICY SEED GROUP; do
    [[ -n "${!v}" ]] || { echo "missing --$(tr 'A-Z' 'a-z' <<< "$v")" >&2; sed -n '2,24p' "$0"; exit 2; }
done
[[ "$BACKEND" == vllm || "$BACKEND" == fake ]] || { echo "--backend must be vllm or fake" >&2; exit 2; }
if [[ "$BACKEND" == fake ]]; then
    [[ -n "$OUT_ROOT" && "$OUT_ROOT" != "$FAKE_RESULTS_ROOT" ]] && echo "note: fake backend always writes to $FAKE_RESULTS_ROOT" >&2
    OUT_ROOT="$FAKE_RESULTS_ROOT"
else
    OUT_ROOT="${OUT_ROOT:-$RESULTS_ROOT}"
    case "$OUT_ROOT" in *results_fake*) echo "vllm backend may not write into results_fake/" >&2; exit 2 ;; esac
fi
export BACKEND

# ------------------------------------------------------------------ 0. resolve (no processes)
PREP_TMP="$(mktemp "${TMPDIR:-/tmp}/ee451_prep.XXXXXX")"
prep_args=(--config "$CONFIG" --name "$NAME" --policy "$POLICY" --seed "$SEED" --group "$GROUP"
           --backend "$BACKEND" --out-root "$OUT_ROOT" --out "$PREP_TMP" --overrides "$OV_JSON")
[[ -n "$PP" ]] && prep_args+=(--policy-params "$PP")
[[ -n "$CM" ]] && prep_args+=(--cost-model "$CM")
(( ALLOW_UNCAL )) && prep_args+=(--allow-uncalibrated)
(( FORCE )) && prep_args+=(--force)
if ! prep_out=$("$PY" "$HERE/runmeta.py" prepare "${prep_args[@]}"); then
    rm -f "$PREP_TMP"; echo "run_one: configuration error (see above)" >&2; exit 2
fi
eval "$prep_out"
if (( SKIP )); then
    rm -f "$PREP_TMP"
    echo "SKIP $EXPERIMENT/$NAME/${POLICY}_seed$SEED: valid result exists$( (( STALE )) && echo ' (STALE: code/config hash differs; --force to redo)')"
    exit 0
fi
if [[ -n "${COST_MODEL:-}" && "$COST_MODEL" != "$COST_MODEL_PATH" ]]; then
    rm -f "$PREP_TMP"
    echo "COST_MODEL is set in your environment ($COST_MODEL) but this run resolves to $COST_MODEL_PATH; unset it or use --cost-model" >&2
    exit 2
fi
resolve_group "$GROUP" "$N_WORKERS" "$SEL" || { rm -f "$PREP_TMP"; exit 2; }

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RUN_DIR="$LOGS_ROOT/runs/$EXPERIMENT/$NAME/${POLICY}_seed$SEED/$STAMP"
mkdir -p "$RUN_DIR"
mv "$PREP_TMP" "$RUN_DIR/prep.json"
PIDS_FILE="$RUN_DIR/pids.tsv"; MEMBERS_FILE="$RUN_DIR/members.tsv"; FACTS="$RUN_DIR/facts.tsv"
: > "$PIDS_FILE"; : > "$MEMBERS_FILE"; : > "$FACTS"
fact() { printf '%s\t%s\n' "$1" "$2" >> "$FACTS"; }
phase() { echo "$1" > "$RUN_DIR/phase"; }

if ! "$PY" load_gen.py plan --config "$CONFIG" --name "$NAME" --seed "$SEED" "${LG_OV[@]+"${LG_OV[@]}"}" --json \
        > "$RUN_DIR/plan.json" 2> "$RUN_DIR/plan.err"; then
    cat "$RUN_DIR/plan.err" >&2
    echo "run_one: load_gen plan failed" >&2; exit 2
fi
IFS='|' read -r Q_CAP_EFF EXPECTED_S NUM_REQ < <("$PY" -c '
import json, sys
d = json.load(open(sys.argv[1]))
q = d.get("q_cap_eff")
print("|".join(["" if q is None else str(q), str(int(d.get("expected_duration_s") or 0)), str(d.get("num_req"))]))' "$RUN_DIR/plan.json")
case "$POLICY" in cacheroute|cacheroute_affinity|ours_replicate|ours_full)
    [[ -n "$Q_CAP_EFF" ]] || { echo "policy $POLICY needs Q_CAP but calibration.q_cap is null for this config" >&2; exit 2; } ;;
esac

WORKER_URLS=()
for p in "${PORTS[@]}"; do WORKER_URLS+=("http://127.0.0.1:$p"); done
WORKERS_CSV="$(join_by , "${WORKER_URLS[@]}")"
ROUTER_ENV=(env -u Q_CAP -u N_WORKERS WORKERS="$WORKERS_CSV" POLICY="$POLICY" COST_MODEL="$COST_MODEL_PATH"
            ROUTER_LOG="$RUN_DIR/router.jsonl" ROUTER_LOG_DONE=1 CONTROL_PERIOD_S="$CONTROL_PERIOD_S" POLICY_PARAMS="$POLICY_PARAMS_JSON")
[[ -n "$Q_CAP_EFF" ]] && ROUTER_ENV+=(Q_CAP="$Q_CAP_EFF")
ROUTER_CMD=("$PY" -m uvicorn router:app --host 127.0.0.1 --port "$ROUTER_PORT" --log-level warning
            --timeout-graceful-shutdown 5)
LG_CMD=("$PY" load_gen.py run --config "$CONFIG" --name "$NAME" --seed "$SEED" "${LG_OV[@]+"${LG_OV[@]}"}"
        --out "$RUN_DIR/run.csv" --meta "$RUN_DIR/meta.json" --url "http://127.0.0.1:$ROUTER_PORT/v1/completions")

log "=== run_one $EXPERIMENT/$NAME policy=$POLICY seed=$SEED group=$GROUP backend=$BACKEND ==="
announce_workers
log "  router port $ROUTER_PORT: ${ROUTER_ENV[*]} ${ROUTER_CMD[*]}"
log "  load: ${LG_CMD[*]}"
log "  num_req=$NUM_REQ expected load ${EXPECTED_S}s (+ ~2 min restart overhead); Q_CAP=${Q_CAP_EFF:-unset}"
log "  results -> $RESULT_BASE.{csv,jsonl,meta.json}   run dir -> $RUN_DIR"
if (( DRY )); then
    log "(dry run: nothing started)"
    rm -rf "$RUN_DIR"
    exit 0
fi

# ------------------------------------------------------------------ guards + cleanup
LOCK="$LOGS_ROOT/locks/group_$GROUP"
take_lock "$LOCK" || { echo "another run_one holds the group $GROUP lock ($LOCK)" >&2; exit 2; }
LG_PID="" CLEANED=0 FINALIZED=0 WORKERS_STARTED=0
cleanup() {
    local rc=$?
    (( CLEANED )) && return 0
    CLEANED=1
    if [[ -n "$LG_PID" ]] && kill -0 "$LG_PID" 2>/dev/null; then
        log "cleanup: TERM load_gen ($LG_PID)"
        kill -TERM "$LG_PID" 2>/dev/null
        for _ in $(seq 1 20); do kill -0 "$LG_PID" 2>/dev/null || break; sleep 0.5; done
        kill -KILL "$LG_PID" 2>/dev/null
    fi
    stop_groups 15 '^router$'
    stop_groups "$STOP_TIMEOUT_S" '^worker'
    if (( ! FINALIZED && WORKERS_STARTED )) && [[ "$BACKEND" == vllm && -f "$RUN_DIR/pre.json" ]]; then
        "$PY" "$HERE/sysinfo.py" release --gpus "$(join_by , "${GPUS[@]}")" --baseline "$RUN_DIR/pre.json" \
            --timeout "$GPU_RELEASE_TIMEOUT_S" || { log "cleanup: GPU memory not released"; (( rc == 30 )) || rc=14; }
    fi
    echo "$rc" > "$RUN_DIR/exit_code"
    (( FINALIZED )) || log "run_one: ended without a result (exit $rc); partial files stay in $RUN_DIR"
    release_lock "$LOCK"
    exit "$rc"
}
on_signal() { log "received SIG$1: stopping this run"; exit 30; }
trap cleanup EXIT
trap 'on_signal INT' INT
trap 'on_signal TERM' TERM
trap 'on_signal HUP' HUP
ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true

# ------------------------------------------------------------------ 1. preflight (read-only)
phase preflight
"$HERE/preflight.sh" --group "$GROUP" --n "$N_WORKERS" ${SEL:+--gpus "$SEL"} --backend "$BACKEND" \
    > "$RUN_DIR/preflight.txt" 2>&1
rc=$?
if (( rc != 0 )); then
    cat "$RUN_DIR/preflight.txt"
    (( rc == 3 )) && rc=11
    log "preflight failed (rc=$rc): refusing to start anything"
    exit "$rc"
fi
"$PY" "$HERE/sysinfo.py" snapshot --gpus "$(join_by , "${GPUS[@]}")" --out "$RUN_DIR/pre.json"
fact t_start "$(date +%s)"; fact group "$GROUP"; fact backend "$BACKEND"
fact gpus "$(join_by , "${GPUS[@]}")"; fact ports "$(join_by , "${PORTS[@]}")"; fact router_port "$ROUTER_PORT"
fact model_revision "$MODEL_REVISION"; fact q_cap_env "$Q_CAP_EFF"
worker_cmd "${GPUS[0]}" "${PORTS[0]}"; fact vllm_cmd "${WCMD[*]}"

# ------------------------------------------------------------------ 2. workers (always a fresh start)
phase workers
WORKERS_STARTED=1
start_workers || exit 12
fact t_workers_up "$(date +%s)"; fact worker_startup_s "$(join_by , "${WORKER_STARTUP_S[@]}")"
if [[ "$BACKEND" == vllm ]]; then
    kv_capacity --expect-gmu "$GPU_MEM_UTIL" --expect-revision "$MODEL_REVISION" || {
        log "vLLM effective config is wrong (see kv_capacity.json problems)"; exit 12; }
    warm=()
    for p in "${PORTS[@]}"; do
        body=$(curl -s -m 5 "http://127.0.0.1:$p/health")
        [[ "$body" == *fake* ]] && { log "worker $p reports fake in /health under the vllm backend"; exit 12; }
        curl -s -m 10 "http://127.0.0.1:$p/v1/models" | grep -q "\"$MODEL\"" || { log "worker $p does not serve $MODEL"; exit 12; }
        # compile warm-up: 2 requests of 64 x's, share no block with the digit-string workload, not routed
        for _ in 1 2; do
            warm+=("$p:$(curl -s -m 300 -o /dev/null -w '%{http_code}/%{time_total}' -H 'Content-Type: application/json' \
                -d "{\"model\":\"$MODEL\",\"prompt\":\"$(printf 'x%.0s' $(seq 1 64))\",\"max_tokens\":1}" \
                "http://127.0.0.1:$p/v1/completions")")
        done
    done
    fact warmup "${warm[*]}"
fi

# ------------------------------------------------------------------ 3. router
phase router
spawn router "$RUN_DIR/router.log" "${ROUTER_ENV[@]}" "${ROUTER_CMD[@]}" || exit 13
ROUTER_PGID=$SPAWNED_PID
wait_up "$ROUTER_PORT" "$ROUTER_PGID" "$RUN_DIR/router.log" "$ROUTER_TIMEOUT_S" router || exit 13
curl -s -m 5 "http://127.0.0.1:$ROUTER_PORT/router/info" > "$RUN_DIR/router_info_start.json"
"$PY" - "$RUN_DIR/router_info_start.json" "$POLICY" "$WORKERS_CSV" <<'EOF' || { log "router effective config does not match"; exit 13; }
import json, sys
info = json.load(open(sys.argv[1]))
want_p, want_w = sys.argv[2], sys.argv[3].split(",")
bad = []
if info.get("policy") not in (None, want_p): bad.append(f"policy {info.get('policy')} != {want_p}")
if info.get("workers") is not None and [w.rstrip("/") for w in info["workers"]] != want_w:
    bad.append(f"workers {info['workers']} != {want_w}")
for b in bad: print("router_info:", b)
sys.exit(1 if bad else 0)
EOF
fact t_router_up "$(date +%s)"

if [[ -n "$BARRIER" ]]; then
    mkdir -p "$BARRIER"; touch "$BARRIER/ready.$GROUP"
    log "barrier: waiting for $PEERS group(s) in $BARRIER"
    t0=$SECONDS
    while (( $(find "$BARRIER" -name 'ready.*' | wc -l) < PEERS )); do
        (( SECONDS - t0 > 600 )) && { log "barrier timeout"; exit 13; }
        sleep 1
    done
fi

# ------------------------------------------------------------------ 4. load
phase load
fact t_load_start "$(date +%s)"
"${LG_CMD[@]}" > "$RUN_DIR/loadgen.log" 2>&1 &
LG_PID=$!
deadline=$((SECONDS + EXPECTED_S + LOADGEN_SLACK_S)); WATCHDOG=0
while kill -0 "$LG_PID" 2>/dev/null; do
    if (( SECONDS > deadline )); then
        log "watchdog: load_gen exceeded ${EXPECTED_S}+${LOADGEN_SLACK_S}s, sending TERM"
        kill -TERM "$LG_PID" 2>/dev/null; WATCHDOG=1; break
    fi
    sleep 1
done
wait "$LG_PID"; LG_RC=$?
LG_PID=""
(( WATCHDOG )) && LG_RC=124
fact loadgen_exit "$LG_RC"; fact t_load_end "$(date +%s)"
tail -3 "$RUN_DIR/loadgen.log" | sed 's/^/    /'

# ------------------------------------------------------------------ 5. collect
phase collect
curl -s -m 10 "http://127.0.0.1:$ROUTER_PORT/router/info" > "$RUN_DIR/router_info_end.json"
alive=1
for i in "${!PORTS[@]}"; do
    curl -s -m 10 "http://127.0.0.1:${PORTS[$i]}/metrics" > "$RUN_DIR/worker_metrics_end_${PORTS[$i]}.txt" 2>/dev/null
    group_alive "${WORKER_PGIDS[$i]}" || { alive=0; log "worker on port ${PORTS[$i]} died during the run"; }
done
fact workers_alive_end "$alive"
if [[ "$BACKEND" == vllm ]]; then
    "$PY" "$HERE/sysinfo.py" foreign --gpus "$(join_by , "${GPUS[@]}")" --pgids "$(our_pgids)" \
        > "$RUN_DIR/foreign_load.json" 2>/dev/null || echo '[]' > "$RUN_DIR/foreign_load.json"
fi

# ------------------------------------------------------------------ 6. stop (router first, then workers)
phase stop
stop_groups 15 '^router$'
stop_groups "$STOP_TIMEOUT_S" '^worker'
REL_RC=0
if [[ "$BACKEND" == vllm ]]; then
    "$PY" "$HERE/sysinfo.py" release --gpus "$(join_by , "${GPUS[@]}")" --baseline "$RUN_DIR/pre.json" \
        --timeout "$GPU_RELEASE_TIMEOUT_S" || REL_RC=14
fi
fact gpu_release_rc "$REL_RC"
"$PY" "$HERE/sysinfo.py" snapshot --gpus "$(join_by , "${GPUS[@]}")" --out "$RUN_DIR/post.json"
fact t_stopped "$(date +%s)"

# ------------------------------------------------------------------ 7. judge + place results
phase judge
if [[ -f analysis/analyze.py && -f "$RUN_DIR/run.csv" ]]; then   # advisory self-check (plan 06)
    "$PY" analysis/analyze.py check-run --csv "$RUN_DIR/run.csv" --jsonl "$RUN_DIR/router.jsonl" \
        --meta "$RUN_DIR/meta.json" --config "$CONFIG" --config-name "$NAME" > "$RUN_DIR/check_run.txt" 2>&1
    fact check_run_rc "$?"
fi
"$PY" "$HERE/runmeta.py" finalize --run-dir "$RUN_DIR"
RC=$?
FINALIZED=1
phase done
(( REL_RC )) && { log "GPU memory of our workers was not released: stop the matrix and inspect"; RC=14; }
log "run_one finished: exit $RC"
exit "$RC"
