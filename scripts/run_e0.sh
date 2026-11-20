#!/usr/bin/env bash
# scripts/run_e0.sh -- E0 calibration driver (plan 05 T6, lean).  Single worker = first GPU of a group.
#
#   scripts/run_e0.sh profile --group A [--gpus 0] [--legacy] [--backend vllm|fake] [--dry-run]
#       One worker; real_ttft.py concurrency profile (512/2K/8K/16K x conc 1,2,4,8 x cold/hot/mixed,
#       q_len 256, 5 repeats) -> results/E0/profile_conc.csv + .meta.json.
#       --legacy: plain `real_ttft.py` (serial, legacy output) for the step-0.4 profile re-check
#       -> results/E0/profile_legacy.txt.
#   scripts/run_e0.sh sweep --group A --length 8192 [--family qcap_len|qcapfull_len] [--max-runs 10]
#                     [--backend vllm|fake] [--config configs/E0.yaml]
#       Adaptive single-worker RATE sweep: loop { tools/calibrate.py qcap-next --apply ; run_one.sh }
#       until "done q_cap=..." or "ask ..." (then stop and ask the team).  Levels may be appended to
#       configs/E0.yaml (commit that file afterwards).
#   scripts/run_e0.sh kv        KV capacity per GPU from finished vLLM runs (results/**/*.meta.json)
#   scripts/run_e0.sh summary   q_cap per length -> results/E0/qcap_summary.json
# Then, on the laptop:  python tools/calibrate.py writeback --kv C --summary results/E0/qcap_summary.json [--apply]
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
# shellcheck source=lib.sh
source "$HERE/lib.sh"
cd "$EE451_ROOT" || exit 2

CMD=${1:-}; shift || true
GROUP="" SEL="" BACKEND=vllm DRY=0 LEGACY=0 LENGTH="" FAMILY=qcap_len MAX_RUNS=10 CONFIG=configs/E0.yaml
while (( $# )); do
    case "$1" in
        --group) GROUP=$2; shift 2 ;;
        --gpus) SEL=$2; shift 2 ;;
        --backend) BACKEND=$2; shift 2 ;;
        --dry-run) DRY=1; shift ;;
        --legacy) LEGACY=1; shift ;;
        --length) LENGTH=$2; shift 2 ;;
        --family) FAMILY=$2; shift 2 ;;
        --max-runs) MAX_RUNS=$2; shift 2 ;;
        --config) CONFIG=$2; shift 2 ;;
        -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
export BACKEND
if [[ "$BACKEND" == fake ]]; then OUT_ROOT="$FAKE_RESULTS_ROOT"; else OUT_ROOT="$RESULTS_ROOT"; fi
E0_DIR="$OUT_ROOT/E0"

case "$CMD" in
profile)
    [[ -n "$GROUP" ]] || { echo "--group A|B required" >&2; exit 2; }
    resolve_group "$GROUP" 1 "$SEL" || exit 2
    if (( LEGACY )); then
        PROF_CMD=("$PY" real_ttft.py --url "http://127.0.0.1:${PORTS[0]}/v1/completions" --model "$MODEL")
        OUT="$E0_DIR/profile_legacy.txt"
    else
        OUT="$E0_DIR/profile_conc.csv"
        PROF_CMD=("$PY" real_ttft.py --url "http://127.0.0.1:${PORTS[0]}/v1/completions" --model "$MODEL"
                  --lengths 512,2048,8192,16384 --concurrency 1,2,4,8 --modes cold,hot,mixed --q-len 256
                  --repeats 5 --seed 0 --out "$OUT")
    fi
    announce_workers
    log "  then: ${PROF_CMD[*]}"
    log "  output: $OUT  (expected 5-10 min of load)"
    (( DRY )) && { log "(dry run: nothing started)"; exit 0; }
    "$HERE/preflight.sh" --group "$GROUP" --n 1 ${SEL:+--gpus "$SEL"} --backend "$BACKEND" || {
        rc=$?; log "preflight failed (rc=$rc): refusing to start"; exit "$rc"; }
    RUN_DIR="$LOGS_ROOT/e0/profile/$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$RUN_DIR" "$E0_DIR"
    PIDS_FILE="$RUN_DIR/pids.tsv"; MEMBERS_FILE="$RUN_DIR/members.tsv"; : > "$PIDS_FILE"; : > "$MEMBERS_FILE"
    "$PY" "$HERE/sysinfo.py" snapshot --gpus "${GPUS[0]}" --out "$RUN_DIR/pre.json"
    PROF_PID=""
    cleanup() {
        local rc=$?
        [[ -n "$PROF_PID" ]] && kill -0 "$PROF_PID" 2>/dev/null && kill -TERM "$PROF_PID" 2>/dev/null
        stop_groups "$STOP_TIMEOUT_S" '^worker'
        if [[ "$BACKEND" == vllm ]]; then
            "$PY" "$HERE/sysinfo.py" release --gpus "${GPUS[0]}" --baseline "$RUN_DIR/pre.json" \
                --timeout "$GPU_RELEASE_TIMEOUT_S" || rc=14
        fi
        echo "$rc" > "$RUN_DIR/exit_code"
        exit "$rc"
    }
    trap cleanup EXIT; trap 'exit 30' INT TERM HUP
    start_workers || exit 12
    if [[ "$BACKEND" == vllm ]]; then
        kv_capacity --expect-gmu "$GPU_MEM_UTIL" --expect-revision "$MODEL_REVISION" || exit 12
    fi
    t0=$(date +%s)
    "${PROF_CMD[@]}" > "$RUN_DIR/profile.out" 2> "$RUN_DIR/profile.err" &
    PROF_PID=$!
    wait "$PROF_PID"; PRC=$?; PROF_PID=""
    t1=$(date +%s)
    (( LEGACY )) && cp "$RUN_DIR/profile.out" "$OUT"
    tail -5 "$RUN_DIR/profile.err" 2>/dev/null | sed 's/^/    /'
    "$PY" "$HERE/sysinfo.py" snapshot --gpus "${GPUS[0]}" --out "$RUN_DIR/post.json"
    "$PY" - "$RUN_DIR" "$OUT" "$PRC" "$BACKEND" "$GROUP" "${GPUS[0]}" "$t0" "$t1" "${PROF_CMD[*]}" <<'EOF'
import csv, json, os, subprocess, sys
rd, out, prc, backend, group, gpu, t0, t1, cmd = sys.argv[1:]
def load(p):
    try: return json.load(open(p))
    except Exception: return None
hot_ok = hot_n = 0
if out.endswith(".csv") and os.path.exists(out):
    for r in csv.DictReader(open(out)):
        if r.get("mode") == "hot" and r.get("cached_tokens") not in (None, ""):
            hot_n += 1
            hot_ok += int(r["cached_tokens"]) >= int(r["n"]) - 16
frac = hot_ok / hot_n if hot_n else None
reasons = []
if prc != "0": reasons.append(f"real_ttft_exit_{prc}")
if frac is not None and frac < 0.95: reasons.append(f"hot_cached_frac_{frac:.3f}")
pre, post = load(f"{rd}/pre.json"), load(f"{rd}/post.json")
try:
    if post["loadavg"][0] > max(16, 2 * pre["loadavg"][0]): reasons.append("disturbed:cpu_load")
except Exception: pass
meta = {"format": "e0-profile-1", "backend": backend, "group": group, "gpus": [int(gpu)], "cmd": cmd,
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "t_start": int(t0), "t_end": int(t1), "real_ttft_exit": int(prc), "hot_cached_frac": frac,
        "kv_capacity": load(f"{rd}/kv_capacity.json"), "snapshots": {"pre": pre, "post": post},
        "valid": not reasons, "invalid_reasons": reasons, "run_dir": rd}
p = os.path.splitext(out)[0] + ".meta.json"
json.dump(meta, open(p, "w"), indent=1)
print(f"profile valid={meta['valid']} hot_cached_frac={frac} reasons={reasons} -> {out}")
EOF
    exit "$PRC"
    ;;
sweep)
    [[ -n "$GROUP" && -n "$LENGTH" ]] || { echo "--group and --length required" >&2; exit 2; }
    log "E0 sweep: $FAMILY L=$LENGTH group $GROUP backend $BACKEND (single worker on the group's first GPU), max $MAX_RUNS runs"
    for step in $(seq 1 "$MAX_RUNS"); do
        action=$("$PY" tools/calibrate.py qcap-next --config "$CONFIG" --length "$LENGTH" --family "$FAMILY" \
                 --results "$E0_DIR" --apply) || exit 2
        log "step $step: $action"
        case "$action" in
            run\ *)
                name=${action#run }; name=${name%% *}
                extra=(); (( DRY )) && extra+=(--dry-run)
                "$HERE/run_one.sh" --config "$CONFIG" --name "$name" --policy rr --seed 0 --group "$GROUP" \
                    --backend "$BACKEND" ${SEL:+--gpus "$SEL"} "${extra[@]+"${extra[@]}"}"
                rc=$?
                (( DRY )) && exit 0
                case $rc in 0|20|21) ;; *) log "run_one exit $rc: stopping the sweep"; exit "$rc" ;; esac
                ;;
            done\ *) log "RESULT $FAMILY L=$LENGTH: ${action#done }"; exit 0 ;;
            ask\ *)  log "STOP AND ASK: ${action#ask }"; exit 3 ;;
            *) log "unexpected qcap-next output: $action"; exit 2 ;;
        esac
    done
    log "max runs ($MAX_RUNS) reached without convergence: ask"; exit 3
    ;;
kv)
    exec "$PY" tools/calibrate.py kv-summary --meta "$RESULTS_ROOT/**/*.meta.json" --out "$RESULTS_ROOT/E0/kv_capacity.json"
    ;;
summary)
    exec "$PY" tools/calibrate.py qcap-summary --config "$CONFIG" --results "$E0_DIR" --out "$E0_DIR/qcap_summary.json"
    ;;
*) sed -n '2,19p' "$0"; exit 2 ;;
esac
