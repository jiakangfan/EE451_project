#!/usr/bin/env bash
# scripts/watch_batch.sh -- run one GPU batch command under tools/gpu_watch.py.
#
#   scripts/watch_batch.sh --log DIR/watch.log --cap-s 3600 --stop-cmd 'scripts/workers.sh stop --group A' -- CMD ARGS...
#
# Owner rule: if anybody else starts GPU work during our batch, stop ours.  The watcher looks at all GPUs
# every 5 s; our own processes are recognised through every pids.tsv / members.tsv our scripts write
# (logs/workers/*/*/, logs/runs/**/).  On a foreign process (seen twice) or at the cap it runs --stop-cmd
# (which only signals process groups our scripts recorded) and SIGTERMs this wrapper, which then
# SIGTERMs CMD (whose own traps clean up its own processes).  Exit: CMD's exit code, or 30 if stopped.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$HERE/env.sh"
cd "$EE451_ROOT" || exit 2
LOG=""; CAP=""; STOP=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --log) LOG="$2"; shift 2 ;;
        --cap-s) CAP="$2"; shift 2 ;;
        --stop-cmd) STOP="$2"; shift 2 ;;
        --) shift; break ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ -n "$LOG" && -n "$CAP" && -n "$STOP" && $# -gt 0 ]] || { sed -n '2,11p' "$0"; exit 2; }
mkdir -p "$(dirname "$LOG")"

CUDA_VISIBLE_DEVICES="" "$PY" -B tools/gpu_watch.py --driver-pid $$ --cap-s "$CAP" --stop-cmd "$STOP" --log "$LOG" \
    --pids-file 'logs/workers/*/*/pids.tsv' --pids-file 'logs/workers/*/*/members.tsv' \
    --pids-file 'logs/runs/*/*/*/*/pids.tsv' --pids-file 'logs/runs/*/*/*/*/members.tsv' \
    --pids-file 'logs/e0/*/*/pids.tsv' --pids-file 'logs/e0/*/*/members.tsv' > /dev/null 2>&1 &
WATCH=$!
CHILD=""
on_term() {
    echo "[$(date -u +%FT%TZ)] watch_batch: stop requested" >> "$LOG"
    [[ -n "$CHILD" ]] && kill -TERM "$CHILD" 2>/dev/null
    wait "$CHILD" 2>/dev/null
    kill "$WATCH" 2>/dev/null
    exit 30
}
trap on_term INT TERM HUP
"$@" &
CHILD=$!
wait "$CHILD"; rc=$?
# `wait` returns early when a trapped signal arrives; on_term handles that path.
kill "$WATCH" 2>/dev/null
exit "$rc"
