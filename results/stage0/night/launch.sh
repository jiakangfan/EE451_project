#!/usr/bin/env bash
# waits for the B3 pilot session to end, re-checks the GPUs, then starts the overnight queue under the watcher
cd ~/ee451/router
L=results/stage0/night/launch.log
while tmux has-session -t ee451_b3 2>/dev/null; do sleep 10; done
echo "[$(date -u +%FT%TZ)] pilot session ended" >> $L
for g in A B; do CUDA_VISIBLE_DEVICES="" scripts/preflight.sh --group $g >> $L 2>&1 || { echo "[$(date -u +%FT%TZ)] preflight $g failed: NOT starting the night queue" >> $L; exit 11; }; done
CAP=$(( 1795190700 - $(date +%s) ))
echo "[$(date -u +%FT%TZ)] starting night queue, watcher cap ${CAP}s" >> $L
DEADLINE_EPOCH=1795190100 scripts/watch_batch.sh --log results/stage0/night/watch.log --cap-s $CAP --stop-cmd "true" -- setsid scripts/night_run.sh > results/stage0/night/tmux.log 2>&1
echo "EXIT=$?" >> results/stage0/night/tmux.log
