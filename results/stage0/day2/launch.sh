#!/usr/bin/env bash
# owner 2026-11-20 ~11:25 PST "Yes, right after": long-prefix E2 (E2L) right after the morning window, ~1.5 h, GPU 0-5
cd ~/ee451/router
L=results/stage0/day2/launch.log
log() { echo "[$(date -u +%FT%TZ)] $*" >> $L; }
while tmux has-session -t =ee451_day1b 2>/dev/null || tmux has-session -t =ee451_day1c 2>/dev/null; do sleep 5; done
log "day1b/day1c sessions ended"
git pull -q --ff-only origin run >> $L 2>&1 || { log "git pull failed: NOT starting"; exit 12; }
log "HEAD $(git rev-parse --short HEAD)"
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$apps" = 0 ] || { log "GPU compute processes present ($apps): NOT starting"; nvidia-smi >> $L; exit 13; }
for g in A B; do CUDA_VISIBLE_DEVICES="" scripts/preflight.sh --group $g >> $L 2>&1 || { log "preflight $g failed: NOT starting"; exit 11; }; done
NOW=$(date +%s); DL=$(( NOW + 95*60 )); CAP=$(( 105*60 ))
log "starting e2l_run, no new step after $(date -d @$DL), watcher cap ${CAP}s"
DEADLINE_EPOCH=$DL scripts/watch_batch.sh --log results/stage0/day2/watch.log --cap-s $CAP --stop-cmd "true" -- setsid scripts/e2l_run.sh > results/stage0/day2/tmux.log 2>&1
echo "EXIT=$?" >> results/stage0/day2/tmux.log
