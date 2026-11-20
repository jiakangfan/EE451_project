#!/usr/bin/env bash
# owner 2026-11-20: figure 2 hot-prefix only -> E3 more seeds (replaces E1F), same window ending 12:40
cd ~/ee451/router
L=results/stage0/day1c/launch.log
log() { echo "[$(date -u +%FT%TZ)] $*" >> $L; }
while tmux has-session -t =ee451_day1b 2>/dev/null; do sleep 5; done
log "day1b session ended"
END=$(date -d "2026-11-20 12:40:33" +%s); DL=$(date -d "2026-11-20 12:34:30" +%s)
[ "$(date +%s)" -lt "$DL" ] || { log "past 12:34: NOT starting"; exit 14; }
git pull -q --ff-only origin run >> $L 2>&1 || { log "git pull failed: NOT starting"; exit 12; }
log "HEAD $(git rev-parse --short HEAD)"
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$apps" = 0 ] || { log "GPU compute processes present ($apps): NOT starting"; nvidia-smi >> $L; exit 13; }
for g in A B; do CUDA_VISIBLE_DEVICES="" scripts/preflight.sh --group $g >> $L 2>&1 || { log "preflight $g failed: NOT starting"; exit 11; }; done
CAP=$(( END - $(date +%s) ))
log "starting e3_more_run, watcher cap ${CAP}s"
DEADLINE_EPOCH=$DL scripts/watch_batch.sh --log results/stage0/day1c/watch.log --cap-s $CAP --stop-cmd "true" -- setsid scripts/e3_more_run.sh > results/stage0/day1c/tmux.log 2>&1
echo "EXIT=$?" >> results/stage0/day1c/tmux.log
