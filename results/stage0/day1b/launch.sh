#!/usr/bin/env bash
# owner 2026-11-20 ~11:00 PST: combine P6+P9 (ours_full), run E3 vs P7/P8, stop P6/P9 (same approved window, ends 12:40)
cd ~/ee451/router
L=results/stage0/day1b/launch.log
log() { echo "[$(date -u +%FT%TZ)] $*" >> $L; }
while tmux has-session -t =ee451_day1 2>/dev/null; do sleep 5; done
log "day1 session ended"
git pull -q --ff-only origin run >> $L 2>&1 || { log "git pull failed: NOT starting"; exit 12; }
log "HEAD $(git rev-parse --short HEAD)"
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$apps" = 0 ] || { log "GPU compute processes present ($apps): NOT starting"; nvidia-smi >> $L; exit 13; }
for g in A B; do CUDA_VISIBLE_DEVICES="" scripts/preflight.sh --group $g >> $L 2>&1 || { log "preflight $g failed: NOT starting"; exit 11; }; done
END=$(date -d "2026-11-20 12:40:33" +%s)   # 12:40:33 PST hard cap
DL=$(date -d "2026-11-20 12:30:33" +%s)    # 12:30:33 PST no new step
CAP=$(( END - $(date +%s) ))
log "starting e3_full_run, watcher cap ${CAP}s"
DEADLINE_EPOCH=$DL scripts/watch_batch.sh --log results/stage0/day1b/watch.log --cap-s $CAP --stop-cmd "true" -- setsid scripts/e3_full_run.sh > results/stage0/day1b/tmux.log 2>&1
echo "EXIT=$?" >> results/stage0/day1b/tmux.log
