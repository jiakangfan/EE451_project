#!/usr/bin/env bash
# owner 2026-11-20 ~15:10 PST "Yes, run it": E2 8K Zipf 0.5 at level 0.75, P7 vs P8, seeds 0-2, group A only, ~40 min
cd ~/ee451/router
L=results/stage0/day4/launch.log
log() { echo "[$(date -u +%FT%TZ)] $*" >> $L; }
log "HEAD $(git rev-parse --short HEAD)"
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$apps" = 0 ] || { log "GPU compute processes present ($apps): NOT starting"; nvidia-smi >> $L; exit 13; }
CUDA_VISIBLE_DEVICES="" scripts/preflight.sh --group A >> $L 2>&1 || { log "preflight A failed: NOT starting"; exit 11; }
NOW=$(date +%s); DL=$(( NOW + 45*60 )); CAP=$(( 55*60 ))
log "starting e2_s05_run, no new step after $(date -d @$DL), watcher cap ${CAP}s"
DEADLINE_EPOCH=$DL scripts/watch_batch.sh --log results/stage0/day4/watch.log --cap-s $CAP --stop-cmd "true" -- setsid scripts/e2_s05_run.sh > results/stage0/day4/tmux.log 2>&1
echo "EXIT=$?" >> results/stage0/day4/tmux.log
