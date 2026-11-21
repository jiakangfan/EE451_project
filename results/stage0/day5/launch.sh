#!/usr/bin/env bash
# owner 2026-11-20 ~17:45 PST: "卡空出来以后，这个就开始吧" -- E2 Zipf 0.5 at 512/2K/16K (18 runs, ~1.5 h, GPU 0-5).
# Start only after ALL 8 GPUs have had no compute process for 10 consecutive minutes; give up after 23:00.
cd ~/ee451/router
L=results/stage0/day5/launch.log
log() { echo "[$(date -u +%FT%TZ)] $*" >> $L; }
LAST=$(date -d "2026-11-20 23:00:00" +%s); free_since=0
log "waiting for 10 min of free GPUs (gives up at 23:00)"
while :; do
  now=$(date +%s); (( now > LAST )) && { log "23:00 passed without 10 free minutes: NOT starting"; exit 14; }
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  if (( n == 0 )); then (( free_since == 0 )) && free_since=$now; (( now - free_since >= 600 )) && break
  else free_since=0; fi
  sleep 15
done
log "GPUs free for 10 min"
# sync: move untracked files that the new commits would overwrite, pull, verify, restore anything not in the commits
TS=$(date +%Y%m%dT%H%M%S); P=results/_attempts/presync_$TS; mkdir -p $P
git fetch -q origin run || { log "fetch failed: NOT starting"; exit 12; }
for f in $(git diff --name-only HEAD origin/run); do [ -e "$f" ] && ! git ls-files --error-unmatch "$f" >/dev/null 2>&1 && { mkdir -p $P/$(dirname $f); mv "$f" $P/$f; }; done
git pull -q --ff-only origin run >> $L 2>&1 || { log "git pull failed: NOT starting"; exit 12; }
nd=0; while IFS= read -r f; do rel=${f#$P/}; if [ -e "$rel" ]; then cmp -s "$f" "$rel" || nd=$((nd+1)); else mkdir -p $(dirname "$rel"); cp -p "$f" "$rel"; fi; done < <(find $P -type f)
log "HEAD $(git rev-parse --short HEAD); presync differences $nd"
(( nd == 0 )) || { log "presync differences: NOT starting"; exit 15; }
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$apps" = 0 ] || { log "GPU compute processes present ($apps): NOT starting"; exit 13; }
for g in A B; do CUDA_VISIBLE_DEVICES="" scripts/preflight.sh --group $g >> $L 2>&1 || { log "preflight $g failed: NOT starting"; exit 11; }; done
NOW=$(date +%s); DL=$(( NOW + 95*60 )); CAP=$(( 110*60 ))
log "starting e2_s05b_run, no new step after $(date -d @$DL), watcher cap ${CAP}s"
DEADLINE_EPOCH=$DL scripts/watch_batch.sh --log results/stage0/day5/watch.log --cap-s $CAP --stop-cmd "true" -- setsid scripts/e2_s05b_run.sh > results/stage0/day5/tmux.log 2>&1
echo "EXIT=$?" >> results/stage0/day5/tmux.log
