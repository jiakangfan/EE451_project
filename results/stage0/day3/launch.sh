#!/usr/bin/env bash
# owner 2026-11-20 ~13:50 PST "Yes, run it": E2 16K at level 0.75 (P7 vs P8, seeds 0-2, both Zipf), ~45 min, GPU 0-5
cd ~/ee451/router
L=results/stage0/day3/launch.log
log() { echo "[$(date -u +%FT%TZ)] $*" >> $L; }
while tmux has-session -t =ee451_day2 2>/dev/null; do sleep 5; done
log "day2 session ended"
cp configs/E0.yaml results/stage0/day3/E0.yaml.indus; cp results/E0/qcap_summary.json results/stage0/day3/qcap_summary.json.indus
git checkout -- configs/E0.yaml results/E0/qcap_summary.json
git pull -q --ff-only origin run >> $L 2>&1 || { log "git pull failed: NOT starting"; exit 12; }
log "HEAD $(git rev-parse --short HEAD)"
cmp -s configs/E0.yaml results/stage0/day3/E0.yaml.indus && log "E0.yaml identical to the indus writeback" || { log "E0.yaml differs from the indus writeback: NOT starting"; exit 15; }
apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$apps" = 0 ] || { log "GPU compute processes present ($apps): NOT starting"; nvidia-smi >> $L; exit 13; }
for g in A B; do CUDA_VISIBLE_DEVICES="" scripts/preflight.sh --group $g >> $L 2>&1 || { log "preflight $g failed: NOT starting"; exit 11; }; done
NOW=$(date +%s); DL=$(( NOW + 50*60 )); CAP=$(( 60*60 ))
log "starting e2_16k_run, no new step after $(date -d @$DL), watcher cap ${CAP}s"
DEADLINE_EPOCH=$DL scripts/watch_batch.sh --log results/stage0/day3/watch.log --cap-s $CAP --stop-cmd "true" -- setsid scripts/e2_16k_run.sh > results/stage0/day3/tmux.log 2>&1
echo "EXIT=$?" >> results/stage0/day3/tmux.log
