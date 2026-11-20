#!/usr/bin/env bash
# owner 2026-11-20 ~11:45 "Yes, stop lenmix": figure 2 uses the tw configs only. Both groups finish their current run,
# then no more lenmix runs and the optional Ours-full seed-1 steps are skipped, so day1c (tw extra seeds) starts earlier.
# Touches only our own matrix drivers (STOP file; TERM to our matrix.py of the seed-1 step).
cd ~/ee451/router
L=results/stage0/day1b/driver.log
scripts/run_matrix.sh stop --group A; scripts/run_matrix.sh stop --group B
echo "[$(date -u +%FT%TZ)] owner: stop lenmix after the current run, skip optional seed-1 steps" >> $L
done_A=0; done_B=0
while tmux has-session -t =ee451_day1b 2>/dev/null && (( !done_A || !done_B )); do
  for g in A B; do
    v=done_$g; (( ${!v} )) && continue
    grep -q "\[$g\] done configs/E3.yaml lenmix" $L || continue
    pid=$(pgrep -u $USER -f "scripts/matrix.py run --config configs/E3.yaml --group $g .*--seeds 1 ")
    if [ -n "$pid" ]; then echo "[$(date -u +%FT%TZ)] [$g] skip seed-1 step (TERM matrix $pid)" >> $L; kill -TERM $pid; eval "$v=1"; fi
  done
  sleep 1
done
