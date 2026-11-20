#!/usr/bin/env bash
# owner 2026-11-20 ~12:00: P6/P3 seeds 1-2 not needed; run P4/P5 seed 0 now, then E2L.
# Stops only our own matrix.py drivers of seed 1 / seed 2 steps (their run_one child cleans up via its trap).
cd ~/ee451/router
L=results/stage0/day1c/driver.log
echo "[$(date -u +%FT%TZ)] owner: skip P6/P3 seeds 1-2, keep P4/P5 seed 0" >> $L
while tmux has-session -t =ee451_day1c 2>/dev/null; do
  for pid in $(pgrep -u $USER -f "scripts/matrix.py run --config configs/E3.yaml --group [AB] .*--seeds [12] "); do
    echo "[$(date -u +%FT%TZ)] skip seed-1/2 step: TERM matrix $pid ($(ps -o args= -p $pid | grep -o "seeds [12] --policies [a-z_]*"))" >> $L
    kill -TERM $pid
  done
  sleep 2
done
