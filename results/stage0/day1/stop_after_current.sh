#!/usr/bin/env bash
# owner 2026-11-20 ~10:55: stop running P6/P9 (replace with the combined version). Graceful: both groups finish
# their current run, then the day_run driver (our own process group, pgid 1063132) is stopped so no new step starts.
cd ~/ee451/router
L=results/stage0/day1/driver.log
scripts/run_matrix.sh stop --group A; scripts/run_matrix.sh stop --group B
until grep -q "\[A\] done" $L && grep -q "\[B\] done" $L; do sleep 1; done
echo "[$(date -u +%FT%TZ)] owner: replace P6/P9 by the combined version -> stopping day_run (pgid 1063132)" >> $L
kill -TERM -- -1063132
