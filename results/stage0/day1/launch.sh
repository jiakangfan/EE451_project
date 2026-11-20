#!/usr/bin/env bash
# owner 2026-11-20 10:3x PST: "同意，开始跑" (E3 seed 0, then P6 with the new formula; GPU 0-5, at most 2 h)
cd ~/ee451/router
DEADLINE_EPOCH=1795206633 scripts/watch_batch.sh --log results/stage0/day1/watch.log --cap-s 7200 --stop-cmd "true" -- setsid scripts/day_run.sh > results/stage0/day1/tmux.log 2>&1
echo "EXIT=$?" >> results/stage0/day1/tmux.log
