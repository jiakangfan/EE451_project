#!/usr/bin/env bash
# owner 2026-11-20 ~12:00: P4/P5 seed 0 on tw r1.0 (group B); the day1c B steps were blocked by a run still cleaning up.
cd ~/ee451/router
L=results/stage0/day1c/B_p4p5.log
apps_B=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | wc -l)
CUDA_VISIBLE_DEVICES="" scripts/preflight.sh --group B >> $L 2>&1 || { echo "preflight B failed: NOT starting" >> $L; exit 11; }
END=$(date -d "2026-11-20 12:40:33" +%s); CAP=$(( END - $(date +%s) ))
scripts/watch_batch.sh --log results/stage0/day1c/watchB.log --cap-s $CAP --stop-cmd "true" -- setsid scripts/run_matrix.sh start --foreground --config configs/E3.yaml --group B --configs tw512x16k_drift90_r1.0 --seeds 0 --policies dynamo,sglang >> $L 2>&1
echo "EXIT=$?" >> $L
