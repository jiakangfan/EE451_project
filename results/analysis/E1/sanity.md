# 健全性检查：E1

有效 66，无效 17，缺失 22（共 105）。

## 无效 run（不进聚合）

- `len8k_s0.8_r0.5/rr_seed0`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r0.5/rr_seed1`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r0.5/rr_seed2`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r0.5/ll_seed0`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r0.5/ll_seed1`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r0.5/ll_seed2`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r0.5/ours_seed1`：impossible_hit
- `len8k_s0.8_r0.75/rr_seed0`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r0.75/ll_seed0`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r0.75/sglang_tuned_seed0`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r0.75/sglang_tuned_seed1`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r0.75/sglang_tuned_seed2`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r1.0/rr_seed0`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r1.0/ll_seed0`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r1.0/sglang_tuned_seed0`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r1.0/sglang_tuned_seed1`：meta_invalid, decision_count, fail_rate
- `len8k_s0.8_r1.0/sglang_tuned_seed2`：meta_invalid, decision_count, fail_rate

## 缺失 run（22 个）

- `len8k_s0.8_r0.25/rr_seed1`
- `len8k_s0.8_r0.25/rr_seed2`
- `len8k_s0.8_r0.25/ll_seed1`
- `len8k_s0.8_r0.25/ll_seed2`
- `len8k_s0.8_r0.25/cache_seed1`
- `len8k_s0.8_r0.25/cache_seed2`
- `len8k_s0.8_r0.25/sglang_seed1`
- `len8k_s0.8_r0.25/sglang_seed2`
- `len8k_s0.8_r0.25/sglang_tuned_seed1`
- `len8k_s0.8_r0.25/sglang_tuned_seed2`
- `len8k_s0.8_r0.25/dynamo_seed1`
- `len8k_s0.8_r0.25/dynamo_seed2`
- `len8k_s0.8_r0.25/ours_seed1`
- `len8k_s0.8_r0.25/ours_seed2`
- `len8k_s0.8_r0.75/rr_seed1`
- `len8k_s0.8_r0.75/rr_seed2`
- `len8k_s0.8_r0.75/ll_seed1`
- `len8k_s0.8_r0.75/ll_seed2`
- `len8k_s0.8_r1.0/rr_seed1`
- `len8k_s0.8_r1.0/rr_seed2`
- `len8k_s0.8_r1.0/ll_seed1`
- `len8k_s0.8_r1.0/ll_seed2`

## 警告

- `len8k_s0.8_r0.1/rr_seed0`：seed_p99_spread
- `len8k_s0.8_r0.1/rr_seed1`：seed_p99_spread
- `len8k_s0.8_r0.1/rr_seed2`：seed_p99_spread
- `len8k_s0.8_r0.1/ll_seed0`：seed_p99_spread
- `len8k_s0.8_r0.1/ll_seed1`：seed_p99_spread
- `len8k_s0.8_r0.1/ll_seed2`：seed_p99_spread
- `len8k_s0.8_r0.1/cache_seed0`：seed_p99_spread
- `len8k_s0.8_r0.1/cache_seed1`：seed_p99_spread
- `len8k_s0.8_r0.1/cache_seed2`：seed_p99_spread
- `len8k_s0.8_r0.1/sglang_seed0`：seed_p99_spread
- `len8k_s0.8_r0.1/sglang_seed1`：seed_p99_spread
- `len8k_s0.8_r0.1/sglang_seed2`：seed_p99_spread
- `len8k_s0.8_r0.1/sglang_tuned_seed0`：seed_p99_spread
- `len8k_s0.8_r0.1/sglang_tuned_seed1`：seed_p99_spread
- `len8k_s0.8_r0.1/sglang_tuned_seed2`：seed_p99_spread
- `len8k_s0.8_r0.5/rr_seed0`：loadgen_marked_invalid, csv_only_rows, cold_def_disagree
- `len8k_s0.8_r0.5/rr_seed1`：loadgen_marked_invalid, csv_only_rows
- `len8k_s0.8_r0.5/rr_seed2`：loadgen_marked_invalid, csv_only_rows
- `len8k_s0.8_r0.5/ll_seed0`：loadgen_marked_invalid, csv_only_rows, cold_def_disagree
- `len8k_s0.8_r0.5/ll_seed1`：loadgen_marked_invalid, csv_only_rows, cold_def_disagree
- `len8k_s0.8_r0.5/ll_seed2`：loadgen_marked_invalid, csv_only_rows, cold_def_disagree
- `len8k_s0.8_r0.5/sglang_seed0`：seed_p99_spread
- `len8k_s0.8_r0.5/sglang_seed1`：seed_p99_spread
- `len8k_s0.8_r0.5/sglang_seed2`：seed_p99_spread
- `len8k_s0.8_r0.5/sglang_tuned_seed0`：seed_p99_spread
- `len8k_s0.8_r0.5/sglang_tuned_seed1`：seed_p99_spread
- `len8k_s0.8_r0.5/sglang_tuned_seed2`：seed_p99_spread
- `len8k_s0.8_r0.5/dynamo_seed0`：seed_p99_spread
- `len8k_s0.8_r0.5/dynamo_seed1`：cold_def_disagree, seed_p99_spread
- `len8k_s0.8_r0.5/dynamo_seed2`：seed_p99_spread
- `len8k_s0.8_r0.5/ours_seed0`：cold_def_disagree, seed_p99_spread
- `len8k_s0.8_r0.5/ours_seed1`：cold_def_disagree, validity_disagree
- `len8k_s0.8_r0.5/ours_seed2`：seed_p99_spread
- `len8k_s0.8_r0.75/rr_seed0`：loadgen_marked_invalid, csv_only_rows, rr_sim_vs_theory_gap
- `len8k_s0.8_r0.75/ll_seed0`：loadgen_marked_invalid, csv_only_rows, loadgen_lag, cold_def_disagree
- `len8k_s0.8_r0.75/cache_seed0`：seed_p99_spread
- `len8k_s0.8_r0.75/cache_seed1`：seed_p99_spread
- `len8k_s0.8_r0.75/cache_seed2`：seed_p99_spread
- `len8k_s0.8_r0.75/sglang_seed0`：seed_p99_spread
- `len8k_s0.8_r0.75/sglang_seed1`：seed_p99_spread
- `len8k_s0.8_r0.75/sglang_seed2`：seed_p99_spread
- `len8k_s0.8_r0.75/sglang_tuned_seed0`：loadgen_marked_invalid, csv_only_rows, cold_def_disagree
- `len8k_s0.8_r0.75/sglang_tuned_seed1`：loadgen_marked_invalid, csv_only_rows, loadgen_lag, cold_def_disagree
- `len8k_s0.8_r0.75/sglang_tuned_seed2`：loadgen_marked_invalid, csv_only_rows, loadgen_lag, cold_def_disagree
- `len8k_s0.8_r1.0/rr_seed0`：loadgen_marked_invalid, csv_only_rows, rr_sim_vs_theory_gap, loadgen_lag
- `len8k_s0.8_r1.0/ll_seed0`：loadgen_marked_invalid, csv_only_rows, loadgen_lag
- `len8k_s0.8_r1.0/cache_seed0`：seed_p99_spread
- `len8k_s0.8_r1.0/cache_seed1`：seed_p99_spread
- `len8k_s0.8_r1.0/cache_seed2`：seed_p99_spread
- `len8k_s0.8_r1.0/sglang_seed0`：seed_p99_spread
- `len8k_s0.8_r1.0/sglang_seed1`：seed_p99_spread
- `len8k_s0.8_r1.0/sglang_seed2`：seed_p99_spread
- `len8k_s0.8_r1.0/sglang_tuned_seed0`：loadgen_marked_invalid, csv_only_rows, loadgen_lag, cold_def_disagree
- `len8k_s0.8_r1.0/sglang_tuned_seed1`：loadgen_marked_invalid, csv_only_rows, loadgen_lag, cold_def_disagree
- `len8k_s0.8_r1.0/sglang_tuned_seed2`：loadgen_marked_invalid, csv_only_rows, loadgen_lag
- `len8k_s0.8_r1.0/dynamo_seed0`：cold_def_disagree, seed_p99_spread
- `len8k_s0.8_r1.0/dynamo_seed1`：seed_p99_spread
- `len8k_s0.8_r1.0/dynamo_seed2`：seed_p99_spread
- `len8k_s0.8_r1.0/ours_seed0`：seed_p99_spread
- `len8k_s0.8_r1.0/ours_seed1`：seed_p99_spread
- `len8k_s0.8_r1.0/ours_seed2`：cold_def_disagree, seed_p99_spread

## 跨 run / 全局警告

- seed_p99_spread:len8k_s0.8_r0.1/cache:1.264
- seed_p99_spread:len8k_s0.8_r0.1/ll:0.355
- seed_p99_spread:len8k_s0.8_r0.1/rr:0.294
- seed_p99_spread:len8k_s0.8_r0.1/sglang:0.562
- seed_p99_spread:len8k_s0.8_r0.1/sglang_tuned:0.165
- seed_p99_spread:len8k_s0.8_r0.5/dynamo:0.111
- seed_p99_spread:len8k_s0.8_r0.5/ours:0.515
- seed_p99_spread:len8k_s0.8_r0.5/sglang:2.219
- seed_p99_spread:len8k_s0.8_r0.5/sglang_tuned:1.003
- seed_p99_spread:len8k_s0.8_r0.75/cache:2.324
- seed_p99_spread:len8k_s0.8_r0.75/sglang:1.094
- seed_p99_spread:len8k_s0.8_r1.0/cache:0.124
- seed_p99_spread:len8k_s0.8_r1.0/dynamo:0.103
- seed_p99_spread:len8k_s0.8_r1.0/ours:0.260
- seed_p99_spread:len8k_s0.8_r1.0/sglang:0.290

