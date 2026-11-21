# 健全性检查：E2

有效 62，无效 10，缺失 0（共 72）。

## 无效 run（不进聚合）

- `len8k_s0.5_w0.6_r0.75/cacheroute_seed0`：meta_invalid, decision_count, fail_rate
- `len16k_s0.5_w0.6_r0.75/cacheroute_seed0`：meta_invalid, decision_count, fail_rate
- `len16k_s0.5_w0.6_r0.75/cacheroute_seed1`：meta_invalid, fail_rate
- `len16k_s0.5_w0.6_r0.75/cacheroute_seed2`：meta_invalid, fail_rate
- `len16k_s0.5_w0.6_r0.75/cacheroute_affinity_seed0`：meta_invalid, fail_rate
- `len16k_s0.5_w0.6_r0.75/cacheroute_affinity_seed1`：meta_invalid, fail_rate
- `len16k_s0.5_w0.6_r0.75/cacheroute_affinity_seed2`：meta_invalid, fail_rate
- `len16k_s0.8_w0.6_r0.75/cacheroute_seed1`：meta_invalid, fail_rate
- `len16k_s0.8_w0.6_r0.75/cacheroute_affinity_seed1`：meta_invalid, fail_rate
- `len16k_s0.8_w0.6_r0.75/cacheroute_affinity_seed2`：meta_invalid, fail_rate

## 警告

- `len512_s0.8_w0.6_r0.75/cacheroute_affinity_seed0`：seed_p99_spread
- `len512_s0.8_w0.6_r0.75/cacheroute_affinity_seed1`：seed_p99_spread
- `len512_s0.8_w0.6_r0.75/cacheroute_affinity_seed2`：seed_p99_spread
- `len512_s1.2_w0.6_r0.75/cacheroute_seed0`：seed_p99_spread
- `len512_s1.2_w0.6_r0.75/cacheroute_seed1`：seed_p99_spread
- `len512_s1.2_w0.6_r0.75/cacheroute_seed2`：seed_p99_spread
- `len512_s1.2_w0.6_r0.75/cacheroute_affinity_seed0`：seed_p99_spread
- `len512_s1.2_w0.6_r0.75/cacheroute_affinity_seed1`：seed_p99_spread
- `len512_s1.2_w0.6_r0.75/cacheroute_affinity_seed2`：seed_p99_spread
- `len2k_s0.8_w0.6_r0.75/cacheroute_seed0`：seed_p99_spread
- `len2k_s0.8_w0.6_r0.75/cacheroute_seed1`：seed_p99_spread
- `len2k_s0.8_w0.6_r0.75/cacheroute_seed2`：seed_p99_spread
- `len2k_s0.8_w0.6_r0.75/cacheroute_affinity_seed0`：seed_p99_spread
- `len2k_s0.8_w0.6_r0.75/cacheroute_affinity_seed1`：seed_p99_spread
- `len2k_s0.8_w0.6_r0.75/cacheroute_affinity_seed2`：seed_p99_spread
- `len2k_s1.2_w0.6_r0.75/cacheroute_seed0`：seed_p99_spread
- `len2k_s1.2_w0.6_r0.75/cacheroute_seed1`：seed_p99_spread
- `len2k_s1.2_w0.6_r0.75/cacheroute_seed2`：seed_p99_spread
- `len2k_s1.2_w0.6_r0.75/cacheroute_affinity_seed0`：seed_p99_spread
- `len2k_s1.2_w0.6_r0.75/cacheroute_affinity_seed1`：seed_p99_spread
- `len2k_s1.2_w0.6_r0.75/cacheroute_affinity_seed2`：seed_p99_spread
- `len8k_s0.8_w0.6_r0.75/cacheroute_seed0`：cold_def_disagree, seed_p99_spread
- `len8k_s0.8_w0.6_r0.75/cacheroute_seed1`：cold_def_disagree, seed_p99_spread
- `len8k_s0.8_w0.6_r0.75/cacheroute_seed2`：cold_def_disagree, seed_p99_spread
- `len8k_s0.8_w0.6_r0.75/cacheroute_affinity_seed0`：cold_def_disagree, seed_p99_spread
- `len8k_s0.8_w0.6_r0.75/cacheroute_affinity_seed1`：seed_p99_spread
- `len8k_s0.8_w0.6_r0.75/cacheroute_affinity_seed2`：cold_def_disagree, seed_p99_spread
- `len8k_s1.2_w0.6_r0.75/cacheroute_seed0`：cold_def_disagree, seed_p99_spread
- `len8k_s1.2_w0.6_r0.75/cacheroute_seed1`：seed_p99_spread
- `len8k_s1.2_w0.6_r0.75/cacheroute_seed2`：cold_def_disagree, seed_p99_spread
- `len8k_s1.2_w0.6_r0.75/cacheroute_affinity_seed0`：seed_p99_spread
- `len8k_s1.2_w0.6_r0.75/cacheroute_affinity_seed1`：cold_def_disagree, seed_p99_spread
- `len8k_s1.2_w0.6_r0.75/cacheroute_affinity_seed2`：cold_def_disagree, seed_p99_spread
- `len8k_s0.5_w0.6_r0.75/cacheroute_seed0`：loadgen_marked_invalid, csv_only_rows, cold_def_disagree
- `len8k_s0.5_w0.6_r0.75/cacheroute_seed1`：cold_def_disagree, seed_p99_spread
- `len8k_s0.5_w0.6_r0.75/cacheroute_seed2`：cold_def_disagree, seed_p99_spread
- `len8k_s0.5_w0.6_r0.75/cacheroute_affinity_seed0`：seed_p99_spread
- `len8k_s0.5_w0.6_r0.75/cacheroute_affinity_seed1`：seed_p99_spread
- `len8k_s0.5_w0.6_r0.75/cacheroute_affinity_seed2`：seed_p99_spread
- `len512_s0.5_w0.6_r0.75/cacheroute_affinity_seed0`：seed_p99_spread
- `len512_s0.5_w0.6_r0.75/cacheroute_affinity_seed1`：seed_p99_spread
- `len512_s0.5_w0.6_r0.75/cacheroute_affinity_seed2`：seed_p99_spread
- `len2k_s0.5_w0.6_r0.75/cacheroute_seed0`：seed_p99_spread
- `len2k_s0.5_w0.6_r0.75/cacheroute_seed1`：seed_p99_spread
- `len2k_s0.5_w0.6_r0.75/cacheroute_seed2`：seed_p99_spread
- `len2k_s0.5_w0.6_r0.75/cacheroute_affinity_seed0`：seed_p99_spread
- `len2k_s0.5_w0.6_r0.75/cacheroute_affinity_seed1`：seed_p99_spread
- `len2k_s0.5_w0.6_r0.75/cacheroute_affinity_seed2`：seed_p99_spread
- `len16k_s0.5_w0.6_r0.75/cacheroute_seed0`：loadgen_marked_invalid, csv_only_rows, cold_def_disagree
- `len16k_s0.5_w0.6_r0.75/cacheroute_seed1`：loadgen_marked_invalid, cold_def_disagree
- `len16k_s0.5_w0.6_r0.75/cacheroute_seed2`：loadgen_marked_invalid, cold_def_disagree
- `len16k_s0.5_w0.6_r0.75/cacheroute_affinity_seed0`：loadgen_marked_invalid
- `len16k_s0.5_w0.6_r0.75/cacheroute_affinity_seed1`：loadgen_marked_invalid
- `len16k_s0.5_w0.6_r0.75/cacheroute_affinity_seed2`：loadgen_marked_invalid, cold_def_disagree
- `len16k_s0.8_w0.6_r0.75/cacheroute_seed0`：cold_def_disagree
- `len16k_s0.8_w0.6_r0.75/cacheroute_seed1`：loadgen_marked_invalid, cold_def_disagree
- `len16k_s0.8_w0.6_r0.75/cacheroute_affinity_seed1`：loadgen_marked_invalid, cold_def_disagree
- `len16k_s0.8_w0.6_r0.75/cacheroute_affinity_seed2`：loadgen_marked_invalid, cold_def_disagree
- `len16k_s1.2_w0.6_r0.75/cacheroute_seed0`：cold_def_disagree, seed_p99_spread
- `len16k_s1.2_w0.6_r0.75/cacheroute_seed1`：cold_def_disagree, seed_p99_spread
- `len16k_s1.2_w0.6_r0.75/cacheroute_seed2`：cold_def_disagree, seed_p99_spread
- `len16k_s1.2_w0.6_r0.75/cacheroute_affinity_seed0`：seed_p99_spread
- `len16k_s1.2_w0.6_r0.75/cacheroute_affinity_seed1`：seed_p99_spread
- `len16k_s1.2_w0.6_r0.75/cacheroute_affinity_seed2`：cold_def_disagree, seed_p99_spread

## 跨 run / 全局警告

- seed_p99_spread:len16k_s1.2_w0.6_r0.75/cacheroute:0.406
- seed_p99_spread:len16k_s1.2_w0.6_r0.75/cacheroute_affinity:0.362
- seed_p99_spread:len2k_s0.5_w0.6_r0.75/cacheroute:0.296
- seed_p99_spread:len2k_s0.5_w0.6_r0.75/cacheroute_affinity:0.472
- seed_p99_spread:len2k_s0.8_w0.6_r0.75/cacheroute:1.000
- seed_p99_spread:len2k_s0.8_w0.6_r0.75/cacheroute_affinity:1.230
- seed_p99_spread:len2k_s1.2_w0.6_r0.75/cacheroute:0.114
- seed_p99_spread:len2k_s1.2_w0.6_r0.75/cacheroute_affinity:0.161
- seed_p99_spread:len512_s0.5_w0.6_r0.75/cacheroute_affinity:0.176
- seed_p99_spread:len512_s0.8_w0.6_r0.75/cacheroute_affinity:0.233
- seed_p99_spread:len512_s1.2_w0.6_r0.75/cacheroute:0.131
- seed_p99_spread:len512_s1.2_w0.6_r0.75/cacheroute_affinity:0.222
- seed_p99_spread:len8k_s0.5_w0.6_r0.75/cacheroute:0.125
- seed_p99_spread:len8k_s0.5_w0.6_r0.75/cacheroute_affinity:0.302
- seed_p99_spread:len8k_s0.8_w0.6_r0.75/cacheroute:0.459
- seed_p99_spread:len8k_s0.8_w0.6_r0.75/cacheroute_affinity:0.658
- seed_p99_spread:len8k_s1.2_w0.6_r0.75/cacheroute:0.803
- seed_p99_spread:len8k_s1.2_w0.6_r0.75/cacheroute_affinity:0.559
- stray_file_not_in_matrix:E2/len8k_s1.2_w0.6_r0.75/ours_replicate_seed0.csv

