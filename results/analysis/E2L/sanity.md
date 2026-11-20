# 健全性检查：E2L

有效 12，无效 6，缺失 0（共 18）。

## 无效 run（不进聚合）

- `len32k_s1.2_w0.6_r0.6/cacheroute_seed0`：meta_invalid, fail_rate
- `len32k_s1.2_w0.6_r0.6/cacheroute_seed1`：meta_invalid, fail_rate
- `len32k_s1.2_w0.6_r0.6/cacheroute_seed2`：meta_invalid, fail_rate
- `len32k_s1.2_w0.6_r0.6/cacheroute_affinity_seed0`：meta_invalid, fail_rate
- `len32k_s1.2_w0.6_r0.6/cacheroute_affinity_seed1`：meta_invalid, fail_rate
- `len32k_s1.2_w0.6_r0.6/cacheroute_affinity_seed2`：meta_invalid, fail_rate

## 警告

- `len8k_s1.2_w0.6_r0.6/cacheroute_seed0`：cold_def_disagree, seed_p99_spread
- `len8k_s1.2_w0.6_r0.6/cacheroute_seed1`：seed_p99_spread
- `len8k_s1.2_w0.6_r0.6/cacheroute_seed2`：seed_p99_spread
- `len8k_s1.2_w0.6_r0.6/cacheroute_affinity_seed0`：seed_p99_spread
- `len8k_s1.2_w0.6_r0.6/cacheroute_affinity_seed1`：seed_p99_spread
- `len8k_s1.2_w0.6_r0.6/cacheroute_affinity_seed2`：cold_def_disagree, seed_p99_spread
- `len16k_s1.2_w0.6_r0.6/cacheroute_seed0`：cold_def_disagree, seed_p99_spread
- `len16k_s1.2_w0.6_r0.6/cacheroute_seed1`：seed_p99_spread
- `len16k_s1.2_w0.6_r0.6/cacheroute_seed2`：seed_p99_spread
- `len16k_s1.2_w0.6_r0.6/cacheroute_affinity_seed0`：cold_def_disagree, seed_p99_spread
- `len16k_s1.2_w0.6_r0.6/cacheroute_affinity_seed1`：cold_def_disagree, seed_p99_spread
- `len16k_s1.2_w0.6_r0.6/cacheroute_affinity_seed2`：cold_def_disagree, seed_p99_spread
- `len32k_s1.2_w0.6_r0.6/cacheroute_seed0`：loadgen_marked_invalid
- `len32k_s1.2_w0.6_r0.6/cacheroute_seed1`：loadgen_marked_invalid
- `len32k_s1.2_w0.6_r0.6/cacheroute_seed2`：loadgen_marked_invalid
- `len32k_s1.2_w0.6_r0.6/cacheroute_affinity_seed0`：loadgen_marked_invalid
- `len32k_s1.2_w0.6_r0.6/cacheroute_affinity_seed1`：loadgen_marked_invalid
- `len32k_s1.2_w0.6_r0.6/cacheroute_affinity_seed2`：loadgen_marked_invalid

## 跨 run / 全局警告

- seed_p99_spread:len16k_s1.2_w0.6_r0.6/cacheroute:0.326
- seed_p99_spread:len16k_s1.2_w0.6_r0.6/cacheroute_affinity:0.415
- seed_p99_spread:len8k_s1.2_w0.6_r0.6/cacheroute:1.291
- seed_p99_spread:len8k_s1.2_w0.6_r0.6/cacheroute_affinity:1.219

