# 健全性检查：E2

有效 4，无效 0，缺失 32（共 36）。

## 缺失 run（32 个）

- seed 1, 2：全部缺失
- `len512_s0.8_w0.6_r0.75/cacheroute_seed0`
- `len512_s0.8_w0.6_r0.75/cacheroute_affinity_seed0`
- `len2k_s0.8_w0.6_r0.75/cacheroute_seed0`
- `len2k_s0.8_w0.6_r0.75/cacheroute_affinity_seed0`
- `len2k_s1.2_w0.6_r0.75/cacheroute_seed0`
- `len2k_s1.2_w0.6_r0.75/cacheroute_affinity_seed0`
- `len8k_s0.8_w0.6_r0.75/cacheroute_seed0`
- `len8k_s0.8_w0.6_r0.75/cacheroute_affinity_seed0`

## 警告

- `len8k_s1.2_w0.6_r0.75/cacheroute_seed0`：cold_def_disagree

## 跨 run / 全局警告

- stray_file_not_in_matrix:E2/len8k_s1.2_w0.6_r0.75/ours_replicate_seed0.csv

