# 健全性检查：E3

有效 14，无效 4，缺失 114（共 132）。

## 无效 run（不进聚合）

- `lenmix_s1.2_w0.6_r1.0/ours_full_seed0`：meta_invalid, fail_rate
- `tw512x16k_drift90_r0.75/cacheroute_affinity_seed0`：meta_invalid, decision_count, fail_rate
- `tw512x16k_drift90_r0.75/ours_full_seed0`：meta_invalid, decision_count, fail_rate
- `tw512x16k_drift90_r1.0/cacheroute_affinity_seed0`：meta_invalid, decision_count, fail_rate

## 缺失 run（114 个）

- seed 1, 2：全部缺失
- `lenmix_s1.2_w0.6_r0.25/cache_seed0`
- `lenmix_s1.2_w0.6_r0.25/ours_seed0`
- `lenmix_s1.2_w0.6_r0.25/cacheroute_seed0`
- `lenmix_s1.2_w0.6_r0.25/cacheroute_affinity_seed0`
- `lenmix_s1.2_w0.6_r0.25/ours_replicate_seed0`
- `lenmix_s1.2_w0.6_r0.25/ours_full_seed0`
- `lenmix_s1.2_w0.6_r0.5/ours_seed0`
- `lenmix_s1.2_w0.6_r0.5/ours_replicate_seed0`
- `lenmix_s1.2_w0.6_r0.75/cache_seed0`
- `lenmix_s1.2_w0.6_r0.75/ours_seed0`
- `lenmix_s1.2_w0.6_r0.75/cacheroute_seed0`
- `lenmix_s1.2_w0.6_r0.75/cacheroute_affinity_seed0`
- `lenmix_s1.2_w0.6_r0.75/ours_replicate_seed0`
- `lenmix_s1.2_w0.6_r0.75/ours_full_seed0`
- `lenmix_s1.2_w0.6_r1.0/ours_seed0`
- `lenmix_s1.2_w0.6_r1.0/ours_replicate_seed0`
- `ctrl512_s1.2_w0.6_r0.75/cacheroute_seed0`
- `ctrl512_s1.2_w0.6_r0.75/ours_replicate_seed0`
- `ctrl512_s1.2_w0.6_r1.0/cacheroute_seed0`
- `ctrl512_s1.2_w0.6_r1.0/ours_replicate_seed0`
- `tw512x16k_drift90_r0.75/ours_replicate_seed0`
- `tw512x16k_drift90_r0.75/sglang_seed0`
- `tw512x16k_drift90_r0.75/dynamo_seed0`
- `tw512x16k_drift90_r1.0/ours_replicate_seed0`
- `tw512x16k_drift90_r1.0/sglang_seed0`
- `tw512x16k_drift90_r1.0/dynamo_seed0`

## 警告

- `lenmix_s1.2_w0.6_r0.5/ours_full_seed0`：replication_never_triggered
- `lenmix_s1.2_w0.6_r1.0/cache_seed0`：cold_def_disagree
- `lenmix_s1.2_w0.6_r1.0/ours_full_seed0`：loadgen_marked_invalid
- `tw512x16k_drift90_r0.75/cacheroute_affinity_seed0`：loadgen_marked_invalid, csv_only_rows
- `tw512x16k_drift90_r0.75/ours_full_seed0`：loadgen_marked_invalid, csv_only_rows
- `tw512x16k_drift90_r1.0/cacheroute_affinity_seed0`：loadgen_marked_invalid, csv_only_rows, loadgen_lag

