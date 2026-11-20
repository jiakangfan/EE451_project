# E3 对照组（所有前缀均为 512）
## 扫描组 1（prefix_len = 512）：表格配置 `ctrl512_s1.2_w0.6_r0.75`

| 策略 | P99 TTFT (ms) | 最大 QPS @ SLO | KV hit (%) | 复制次数 | 冷启动总时间 (ms) |
|---|---|---|---|---|---|
| P7 CacheRoute（重实现） | — | — | — | — | — |
| P9 Ours-replicate | — | — | — | — | — |

- SLO = 2000 ms；warm-up = 前 10% 请求（含 P7–P9 的配置取 10% 与第一个控制周期中较长者，所有策略相同）；失败请求按 TTFT = ∞ 计入分位数。
- worker 数：3
- 每格有效 seed 数：0（均值 ± 样本标准差）
- 无效 run：0；缺失 run：12（明细见 analysis/<EXP>/sanity.md）
- P99 之上的样本数 n_tail：—（P99 抽样噪声大，见 P95 列 / CSV）
- git commit：—；原始数据：results/E3/
- 最大 QPS：不插值；† = 非单调扫描（取此前全部达标的最高档），~ = seed 意见不一致，‡ = 中间缺档；≥ 为下界、< 为最低档也不达标。
- 复制次数：P7–P9 为 control 行里计划新增的副本数（warm-up 后）；其他策略为观测口径 (obs)：某 key 的 worker 集合被扩大的次数。P95 等辅助列见 CSV。
