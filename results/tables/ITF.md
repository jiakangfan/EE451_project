# ITF 结果（通用表）

## 配置 `itf_A_alone`

| 策略 | P99 TTFT (ms) | P95 TTFT (ms) | P50 TTFT (ms) | mean TTFT ok (ms) | 最大 QPS @ SLO | KV hit (%) | 不均衡度 | 冷启动次数 | 冷启动总时间 (ms) | MAPE (%) | 有效 seed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 Round robin | 4471 | 3111 | 609 | 953 | < 6.00 | 77.9 | 1.06 | 424.0 | 294956 | 52.3 | 1 |

- SLO = 2000 ms；warm-up = 前 10% 请求（含 P7–P9 的配置取 10% 与第一个控制周期中较长者，所有策略相同）；失败请求按 TTFT = ∞ 计入分位数。
- worker 数：3
- 每格有效 seed 数：1（单 seed：只写均值，无 ±）
- 无效 run：0；缺失 run：0（明细见 analysis/<EXP>/sanity.md）
- P99 之上的样本数 n_tail：21（P99 抽样噪声大，见 P95 列 / CSV）
- git commit：9f531170d9；原始数据：results/ITF/
- 最大 QPS：不插值；† = 非单调扫描（取此前全部达标的最高档），~ = seed 意见不一致，‡ = 中间缺档；≥ 为下界、< 为最低档也不达标。

## 配置 `itf_A_par`

| 策略 | P99 TTFT (ms) | P95 TTFT (ms) | P50 TTFT (ms) | mean TTFT ok (ms) | 最大 QPS @ SLO | KV hit (%) | 不均衡度 | 冷启动次数 | 冷启动总时间 (ms) | MAPE (%) | 有效 seed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 Round robin | 4481 | 3079 | 606 | 950 | < 6.00 | 77.9 | 1.05 | 424.0 | 294515 | 54.9 | 1 |

- SLO = 2000 ms；warm-up = 前 10% 请求（含 P7–P9 的配置取 10% 与第一个控制周期中较长者，所有策略相同）；失败请求按 TTFT = ∞ 计入分位数。
- worker 数：3
- 每格有效 seed 数：1（单 seed：只写均值，无 ±）
- 无效 run：0；缺失 run：0（明细见 analysis/<EXP>/sanity.md）
- P99 之上的样本数 n_tail：21（P99 抽样噪声大，见 P95 列 / CSV）
- git commit：9f531170d9；原始数据：results/ITF/
- 最大 QPS：不插值；† = 非单调扫描（取此前全部达标的最高档），~ = seed 意见不一致，‡ = 中间缺档；≥ 为下界、< 为最低档也不达标。

## 配置 `itf_B_par`

| 策略 | P99 TTFT (ms) | P95 TTFT (ms) | P50 TTFT (ms) | mean TTFT ok (ms) | 最大 QPS @ SLO | KV hit (%) | 不均衡度 | 冷启动次数 | 冷启动总时间 (ms) | MAPE (%) | 有效 seed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| P1 Round robin | 4174 | 2878 | 531 | 878 | < 6.00 | 77.9 | 1.05 | 424.0 | 294515 | 54.1 | 1 |

- SLO = 2000 ms；warm-up = 前 10% 请求（含 P7–P9 的配置取 10% 与第一个控制周期中较长者，所有策略相同）；失败请求按 TTFT = ∞ 计入分位数。
- worker 数：3
- 每格有效 seed 数：1（单 seed：只写均值，无 ±）
- 无效 run：0；缺失 run：0（明细见 analysis/<EXP>/sanity.md）
- P99 之上的样本数 n_tail：21（P99 抽样噪声大，见 P95 列 / CSV）
- git commit：9f531170d9；原始数据：results/ITF/
- 最大 QPS：不插值；† = 非单调扫描（取此前全部达标的最高档），~ = seed 意见不一致，‡ = 中间缺档；≥ 为下界、< 为最低档也不达标。
