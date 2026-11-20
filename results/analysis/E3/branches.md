# 分支判定：E3

这只是按团队判据做的机械归类，落在哪个分支仍需团队确认（约定 §6.7）。

**这只是按团队判据做的机械归类，需团队确认。** 参考档 = 0.75×，其余档不参与判定。δ = 100 · (P99_P7 − P99_P9) / P99_P7，正 = P9 更好。

**主实验 `lenmix_s1.2_w0.6_r0.75`：分支 unclassified**（缺 P7 或 P9 的有效配对数据）
- P7 P99 = — ms，P9 P99 = — ms；δ = —%（配对 seed 0，σ = —，标签 missing）
- 最大 QPS：P7 = —，P9 = —

**对照组（全 512） `ctrl512_s1.2_w0.6_r0.75`：分支 unclassified**（缺 P7 或 P9 的有效配对数据）
- P7 P99 = — ms，P9 P99 = — ms；δ = —%（配对 seed 0，σ = —，标签 missing）
- 最大 QPS：P7 = —，P9 = —
- 决策差异：decision_diff_frac = —，declined_frac = —，p9_reject_frac = —；P7 max_k = —

**主实验 `tw512x16k_drift90_r0.75`：分支 unclassified**（缺 P7 或 P9 的有效配对数据）
- P7 P99 = 10148 ms，P9 P99 = — ms；δ = —%（配对 seed 0，σ = —，标签 missing）
- 最大 QPS：P7 = < 25.56 (0.75×)，P9 = —

分支含义：A = P9 优于 P7（δ 为 pos，或最大 QPS 更高且两边全票）；C = P9 比 P7 差（δ 为 neg 且最大 QPS 不占优）；B = 差距在方差内（附 P9 的决策差异比例）。
