# 06 阶段 4：数据分析（步骤 4.1–4.5）与 E4

对应原计划：实现计划阶段 4（4.1 数据对齐、4.2 指标计算、4.3 健全性检查、4.4 结果表、4.5 图），
实验计划 E4（cost model 准确度，复用 E1 中 P6 的日志，不额外运行）。
遵守 `docs/plans/00_contracts.md`；凡是我认为约定需要改的地方都只写在 §5，不在本计划里自行偏离。

---

## 1. 目标与范围

**交付**

1. `analysis/analyze.py`（命令行入口）及同目录下的辅助模块，完成：
   - 4.1 按 `req_id` 对齐 load_gen CSV 与 router JSONL，切掉 warm-up，单独列出对不上的行；
   - 4.2 "指标"表中每一个指标的计算，多 seed 聚合为"每个 配置 × 策略 一行，均值 ± 标准差"；
   - 4.3 自动健全性检查，把不合格的运行标为无效并在汇总里提示；
   - 4.4 E0–E4 五张结果表（Markdown + CSV），E2 的 Δ 列，E2 / E3 / E4 落在哪个分支的自动判定及其依据数字；
   - 4.5 主图（PNG，输出到 `results/figures/`）。
2. E4 的全部分析：按 RATE 档的 MAPE、P90 绝对误差、噪声决策占比，预测 vs 实测散点图，以及误差来源的拆分。
3. 不需要 GPU 的测试：pytest + 手工可算的小夹具（fixture）。

**不包含**

- 不修改 `router.py`、`load_gen.py`、`real_ttft.py`、Slurm 脚本、`configs/`，不改 `meta.json`（原始数据只读）。
- 不重新拟合 cost model（那是 `tools/fit_cost_model.py`，步骤 3.4）；本步只读系数文件。
- 不做离散事件模拟。不产生任何不是来自真实 vLLM 运行的报告数字（约定 §6.1）。
- LMCache trace 回放的专门分析不在本步范围；本步的通用指标对 trace 运行同样可用，但"不可能命中"检查（T7-C8）
  和 rr 理论命中率检查（T7-C9）只对合成负载启用。

---

## 2. 依赖

| 依赖项 | 来自 | 本步怎么用 | 缺失 / 不符时的行为 |
|---|---|---|---|
| CSV `req_id,t,key,prefix_len,ttft_ms,prompt_tokens,cached_tokens,failed` | 步骤 2.4，约定 §4 | 客户端侧所有指标 | 缺列 → 该 run 无效（`bad_csv_schema`） |
| JSONL `type="decision"` 行 | 步骤 1.3，约定 §4 | worker 归属、`est`、`matched`、`in_flight`、`pending_ms`、`decision_us` | 缺字段 → 该 run 无效（`bad_jsonl_schema`） |
| JSONL `type="control"` 行 | 步骤 1.7 / 1.8 | 计划复制次数、k_b、P7 与 P9 的决策差异比例 | **字段名约定里没定**，本计划按 §5-Q1 假设的名字读；读不到 → 相关列为空并警告 |
| `meta.json` | 步骤 3.1 | commit、配置副本、seed、worker 数、有效标记 | 缺失 → 用 YAML 回退并警告 `no_meta` |
| `configs/<实验>.yaml` | 约定 §4 | 配置 / 策略 / seed 矩阵，`slo_ms`、`warmup_frac`、`q_len`、`calibration` | 必需，缺失直接报错退出 |
| `calibration.kv_capacity_tokens`、`calibration.q_cap` | E0（步骤 3.3） | rr 理论命中率、RATE 倍率 → 绝对 QPS | 为 null 时：rr 检查降级（见 T7-C9），QPS 用实测到达率回退 |
| `cost_model.py` + `configs/cost_model_v0.yaml` | 步骤 1.4 | 把 `(prompt_tokens, cached_tokens)` 换算成 prefill 工作量 | 假设接口 `cost_model.load(path).prefill_ms(n, c)`；若接口不同只改 `analysis/_cost.py` 这一个适配函数 |
| numpy、scipy、pandas、matplotlib、pyyaml、pytest | 实现计划包列表 | — | — |

本步**可以在阶段 1–3 完成之前开工**：所有输入格式都已由约定固定，测试用自带夹具。

---

## 3. 任务分解

### 3.0 全局约定（所有任务共用，先读）

**符号。** 一次运行（run）= 一个 `(实验, 配置, 策略, seed)`。`N` = CSV 行数，`M` = 配置里的 `num_req`，
`R` = worker 数，`L_i` = 请求 i 的 `prefix_len`，`Q` = `q_len`（256），`n_i` = `prompt_tokens`，`c_i` = `cached_tokens`，
`w_i` = JSONL 里的 `worker`，`ê_i` = `est[w_i]`，`y_i` = `ttft_ms`。

**分位数方法（全项目唯一）。** 最近秩法（nearest-rank，等价于 numpy 的 `method="inverted_cdf"`），自己实现，不依赖 numpy 版本：

```
pctl(x, p):  n = len(x);  k = min(n, max(1, ceil(p * n - 1e-9)));  return sorted(x)[k - 1]
```

选它的理由：返回的是真实观测值；不做插值，所以样本里可以含 `+inf`（见下一条）；测试里可以手算。
它比线性插值略保守（P99 取到更靠上的那个样本）。现有 `load_gen.py` 末尾用的 `statistics.quantiles` 是另一种方法，
两者在约 1000 个样本时可能差一个秩，**报告里只用 `analyze.py` 的值**。

**失败请求的处理规则（提议，见 §5-Q7）。** 失败 = CSV `failed == 1`，或 `failed == 0` 但 `ttft_ms` 为空。

- 算分位数（P50 / P90 / P95 / P99）时，失败请求**保留在样本里，TTFT 记为 `+inf`**（右删失，当作最差情况）。
  于是 P99 有限当且仅当 warm-up 之后的失败数 ≤ `n_post − ceil(0.99 · n_post)`；否则 P99 = `inf`，表里显示 `∞`，并一律算"超 SLO"。
  静默丢掉失败请求会把 P99 往下偏，这条规则把偏差方向反过来（偏保守），而且在有效运行里（失败率 < 0.5%）影响至多几个秩。
- mean TTFT 无法包含 `inf`：只对成功请求求均值，列名写明 `mean_ttft_ok_ms`，旁边永远带 `n_failed_post`。
- 命中率、预测误差只在成功且有 usage 的请求上算；不均衡度对失败请求做插补（见 T3.3）。

**标准差。** 跨 seed 的标准差一律用样本标准差（`ddof=1`）；只有 1 个 seed 时标准差为空，单元格只写均值，表注里写"单 seed"。

**键的类型。** `req_id`、`key` 在 CSV 和 JSONL 两边都按**字符串**读（`dtype=str`），防止 `"007"` 与 `7` 对不上。

**图上的文字用英文**（slides 用，且避免 matplotlib 的中文字体问题）；表头用实验计划里的中文原文。

**模块布局**（约定 §2 只列了入口文件；辅助模块放同目录，不与约定冲突）

```
analysis/analyze.py     CLI 与编排
analysis/align.py       T1–T2  加载、对齐、warm-up
analysis/metrics.py     T3–T5  单 run 指标、预测误差、扫描级指标
analysis/stats.py       T6     聚合、bootstrap、Wilson 区间
analysis/sanity.py      T7     健全性检查、rr 理论值
analysis/tables.py      T8     结果表
analysis/branches.py    T8     分支判定
analysis/figures.py     T9     图
analysis/_cost.py       cost model 适配（唯一 import cost_model 的地方）
tests/test_analysis_*.py   tests/fixtures/analysis/
```

---

### T1　发现与加载输入（4.1）

**文件发现。** `discover_runs(cfg, results_root) -> list[RunRef]`：对 YAML 里每个 `configs[].name × policies × seeds`，
期望路径 `results/<experiment>/<name>/<policy>_seed<k>.{csv,jsonl,meta.json}`。
文件名解析用正则 `^(?P<policy>.+)_seed(?P<seed>\d+)\.csv$`（策略名本身含下划线）。
矩阵里有但磁盘上没有的 run 状态记为 `missing`（不是无效）；磁盘上有但矩阵里没有的文件只警告、不处理。

**加载 CSV。** `load_csv(path) -> DataFrame`：必须有 header 且 8 列齐全；`t, ttft_ms` 转 float，
`prefix_len, prompt_tokens, cached_tokens` 转可空整数，`failed` 转 0/1；保留原始行号 `row_idx` 和 `t` 的原始字符串 `t_raw`（T7 的哈希要用）。
旧格式（如仓库里的 `load_ours.csv`，只有 `t,doc,ttft_ms`）直接判 `bad_csv_schema`，不做兼容。

**加载 JSONL。** `load_jsonl(path) -> (decisions: DataFrame, controls: list[dict], n_bad_lines: int)`：
逐行 `json.loads`；空行跳过；按 `type` 分流，未知 `type`（例如将来的 `"done"`，见 §5-Q2）原样保存在 `extras` 里不报错。
解析失败的行：若是文件最后一行（router 被杀时写了一半）计入 `n_bad_lines` 并警告；出现在中间 → run 无效（`corrupt_jsonl`）。
`decision` 行校验：`len(est) == len(matched) == len(in_flight) == len(pending_ms) == R`，`0 ≤ worker < R`。

**运行参数来源的优先级。** `num_req / warmup_frac / slo_ms / n_workers`：`meta.json` 的配置副本 → YAML。
两者不一致时用 `meta.json`（那才是当时真正跑的参数）并警告 `config_drift`。CLI 的 `--slo-ms / --warmup-frac` 覆盖一切，但输出写到带后缀的目录（见 T10）。

---

### T2　对齐与 warm-up（4.1）

`align(csv, decisions) -> (aligned: DataFrame, unmatched: DataFrame)`

1. **查重。** 任一侧出现重复 `req_id`：重复行全部移入 `unmatched`（`side = dup_csv / dup_jsonl`），run 无效（`dup_req_id`）。
2. **外连接。** 按 `req_id` 做 outer join：
   - 两边都有 → `aligned`；
   - 只在 CSV（`csv_only`）：请求没到 router 或日志丢了；
   - 只在 JSONL（`jsonl_only`）：日志里混入了别的流量或上一次运行的残留。
3. **对不上的行单独输出**到 `results/analysis/<EXP>/unmatched/<config>__<policy>_seed<k>.csv`，
   列：`req_id, side, t, ts, key, failed, is_warmup`。没有对不上的行时不写文件。
4. **warm-up 的定义。** "前 10%"按**计划发送时刻 `t`** 排序（稳定排序，`t` 相同时按 CSV 原始行号），
   `n_warm = floor(warmup_frac · N + 1e-9)`，排在前 `n_warm` 位的请求为 warm-up，`is_warmup = True`。
   - 按计划时刻而不是完成时刻、也不是 router 收到的时刻：这样 warm-up 集合只由请求序列决定，
     **同一 `(配置, seed)` 下所有策略切掉的是完全相同的那一批 `req_id`**，策略之间可以逐请求配对比较。
   - 失败的请求如果排在前 `n_warm` 位，同样属于 warm-up（按计划归属，不按结果归属）。
   - `jsonl_only` 的行没有 `t`，不属于任何一侧，不进任何指标。
5. **router 侧的 per-worker 聚合也只统计 warm-up 之后的请求**，按 `req_id` 是否属于 post 集合来筛（不是按时间筛）。
   但凡是**需要历史状态**的量（某 key 是否已在某 worker 上出现过、LRU 模拟、冷启动分类），状态要从第一个请求开始**完整回放**，
   只是事件计数时只数 post 集合里的请求。两件事不要混：*统计范围*是 post，*状态重建*是全程。
6. **时钟对齐。** CSV 的 `t` 是相对起点的秒，JSONL 的 `ts` 是 unix 秒。估计起点 `t0_hat = min_i(ts_i − t_i)`（对 `aligned` 取最小），
   `lag_ms_i = (ts_i − t_i − t0_hat) · 1000`。`lag` 反映 load_gen 实际发出时刻落后于计划的程度（加上到 router 的延迟）。
   warm-up 边界的 unix 时刻 `ts_wu` = post 集合里 `ts` 最小的那一行的 `ts`（筛 control 行用）。

`aligned` 的派生列（后续任务共用）：`is_warmup, ok（成功且 usage 齐全）, est_chosen, matched_chosen, gap2, abs_err, ape,
is_cold, cold_class, work_ms, lag_ms`。CLI 加 `--dump-aligned` 时把它写成 CSV 供人工检查。

---

### T3　单次运行的指标（4.2）

以下集合记号：`POST` = warm-up 之后的 CSV 行；`POST_OK` = 其中成功且 usage 齐全的行；`POST_M` = 其中在 `aligned` 里的行；
`POST_M_OK` = 两者的交。每个指标先在单个 run 上算，输出到 `runs.csv` 的一列。

#### T3.1　TTFT（主指标与辅助指标）

| 列名 | 公式 |
|---|---|
| `p99_ttft_ms` | `pctl({y_i 或 +inf : i ∈ POST}, 0.99)` —— **主指标** |
| `p50_ttft_ms` | `pctl(同上, 0.50)` |
| `mean_ttft_ok_ms` | `mean({y_i : i ∈ POST, 成功})` |
| `p95_ttft_ms`, `p90_ttft_ms` | 同法，p = 0.95 / 0.90（统计附加量，见 T6） |
| `n_post`, `n_failed_post` | 计数 |
| `n_tail` | `n_post − ceil(0.99 · n_post)`，即严格排在 P99 之上的样本数（1200 请求时 = 10） |
| `slo_viol_rate` | `#{i ∈ POST : 失败 或 y_i > slo_ms} / n_post`；`p99 ≤ slo` 等价于违规数 ≤ `n_tail` |

#### T3.2　Served KV hit rate（按 token 加权）

```
kv_hit_pct = 100 · Σ_{i∈POST_OK} c_i / Σ_{i∈POST_OK} n_i
```

同时输出两个辅助列（只进 CSV，不进 Markdown 表）：

- `kv_hit_ceiling_pct = 100 · Σ L_i / Σ (L_i + Q)`：问题部分是随机的、永远不命中，所以命中率有上限（8K 时 96.97%，512 时 66.67%）。
  跨前缀长度比较命中率（E2）时必须连同上限一起看。
- `kv_hit_prefix_pct = 100 · Σ min(c_i, L_i) / Σ L_i`：只看前缀部分的命中率，跨长度可比。

usage 缺失的成功请求计入 `n_usage_missing`，不进分子分母。

#### T3.3　负载不均衡度

团队定义：各 worker 累计 prefill 时间的 max / mean。关键是"每个请求的 prefill 时间"怎么取，有三种可能：

| 取法 | 含义 | 问题 |
|---|---|---|
| (a) router 的信念：`prefill_ms(n_i, matched_i[w_i])` | router 自己累加进 `pending_ms` 的值 | 用 router 的假设评价 router；router 不知道 vLLM 淘汰了什么，命中估计可能是错的 |
| (b) **模型换算实测命中**：`prefill_ms(n_i, c_i)`，`c_i` 是 vLLM 报告的 `cached_tokens` | 每个请求在**空载**下需要的 prefill 计算时间，即分到这个 worker 的"工作量" | 依赖系数；但系数拟合自单请求 profile，且只用来把 token 换成时间 |
| (c) 实测：`Σ ttft_ms` | 客户端看到的延迟之和 | 含排队和网络；过载的 worker 排队时间超线性增长，把"分配不均"和"分配不均的后果"混在一起；失败请求没有值 |

**主口径用 (b)**，理由：不均衡度要回答的是"策略把工作分得匀不匀"，这是原因而不是结果；(b) 的命中数来自 vLLM 的真实 usage，
不依赖 router 的信念，对所有策略用同一把尺子；(c) 衡量的其实是延迟，那已经由 P99 TTFT 覆盖。
换算一律用 `configs/cost_model_v0.yaml`（CLI `--work-model` 可改）——即使 E0 之后 router 改用新系数，分析侧的"工作量尺子"不变，
这样不同实验之间可比。

```
work_ms_i = prefill_ms_v0(n_i, c_i)                         i ∈ POST_M_OK
          = prefill_ms_v0(JSONL 的 n, matched_i[w_i])       i ∈ POST_M 但失败或缺 usage（插补，计入 n_work_imputed）
W_w       = Σ_{i ∈ POST_M, w_i = w} work_ms_i               w = 0..R−1（没收到请求的 worker 记 0，仍参与求均值）
imbalance = max_w W_w / mean_w W_w                          取值范围 [1, R]；ΣW = 0 时为空
```

辅助列（只进 CSV）：`imbalance_uncached_tok`（把 `work_ms_i` 换成 `n_i − c_i`，完全不依赖模型，用来交叉检查）、
`imbalance_req_count`（请求数）、`imbalance_router_belief`（口径 (a)）。`work_ms_per_worker` 以 JSON 字符串存一列。

#### T3.4　冷启动与复制开销

**冷启动的操作性定义。** 一个成功请求是"冷"的，当且仅当

```
is_cold_i = (c_i < cold_frac · L_i)        cold_frac 默认 0.5，CLI --cold-frac 可改
```

团队原定义是 `cached_tokens = 0`。改用阈值是因为 vLLM 可能只淘汰一个前缀的尾部若干 block，留下很短的残余命中
（例如只剩 16 token），严格等于 0 会把这种几乎全价的请求漏掉。严格口径 `cold_zero_count = #{c_i = 0}` 同时输出；
两者相差超过 5% 时在健全性报告里提示（见 §5-Q8）。

**分类**（回放 `aligned` 全部行，按 `ts` 升序，含 warm-up；只对 post 集合里的请求计数）：

```
placed[key]            : 该 key 至今被路由到过的 worker 集合
first_done[(key, w)]   : 该 key 在 worker w 上最早一次拿到首 token 的时刻 = min(ts + ttft_ms/1000)，失败请求不更新

对每一行 r（更新状态之前）：
    is_new_placement = key 已在 placed 中 且 r.worker 不在 placed[key] 中
    若 r 是冷的：
        key 不在 placed 中                         → first_touch       任何策略都躲不掉的首次计算
        is_new_placement                            → new_placement     该 key 已在别的 worker 上，这里是新副本或迁移
        r.ts < first_done[(key, w)]（或它还不存在）→ concurrent_miss   同一 worker 上前一个同 key 请求还没算完
        否则                                        → evict_miss        曾经热过，被淘汰了
    若 r 是热的 且（key 不在 placed 中 或 r.worker 不在 placed[key] 中）
                                                    → impossible_hit    见 T7-C8
    然后 placed[key].add(r.worker)，更新 first_done
```

`concurrent_miss` 单列出来是因为它正是"新副本上的惊群"：副本还没暖好就来了好几个请求，每个都付全价，
这会放大冷启动代价，与 H1 直接相关。`first_done` 用的是客户端 TTFT，有几毫秒误差，够用。

| 列名 | 公式（只数 POST_M_OK 中的冷请求） |
|---|---|
| `cold_count` | 冷请求总数（表里的"冷启动次数"） |
| `cold_first_touch`, `cold_new_placement`, `cold_concurrent_miss`, `cold_evict_miss` | 四类分别计数，和 = `cold_count` |
| `cold_work_ms` | `Σ prefill_ms_v0(n_i, c_i)`（表里的"冷启动总时间"，与不均衡度同一口径） |
| `cold_ttft_sum_ms` | `Σ y_i`（含排队的实测值，作为上界对照，只进 CSV） |

**复制次数。** E3 的表里 P6（没有控制周期）也有"复制次数"一栏，所以需要两个口径：

- `repl_planned`（P7 / P8 / P9）：`ts ≥ ts_wu` 的 control 行里 `new_replicas` 的条数之和。同时记 `max_k`（所有周期所有准入 key 的 k 的最大值）、
  `n_control_periods`。
- `repl_observed`（所有策略）：post 集合里 `is_new_placement` 为真的请求数（不论冷热、成败），即"该 key 的 worker 集合被扩大的次数"。
  注意它把迁移（LPT 重新放置）和未准入流量的 power-of-two 散布也算进去，所以 P8 的这个值不会是 0。

表格取值：P7 / P8 / P9 填 `repl_planned`，P6 等没有 control 行的策略填 `repl_observed` 并加上标 `obs`；两列在 CSV 里对所有策略都给出。

**P7 与 P9 的复制决策差异比例**（E3 分支 B 要用）。同一 `(配置, seed)` 下，取两者都有 control 行的周期 p，
对两边准入 key 的并集里的每个 key，取 `k7`、`k9`（未准入记 0）：

```
decision_diff_frac = #{(seed, p, key) : k7 ≠ k9} / #{(seed, p, key)}
declined_frac      = #{(seed, p, key) : k7 ≥ 2 且 k9 < k7} / #{(seed, p, key) : k7 ≥ 2}
```

另从 P9 自己的 control 行里统计不等式被拒绝的比例 `p9_reject_frac`，并把每次判断的两边数值导出到
`results/analysis/E3/replicate_checks.csv`，供"代价项在什么参数下才改变决策"的边界刻画用。

#### T3.5　路由开销

`decision_ms_{mean, p50, p99, max}` = `decision_us / 1000` 在 `POST_M` 上的统计（分位数用 `pctl`）。
`decision_ms_p99 ≥ 1` 时警告（实现计划 1.3 的期望是 < 1 ms）。

---

### T4　预测误差与 E4

#### T4.1　基本量（"指标"表里的"预测误差"，对所有策略都算；E4 的表只取 P6）

在 `POST_M_OK` 上：

```
e_i   = ê_i − y_i                     带符号误差，负 = 低估
ae_i  = |e_i|                         ape_i = ae_i / y_i
mape_pct       = 100 · mean(ape_i)
p90_abs_err_ms = pctl(ae, 0.90)
gap2_i         = est_i 升序后第 2 小 − 第 1 小      （R = 2 时就是两者之差的绝对值）
noise_frac_pct = 100 · #{i ∈ POST_M : gap2_i < p90_abs_err_ms} / |POST_M|
```

"噪声决策占比"即团队定义："两个最好的 worker 的估计差小于 P90 绝对误差的决策占比"。`p90_abs_err_ms` 用**同一个 run** 的值。
E4 的表按 RATE 档给出这三列的跨 seed 均值 ± 标准差；另给"把同一档所有 seed 的请求合并后再算"的 pooled 值（只进 CSV）。

#### T4.2　必须如实说明的四个问题，以及对应的附加列

`est[worker]` 是 router 在决策瞬间对"router 收到请求 → worker 出首 token"的预测；`ttft_ms` 是客户端测的
"发出请求 → 客户端解析到首个 `data:` 行"。两者不是同一个量，直接相减会混进四类东西：

1. **固定开销**：客户端 → router 的连接与传输、router 解析 8K–16K 字符的 JSON、经 router 转发 SSE、客户端解析。
   现有系数拟合自 `real_ttft.py` **直连 worker** 的客户端 TTFT，所以模型已含 vLLM 的 HTTP 与分词开销，但不含 router 这一跳。
   → 估计偏移 `δ = median(y_i − ê_i)`，样本取**最低 RATE 档**、`in_flight[w_i] == 0`（到达时该 worker 空闲）、
   且信念一致（见第 3 条）的请求，各 seed 合并；样本少于 30 个时 `δ` 为空、相关列不输出。
   输出 `offset_ms = δ`，以及用 `ê_i + δ` 重算的 `mape_offsetcorr_pct`、`p90_abs_err_offsetcorr_ms`。
2. **模型不描述的排队**：`pending_ms` 是"未出首 token 的请求的 prefill 之和"，相当于假设串行；
   continuous batching 下多个 prefill 并行推进、互相拖慢，队首请求已经算了多少也没扣掉。
   → 按到达时状态分层：`mape_idle_pct`（`in_flight[w_i] == 0`，只检验 `prefill_ms` 本身）与 `mape_busy_pct`（其余，检验排队模型）。
3. **缓存信念错误**：router 的命中表从不淘汰，vLLM 会淘汰。预测错可能不是时间模型错，而是 router 以为热、实际冷。
   → `belief_mismatch_i = |matched_i[w_i] − c_i| > 64`（64 token = 4 个 block 的容差）；输出 `belief_mismatch_pct`，
   以及用真实命中重算预测 `ê'_i = pending_ms_i[w_i] + prefill_ms(n_i, c_i)` 得到的 `mape_oracle_cache_pct`。
   `mape_pct − mape_oracle_cache_pct` 就是"缓存信念错误"贡献的误差，剩下的才是时间模型的误差。
   （这里的 `prefill_ms` 用 **router 当时用的那套系数**，即实验 YAML 的 `cost_model`，不是 T3.3 的固定 v0。）
4. **选择偏差**：我们只能观测被选中的 worker 的实际 TTFT，而 P6 选的正是 `est` 最小的那个。
   带噪估计的最小值系统性偏低（optimizer's curse），所以在 P6 的日志上测到的误差**不等于**模型对任意分配的误差，而且偏向低估。
   → 约定要求所有策略都记录 `est`，所以同一套代码在 E1 的 `rr` 日志上再算一遍（rr 的选择与 `est` 无关），
   作为附表 `E4_supp_by_policy`，明确标注"主表是 P6，此表仅作选择偏差对照；rr 下缓存更冷，状态分布不同"。

其他附加列：`bias_ms = mean(e_i)`、`med_signed_err_ms`、`wmape_pct = 100 · Σae / Σy`、
按冷热分层的 `mape_hot_pct / mape_cold_pct`（热请求 TTFT 只有约 43 ms，十几毫秒的固定开销就是 30% 以上的 APE，
MAPE 会被大量便宜的热请求主导，所以必须同时给 wMAPE 和分层值）、`tie_frac_pct = #{gap2_i ≤ 1e-9} / |POST_M|`
（所有 worker 估计完全相同的平局，按定义算"噪声决策"但选谁都一样，要单独报出来）、
`noise_frac_offsetcorr_pct`（阈值换成 `p90_abs_err_offsetcorr_ms`）。

**关于"噪声决策占比"口径的说明（写进表注）。** P90 绝对误差是**单个**估计的误差，而决策比较的是**两个**估计之差；
两个估计共有的偏移（上面第 1 条）在相减时抵消，不影响排序。所以按团队定义（原始 P90 绝对误差）算出的占比是偏高的上界，
`noise_frac_offsetcorr_pct` 更接近真正会选错的比例。主表按团队定义填，附表给后者。

报告措辞建议（自动写进 `E4.md` 的表注）："预测为 router 侧估计，实测为客户端 TTFT，包含约 δ ms 的转发开销；
MAPE 中约 x 个百分点来自缓存信念错误；误差在被选中的 worker 上测得，存在选择偏差。"

---

### T5　扫描级指标：SLO 下的最大可持续 QPS

**扫描组。** YAML 里除 `name / rate / num_req` 以外所有字段都相同的配置构成一个扫描组，组内按 `rate` 升序 `r_1 < … < r_m`。

**倍率 → 绝对 QPS。** 优先级：`meta.json` 的 `rate_rps`（见 §5-Q3）→ `rate_unit == rps` 时就是 `rate` →
单一前缀长度且 `calibration.q_cap` 已回填时 `rate · n_workers · q_cap[prefix_len]` →
回退为实测到达率 `(N − 1) / (t_max − t_min)` 的跨 seed 均值。用了哪种记在 `rate_source` 列。

**判定（主口径，按 seed 合并）。** 对策略 π、档位 j：

```
P̄99_j   = 该档所有有效 seed 的 p99_ttft_ms 的均值（任一 seed 为 inf 则为 inf）
status_j = pass（P̄99_j ≤ slo_ms） / fail（>） / unknown（没有有效 run）
votes_j  = （各自 p99 ≤ slo 的 seed 数， 有效 seed 数）

j* = 满足 status_1 … status_j 全为 pass 的最大 j（没有则 0）
```

| 情形 | `max_qps` | `bound` | 表里显示 |
|---|---|---|---|
| 正常：`1 ≤ j* < m` | `r_{j*}` | `eq` | `8.25 (0.75×)` |
| 全部达标：`j* = m` | `r_m` | `ge` | `≥ 11.00 (1.0×)`——是下界，不外推 |
| 一个都不达标：`status_1 = fail` | `r_1` | `lt` | `< 2.75 (0.25×)` |
| 最低档缺数据 | 空 | `unknown` | `—` |

- **非单调扫描**（`j* + 1` 之后还有 pass 的档）：主值仍取 `r_{j*}`（"可持续"意味着更低的负载也都达标；
  失败档之上的达标点在只有约 10 个尾部样本时更可能是噪声），置 `non_monotonic = True`，表里加 `†`，
  同时在 CSV 给出字面意义上"最后一个达标点" `max_pass_rate`。单调时两者相等，与团队的"取最后一个达标点"一致。
- **中间有缺档**：`j*` 停在缺档之前，置 `incomplete = True`。
- **seed 意见不一致**：`votes_{j*}` 或 `votes_{j*+1}` 不是全票时置 `unanimous = False`，表里加 `~`。
- 同时输出区间 `[r_{j*}, r_{j*+1})`：真实的最大可持续 QPS 落在其中。只有 4 档、步长 0.25× 时，**网格分辨率是这个指标的主要不确定性**，比 seed 噪声大得多，表注里要写明。
- 仅当每个 seed 都有完整的 m 档时，另按单个 seed 各算一次再给 `max_qps_seed_mean / _std`（只进 CSV）。
  时间不够、只有中等负载点跑满 3 个 seed 时这两列为空，主口径仍然可用。
- 不做插值。P99 在饱和点附近高度非线性，在 2 个点之间插值没有依据。

E0 的 `q_cap` 用同一个函数（单 worker 扫描组，见 T8-E0）。

---

### T6　多 seed 聚合与统计附加量

**聚合。** `aggregate(runs) -> summary`：按 `(experiment, config, policy)` 分组，只用有效 run（`--include-invalid` 仅供调试）。
对 `runs.csv` 的每个数值指标 `m` 输出 `m_mean`、`m_std`（ddof=1）、以及公共的 `n_seeds`、`n_seeds_valid`、`seeds`。
`summary.csv` **每个 配置 × 策略 一行**。`inf` 参与均值时结果为 `inf`。

**统计上要说清楚的事（写进每张表的自动表注）**

1. 1200 个请求、去掉 10% warm-up 后剩 1080 个，最近秩 P99 是第 1070 个，**上面只有 10 个样本**（1000 请求时是 9 个）。
   如果尾部近似指数分布、样本独立，单次运行 P99 的相对标准误约为 `sqrt(0.99 / (0.01 · 1080)) / ln(100) ≈ 6.6%`；
   我们的 TTFT 是双峰的（热约 43 ms、冷约 680 ms）加上排队造成的成串相关，实际只会更大。
2. 推论一：两次独立运行的 P99 之差的标准差至少约 9%。所以"seed 间 P99 差异 ≤ 10%"这条在系统完全可复现时也会经常被抽样噪声触发
   （3 个 seed 的极差期望值约 1.7σ ≈ 11%）。它只能做**警告**，不能当作系统有问题的证据。
3. 推论二：3 个 seed 估出的标准差本身极不可靠——自由度为 2 时，真实 σ 的 95% 区间是样本标准差的 0.52–6.3 倍。
   分支判据里"差距在 seed 方差内 / 超出方差"的比较因此功效很低：小于约 20–30% 的 P99 差别基本分辨不出来，
   "在方差内"不等于"没有差别"。
4. 因此在**不改变主指标**的前提下，旁边同时报告：

| 附加量 | 定义 | 用途 |
|---|---|---|
| `p95_ttft_ms`、`p90_ttft_ms` | 同一 `pctl`；P95 之上有约 54 个样本 | 结论的方向应该与 P99 一致；不一致就说明 P99 的差别可能是噪声 |
| `p99_ci_lo / p99_ci_hi` | 单 run 的 95% 区间，**移动块 bootstrap**：post 请求按 `t` 排序，切成长度 25 的连续块，有放回抽块拼回约 `n_post` 个，重复 B = 2000 次，取 2.5 / 97.5 百分位；失败仍记 `inf` | 画图时可选的误差带；表注给出典型宽度 |
| `p99_pooled_ms` | 同一 配置 × 策略 的所有 seed 的 post 请求合并后算一次 P99（3 个 seed 时尾部约 32 个样本） | 比单 seed 的均值稳定 |
| `slo_viol_rate` + Wilson 95% 区间 | T3.1；区间跨过 1% 时该档"是否达标"在统计上未定 | 最大 QPS 的每一档旁边标出 |
| **配对 bootstrap 的 ΔP99** | 同一 `(配置, seed)` 下两个策略的请求序列逐字节相同，按 `req_id` 配对；用**同一组块下标**对两者重采样，各算 P99，取差（或相对差 %）；多 seed 时每个 seed 独立抽块、在每次重复内对 seed 求均值；给 95% 区间 | E2 的 Δ、E3 的 P9 vs P7 的主要证据。公共随机数消掉了序列本身的随机性，比比较两个带 ± 的数有效得多 |

   bootstrap 的随机数固定（`numpy.random.default_rng(--boot-seed)`，默认 451），保证重跑分析得到同一个区间。
   块长 25 是为了保留排队造成的相邻相关；极端分位数的 bootstrap 区间已知偏窄，表注里写"近似"。
   `--no-bootstrap` 可关掉（快速检查时）。结果写 `results/analysis/<EXP>/bootstrap.csv`。
5. 报告里的措辞：凡是只凭"均值 ± 标准差不重叠 / 重叠"得出的结论，写"按团队判据"；配对 bootstrap 区间不含 0 的，才写"有统计证据"。

---

### T7　健全性检查（4.3）

`check_run(run) -> (valid, invalid_reasons, warnings)`，`check_group(...)` 处理跨 run 的检查。
**硬**检查不过 → run 无效，不进聚合，在 `sanity.md` 顶部列出；**软**检查不过 → 警告。
本步**不改 `meta.json`**，结论只写 `results/analysis/<EXP>/sanity.csv`（每 run 一行）和 `sanity.md`（给人看的汇总）。

| ID | 级别 | 检查 | 通过标准 |
|---|---|---|---|
| C1 | 硬 | 请求数 | `N == num_req` 且 `decision` 行数 `== num_req` 且两侧 `req_id` 无重复 |
| C2 | 硬 | 失败率 | `n_failed_all / N < 0.005`（**全部**请求，含 warm-up，与 `meta.json` 的口径一致）；另报 post 口径 |
| C3 | 硬 | 对齐 | `jsonl_only == 0`；`csv_only` 的行必须都是失败请求（成功却没有决策日志 = 日志丢失）。任何 `csv_only` 都列入 unmatched 并警告 |
| C4 | 硬 | schema 与取值 | T1 的字段校验；`0 ≤ c_i ≤ n_i`；JSONL 的 `policy` 与文件名一致 |
| C5 | 硬 | `meta.json` 自己标了无效 | 直接无效；`meta` 说有效而本步判无效（或反之）时额外警告 `validity_disagree` |
| C6 | 硬 | 测试数据隔离 | `meta.json` 含 `"synthetic": true` 或 `"backend": "fake"` 的 run，除非加 `--allow-synthetic`，否则拒绝处理（见 T11） |
| C7 | 硬（组） | 请求序列哈希 | 同一 `(实验, 配置, seed)` 下所有策略的 `seq_hash` 相同。`seq_hash = sha256("\n".join(f"{t_raw},{key},{prefix_len}"))`，行按 `(t, 原始行号)` 排序。不一致时：与众数不同的 run 无效；没有唯一众数则整组无效。`meta.json` 有 `workload_sha256` 时同样比较（它覆盖 prompt 正文，更强）。另算含 `req_id` 的 `reqid_hash`，只有它不一致 → 警告 `reqid_not_deterministic` 并关闭配对 bootstrap |
| C8 | 硬 | 不可能命中 | `impossible_hit` 计数（T3.4）必须为 0。随机数字串前缀不可能凭空命中，出现即说明 worker 没重启、捡到了上一次运行的 cache（违反约定 §6.3）。**对所有策略都查**；trace 回放（不同会话可能共享系统提示）时关闭 |
| C9 | 硬 / 软 | rr 命中率接近理论值 | 见下文 |
| C10 | 硬 | P8 的 k | `cacheroute_affinity` 的 control 行里出现 `k > 1` → 无效 |
| C11 | 软（组） | seed 间 P99 | 同一 配置 × 策略 有 ≥ 2 个有效 seed 时 `(max − min) / mean ≤ 0.10`，否则警告 `seed_p99_spread` 并给出数值（解读见 T6 第 2 条） |
| C12 | 软 | token 数假设 | `n_i == L_i + Q`（1 位数字 = 1 token）；JSONL 的 `n` 与 `prompt_tokens` 一致 |
| C13 | 软 | usage 完整 | 成功请求都有 `prompt_tokens / cached_tokens`；缺失比例 ≥ 0.5% 升为硬 |
| C14 | 软 | 发压端跟得上 | `pctl(lag_ms, 0.99) ≤ 100`。超过说明 load_gen 落后于计划时刻，此时从实际发出时刻起算的 TTFT 会低估用户感受到的延迟 |
| C15 | 软 | 决策耗时 | `decision_ms_p99 < 1` |
| C16 | 软 | rr 真的是轮流 | `rr` 的 run 各 worker 的决策数相差 ≤ 1 |
| C17 | 软 | 复制是否被触发 | `cacheroute` / `ours_replicate` 的 `max_k == 1` → 警告 `replication_never_triggered`；E2 中这样的格子 P7 与 P8 等价，表里标 `k=1` |
| C18 | 软 | 冷启动两种口径 | `cold_count` 与 `cold_zero_count` 相差 > 5% |
| C19 | 软 | control 行 | P7 / P8 / P9 且运行时长 > `control_period_s` 却没有 control 行 |

#### C9　rr 命中率的理论值

**设定。** R 个 worker，D 篇文档，文档 d 的热度 `p_d`、前缀长度 `L_d`，问题长度 Q，每卡 KV 容量 C（token），
共 M 个请求，前 W 个是 warm-up。命中一个前缀得到的 token 数 `h_d = 16 · floor(L_d / 16)`（block = 16；计划中的长度都是 16 的倍数，所以 `h_d = L_d`）。
问题部分是随机的，永远不命中。

**推导。**

1. *rr 把请求流等间隔抽稀。* 第 j 个请求（从 0 计）去 worker `j mod R`，是该 worker 的第 `m = floor(j / R)` 个请求。
   各请求的 key 独立同分布，所以每个 worker 看到的仍是同一热度 `p_d` 的独立引用流。
2. *容量无限时。* 请求命中当且仅当同一 worker 此前见过这篇文档：`P(hit | d, m) = 1 − (1 − p_d)^m`。
3. *容量有限时*，用 LRU 的特征时间近似（Che 近似，带对象大小）。vLLM 的前缀缓存按 block 做近似 LRU：
   文档在缓存里当且仅当它在该 worker 最近 `T_C` 个请求内被访问过；另外每个请求还留下 Q 个 token 的问题 block，
   它们不会再被命中，但同样占着位置直到被淘汰（LRU 并不知道它们是垃圾）。稳态占用等于容量：

   ```
   Σ_d L_d · (1 − exp(−p_d · T_C)) + Q · T_C = C
   ```

   左边对 `T_C` 严格递增、从 0 到无穷，所以有唯一解，用 `scipy.optimize.brentq` 在 `[0, C/Q]` 上求。
   注意这里**没有"工作集放得下就不淘汰"的特例**：即使 `Σ L_d < C`，长期没人访问的冷文档也会被后来请求的问题 block 挤出去。
4. *合并暂态与稳态*：`P(hit | d, m) = 1 − (1 − p_d)^{min(m, T_C)}`。
5. *warm-up 之后的 token 加权命中率*：

   ```
   H_rr_theory = Σ_{j=W}^{M−1} Σ_d p_d · h_d · [1 − (1 − p_d)^{min(floor(j/R), T_C)}]
                 ───────────────────────────────────────────────────────────────────
                              (M − W) · Σ_d p_d · (L_d + Q)
   ```

   `p_d` 用 CSV 里的**经验频率** `count_d / M`（这样不依赖 load_gen 对 Zipf 和巨鲸 key 的具体参数化），`L_d` 取自 CSV。

**实际用于检查的值：按真实序列回放的 LRU 模拟**（就是上面同一个模型，但以实际发生的请求序列为条件，去掉了抽样噪声）：

```
simulate_lru(per_worker_trace, C) -> 每个请求的预测 cached_tokens
    每个 worker 一条从旧到新的条目列表，条目 = (名字, 剩余 token 数)
    对该 worker 的每个请求（按 ts 顺序，文档 d，前缀长 L，问题长 Q）：
        若 d 在列表里：cached = 16 · floor(剩余 / 16)，并把该条目取出；否则 cached = 0
        依次在最新端追加 (junk_j, Q) 和 (d, L)          # 问题 block 排在文档之前，先被淘汰
        超出 = 总 token − C
        当 超出 > 0：从最旧的条目扣 min(剩余, 超出)，扣到 0 就删掉该条目   # 允许一个前缀被淘汰掉尾部，头部仍可部分命中
H_rr_sim = Σ_{post} cached / Σ_{post} (L + Q)
H_rr_inf = 同上但 C = ∞（等价于"该 key 此前是否被路由到过同一 worker"）
```

模型里"问题 block 先于文档 block 被淘汰、前缀从尾部开始淘汰"来自我对 vLLM 实现的理解（请求结束时逆序释放 block），
以及"正在使用的 block 不可淘汰"被忽略——**这两点都需要用第一次真机 rr 运行来验证**（见 §4 与 §5-Q9）。

**判定。**

- `H_meas > H_rr_inf + 1 个百分点` → 硬失败（与 C8 是同一件事的总量形式）。
- `kv_capacity_tokens` 已回填：`|H_meas − H_rr_sim| ≤ 5 个百分点` 通过；`(5, 10]` 警告；`> 10` 无效。
  另外 `H_meas < 0.5 · H_rr_sim` 时在原因里注明"prefix caching 可能没开"。
- `kv_capacity_tokens` 为 null：只做上界检查，并警告 `rr_check_capacity_unknown`。
- 报告里同时打印 `H_rr_theory`；`|H_rr_sim − H_rr_theory| > 5` 个百分点时警告（序列不像独立同分布，或模拟实现有 bug）。
- CLI `--rr-check strict|warn|off`，默认 `strict`；`warn` 把上面的"无效"降为警告（首次真机校准前用）。

容差的依据：计划阶段用假设参数（R = 3，D = 30 篇 8K，Zipf 0.8，C = 17 万 token，M = 1200）做了草算，
封闭式约 77%，按序列回放的模拟在 5 个随机序列上是 74–77%，二者相差 0–3.4 个百分点；M = 20000 时相差 < 0.5 个百分点。
也就是模型自身的离散误差约 3 个百分点，再给 vLLM 的 block 级细节留一倍余量，取 5 / 10。
**这些数字只是用来定容差的模型草算，不是实验结果，不得出现在报告里。**

`simulate_lru` 对所有策略都跑一遍，输出诊断列 `kv_hit_lru_sim_pct`（不影响有效性），用来判断 E4 里的缓存信念错误是不是淘汰造成的。

---

### T8　结果表与分支判定（4.4）

**通用规则。** 每张表输出 `results/tables/<EXP>.md` 和 `results/tables/<EXP>.csv`。
Markdown 的列与实验计划里的空表**逐列一致**，可以直接粘贴；CSV 是长表，每个量拆成 `_mean / _std / n_seeds` 三列并保留全精度，
且包含 Markdown 里没有的辅助列。Markdown 单元格格式：`均值 ± 标准差`；毫秒值 ≥ 100 取整、< 100 保留 1 位；百分比 1 位；
不均衡度 2 位；QPS 2 位；计数 1 位。单 seed 时不写 `±`。没有有效数据写 `—`。P99 为无穷写 `∞`。
每张表下面自动生成表注：SLO、warm-up 比例、worker 数（2 卡回退时醒目标出）、每格的 seed 数、无效 / 缺失的 run 数、
`n_tail`、对应的 git commit 列表、原始数据目录。SOTA 策略名后加"（重实现）"。

以下是从打乱的 PDF 文本还原出的五张表。

**E0 标定**（`configs/E0.yaml`；三列）

| 参数 | 值 | 来源 |
|---|---|---|
| 每卡 KV 容量 (token) | | vLLM 启动日志 |
| 每卡可放 8K 文档数 | | 容量 / 8448 |
| q_cap，8K 前缀 (req/s) | | 单卡 RATE 扫描 |
| q_cap，512 前缀 (req/s) | | 单卡 RATE 扫描 |
| 并发下 prefill_ms MAPE (%) | | 单卡 RATE 扫描 |

填法：第 1 行读 `calibration.kv_capacity_tokens`（本步不解析 vLLM 日志）；第 2 行 `floor(容量 / 8448)`；
第 3、4 行对 `results/E0/` 下 `n_workers = 1` 的扫描组调用 T5 的函数（`bound` 为 `ge / lt` 时照样显示 `≥ / <`），
并与 YAML 里回填的 `calibration.q_cap` 比较，不一致则警告；第 5 行对 8K 扫描组中 `rate ≤ q_cap` 的各档调用 T4.1 的 `mape_pct` 后合并，
分档数值进 CSV。E0 的输出格式约定里没有定，见 §5-Q5；并发度 1/2/4/8 的 profile 若以
`results/E0/concurrency.csv`（含 `concurrency, ttft_ms, pred_ms` 三列）形式存在，则追加一张按并发度的 MAPE 附表，不存在就跳过。

**E1 基础与 SOTA 对比**（8K，Zipf 0.8，填 `--table-rate`（默认 0.75）那一档；"最大 QPS"来自整个扫描）

| 策略 | P99 TTFT (ms) | P50 TTFT (ms) | 最大 QPS @ SLO | KV hit (%) | 不均衡度 |
|---|---|---|---|---|---|
| P1 Round robin | | | | | |
| P2 Least load | | | | | |
| P3 Cache only | | | | | |
| P4 SGLang-style（默认 / 调小阈值） | | | | | |
| P5 Dynamo-style | | | | | |
| P6 Ours-v0 | | | | | |

P4 一行两个值，单元格写 `默认值 / 调小值`（各自带 ±）；CSV 里 `sglang` 与 `sglang_tuned` 各占一行。

**E2 检验 H1**（负载 0.75× 总 q_cap；Δ = P7 相对 P8 的 P99 改善，正数表示复制有帮助）

| 前缀长度 | Zipf s | P8 affinity P99 (ms) | P7 CacheRoute P99 (ms) | Δ (%) | 冷启动次数 | 冷启动总时间 (ms) |
|---|---|---|---|---|---|---|
| 512 | 0.8 | | | | | |
| 512 | 1.2 | | | | | |
| 2K | 0.8 | | | | | |
| 2K | 1.2 | | | | | |
| 8K | 0.8 | | | | | |
| 8K | 1.2 | | | | | |

- 行由配置的 `(prefix_len, zipf_s)` 生成（从 YAML 字段读，不解析配置名），按长度、s 升序。
  如果 E2 的 YAML 还有别的维度在变（`whale_share`、B 分支新增的容量压力即 `num_docs`），每组其余字段的取值输出一张同形状的子表，标题写明取值。
- **Δ 的算法**：按 seed 配对，`Δ_s = 100 · (P99_{P8,s} − P99_{P7,s}) / P99_{P8,s}`，表里填 `mean_s(Δ_s) ± std_s(Δ_s)`。
  只有 P7、P8 在同一 seed 都有效时才配对；任一为 `∞` 时该 seed 的 Δ 为空并在表注说明。
  CSV 另给 `delta_of_means_pct`（先各自平均再相减）和配对 bootstrap 的 `delta_ci_lo / delta_ci_hi`（T6）。
- "冷启动次数 / 总时间"两列原表没说是谁的：Markdown 填 **P7** 的 `cold_count` 与 `cold_work_ms`（复制的代价在 P7 身上），
  CSV 同时给 P8 的值和两者之差，以及四类冷启动的拆分（见 §5-Q6）。
- `max_k == 1` 的格子在 Δ 后标 `k=1`（P7 退化成 P8）。

**E3 检验 H2**（混合前缀 {512, 2K, 8K, 16K}，Zipf 1.2；P99 等列填 `--table-rate` 那一档，"最大 QPS"来自扫描）

| 策略 | P99 TTFT (ms) | 最大 QPS @ SLO | KV hit (%) | 复制次数 | 冷启动总时间 (ms) |
|---|---|---|---|---|---|
| P6 Ours-v0 | | | | | |
| P7 CacheRoute | | | | | |
| P8 CacheRoute-affinity | | | | | |
| P9 Ours-replicate | | | | | |

对照组（所有前缀均为 512）输出一张同形状的表 `results/tables/E3_ctrl512.{md,csv}`。
哪个配置是对照组：扫描组的 `prefix_len` 是整数 512；是列表的为主实验。

**E4 cost model 准确度**（E1 的 P6 日志）

| RATE（× 总 q_cap） | MAPE (%) | P90 绝对误差 (ms) | 噪声决策占比 (%) |
|---|---|---|---|
| 0.25 | | | |
| 0.5 | | | |
| 0.75 | | | |
| 1.0 | | | |

行来自 E1 扫描组的各档 `rate`。附表 `E4_supp.{md,csv}` 每档一行，列为 T4.2 的全部附加列；
`E4_supp_by_policy.{md,csv}` 是 `rr` 等策略的同口径数值。该档 P6 的 P99 超过 SLO 的 3 倍时在行尾标"过载档"。

#### 分支的自动判定

输出 `results/analysis/<EXP>/branches.md`：一句结论 + 一张依据数字的表。**这只是按团队判据做的机械归类，
E2 落在哪个分支仍需团队确认（约定 §6.7）**；文件开头固定写这句话。

**噪声尺度。** 某个差值 `x`（Δ 或 δ）的跨 seed 标准差记 `σ_x`。格子的标签：

```
≥ 2 个配对 seed：  pos  若 mean(x) >  σ_x；   neg  若 mean(x) < −σ_x；   否则 noise      # 团队原话："seed 间方差大于 Δ"
只有 1 个 seed：   用配对 bootstrap 的 95% 区间：下界 > 0 → pos；上界 < 0 → neg；否则 noise；并标"单 seed，暂定"
max_k == 1：       degenerate
```

凡是按上面规则得到 `pos / neg`、但配对 bootstrap 区间跨 0 的格子，结论句里加"证据弱"。

**E2**（对每个 Zipf s 分别判，再合并）

| 分支 | 团队判据 | 机械规则（对一个 s） |
|---|---|---|
| A：H1 成立 | Δ 随前缀长度下降，8K 时 ≤ 0 | `label(512) = pos` 且 `label(8K) ∈ {noise, neg}` 且 `Δ(512) − Δ(8K) > sqrt(σ_512² + σ_8K²)` |
| B：复制一直有用 | 各长度 Δ 都显著为正 | 三个长度的标签全是 `pos`（若同时有明显下降趋势，在结论里注明差值） |
| C：被噪声淹没 | seed 间方差大于 Δ | 三个格子里至少两个是 `noise`，且不满足 A |
| 未归类 | — | 其余情况（含任何 `degenerate` 格子），列出数字交人判断 |

两个 s 结论一致 → 报该分支；不一致 → 写"分歧：s = 0.8 → X，s = 1.2 → Y"。
依据表每格给出：两个 P99、Δ 均值 ± 标准差、bootstrap 区间、标签、`max_k`、seed 数。
另打印证伪条件对应的数字：`Δ(512) − Δ(8K)` 及其噪声尺度。

**E3**（P9 对 P7，主实验配置，参考档 = `--table-rate`；其余档只作上下文列出，不用于判定，避免事后挑档）

`δ_s = 100 · (P99_{P7,s} − P99_{P9,s}) / P99_{P7,s}`（正 = P9 更好）。

| 分支 | 团队判据 | 机械规则 |
|---|---|---|
| A：P9 优于 P7 | P99 下降或最大 QPS 上升超出方差 | `label(δ) = pos`，**或** `max_qps(P9) > max_qps(P7)` 且两者相关档位都是全票（`unanimous`） |
| C：P9 比 P7 差 | P9 的 P99 更高 | `label(δ) = neg` 且最大 QPS 不占优 |
| B：相同 | 差距在方差内 | 其余；此时自动附上 `decision_diff_frac`、`declined_frac`、`p9_reject_frac`（T3.4） |

对照组（全 512）另报一行：预期 `label(δ) = noise`（P7 与 P9 趋同），不符合时提示。
如果 E2 走了 B 分支，E3 换成高容量压力的配置，分析代码不变，只是换了 YAML。

**E4**（顺带给出）：A = 四档 `mape_pct` 均 < 15；C = 最低档 > 30；B = 最低档 < 15 且最高档 ≥ 15；其余写"未归类（最低档在 15–30% 之间）"。
同时给出 MAPE 首次 ≥ 15% 的档位（"模型开始失效的负载"）。

**E1**（不互斥，逐条报告是否满足）：P3–P6 的最好者与 P1、P2 的最好者 P99 之比是否 > 2；所有策略 P99 极差是否 < 10%；
P6 是否显著高于 P3 或 P5；最高档 P2 是否最低；最高档是否所有策略都超过 SLO 的 3 倍。

---

### T9　图（4.5）

公共设置：matplotlib `Agg` 后端；`figsize = (8, 4.5)`（16:9），`dpi = 200`，字号 13，`bbox_inches="tight"`，白底；
只出 PNG；每张图右下角小字写 commit 短哈希和生成日期。每个策略的颜色、线型、标记**在所有图里固定**：

| 顺序 | `POLICY` | 图例文字 | 颜色 | 线型 | 标记 |
|---|---|---|---|---|---|
| 1 | `rr` | P1 Round robin | `#999999` | 虚线 | `o` |
| 2 | `ll` | P2 Least load | `#000000` | 虚线 | `s` |
| 3 | `cache` | P3 Cache only | `#56B4E9` | 实线 | `^` |
| 4 | `sglang` | P4 SGLang-style (reimpl., default) | `#009E73` | 实线 | `D` |
| 5 | `sglang_tuned` | P4 SGLang-style (reimpl., tuned) | `#009E73` | 点线 | `D` 空心 |
| 6 | `dynamo` | P5 Dynamo-style (reimpl.) | `#E69F00` | 实线 | `v` |
| 7 | `ours` | P6 Ours-v0 | `#D55E00` | 实线，线宽 2.4 | `o` |
| 8 | `cacheroute` | P7 CacheRoute (reimpl.) | `#0072B2` | 实线 | `P` |
| 9 | `cacheroute_affinity` | P8 CacheRoute-affinity (k=1) | `#0072B2` | 虚线 | `X` |
| 10 | `ours_replicate` | P9 Ours-replicate | `#CC79A7` | 实线，线宽 2.4 | `*` |
| 11 | `kvrouting` | P10 KVRouting | `#A6761D` | 实线 | `h` |

图例顺序就是上表的顺序（只列出图中出现的策略）。

| 文件 | 内容 | 坐标轴与细节 |
|---|---|---|
| `E1_p99_vs_rate.png` | E1 各策略 P99 TTFT 随 RATE | x：`Arrival rate (× total q_cap; 1.0× = <N> req/s)`，线性，刻度就是各档；y：`P99 TTFT (ms)`，**对数**。点 = 跨 seed 均值，误差棒 = ±1 个跨 seed 标准差（capsize 3）；单 seed 的点用空心标记、不画误差棒；各策略在 x 方向错开 ±0.006 以免误差棒重叠。SLO：`#444444` 虚水平线，右端文字 `SLO = 2000 ms`。P99 为 `∞` 的点画在图顶，用朝上的三角。无效 / 缺失的点不画、线断开 |
| `E3_p99_vs_rate.png` | E3 主实验，P6–P9 | 同上 |
| `E3_ctrl512_p99_vs_rate.png` | E3 对照组（全 512） | 同上 |
| `E2_delta_vs_prefix.png` | E2 的 Δ 随前缀长度 | x：`Prefix length (tokens)`，**log2**，刻度 512 / 2048 / 8192，标为 `512`、`2K`、`8K`；y：`Δ: P99 improvement of P7 over P8 (%)`，线性，必须包含 0；y = 0 处黑色细实线，旁注 `replication helps ↑` / `hurts ↓`。每个 Zipf s 一条线，图例顺序 `Zipf s = 0.8`、`Zipf s = 1.2`（颜色 `#0072B2`、`#D55E00`）；误差棒 = 配对 Δ 的 ±1 个跨 seed 标准差。`k=1` 的点用空心标记 |
| `E4_pred_vs_measured.png` | E4 预测 vs 实测 | `figsize = (6, 6)`。x：`Predicted TTFT, est[worker] (ms)`；y：`Measured TTFT, client side (ms)`；**两轴都是对数、范围相同、等比例**。每个点是一个 post 且成功的请求，各 seed 合并；颜色按 RATE 档（viridis 由浅到深），图例顺序 0.25×、0.5×、0.75×、1.0×；`s = 8`，`alpha = 0.35`，绘制顺序打乱（防止高负载档盖住低负载档）。`y = x` 黑色虚线，`y = 2x` 与 `y = x/2` 灰色点线。角上文字框列出各档 MAPE |
| `E4_pred_vs_measured_by_rate.png` | 同上，按档分面 | 1 × 4 小图，共享坐标轴，每格标题 `0.25×` … |
| `E4_error_vs_rate.png` | E4 误差曲线（最低可交付版本要的那张） | 上下两格共享 x（RATE）：上格 `MAPE (%)`，画 15% 与 30% 两条判据线；下格 `Noisy decisions (%)`。均带跨 seed 误差棒。不用双 y 轴 |

`--allow-synthetic` 模式下每张图斜向打半透明水印 `SYNTHETIC TEST DATA`，每张表第一行加同样的声明。

---

### T10　命令行

```
python analysis/analyze.py experiment --config configs/E1.yaml
        [--results-root results] [--out-root results]
        [--steps metrics,sanity,tables,figures]          # 默认全部
        [--table-rate 0.75]
        [--slo-ms X] [--warmup-frac X]                   # 覆盖 YAML；输出目录自动加后缀，如 E1__slo1000
        [--cold-frac 0.5] [--work-model configs/cost_model_v0.yaml]
        [--bootstrap 2000] [--boot-block 25] [--boot-seed 451] [--no-bootstrap]
        [--rr-check strict|warn|off]
        [--include-invalid] [--allow-synthetic] [--dump-aligned] [--strict]

python analysis/analyze.py e4 --config configs/E1.yaml [--policy ours] [同上选项]

python analysis/analyze.py check-run --csv X.csv --jsonl X.jsonl [--meta X.meta.json]
        [--config configs/E1.yaml --config-name len8k_s0.8_r0.75]
        # 对单个 run 打印指标和检查结果；供 run_one.sl 跑完后立即自检（顺序 4 的关口）

python analysis/analyze.py all --configs configs/E0.yaml configs/E1.yaml configs/E2.yaml configs/E3.yaml
        # 依次执行 experiment；遇到 E1 时自动接着执行 e4
```

实验类型取 YAML 的 `experiment` 字段，决定出哪张表、哪些图。

**输出位置**（约定只定了 `results/figures/`，其余是本计划的提议，见 §5-Q4）

```
results/analysis/<EXP>/runs.csv            每个 run 一行，T3–T4 的全部列
results/analysis/<EXP>/summary.csv         每个 配置 × 策略 一行，均值 ± 标准差
results/analysis/<EXP>/sweeps.csv          每个 扫描组 × 策略 一行，T5 的全部列
results/analysis/<EXP>/bootstrap.csv       T6
results/analysis/<EXP>/sanity.csv|.md      T7
results/analysis/<EXP>/branches.md         T8
results/analysis/<EXP>/unmatched/…         T2
results/tables/<EXP>.md|.csv               T8（另有 E3_ctrl512、E4_supp、E4_supp_by_policy）
results/figures/*.png                      T9
```

**退出码**：0 = 完成且无无效 run；1 = 用法或 IO 错误；2 = 完成但有无效 run（输出照常生成）；`--strict` 下有警告时返回 3。
分析是纯函数式的：同样的输入和选项重跑，输出逐字节相同（bootstrap 固定种子，图里的日期除外）。

---

### T11　不用 GPU 的测试

**原则。** 夹具是手写的测试数据，只放在 `tests/fixtures/analysis/`，**永远不放进 `results/`，永远不出现在报告里**。
每个夹具的 `meta.json` 带 `"synthetic": true`；`analyze.py` 默认拒绝处理这样的 run（T7-C6），测试里显式加 `--allow-synthetic`，
并把 `--out-root` 指到 pytest 的 `tmp_path`。期望值在测试里写成常量，是脱离 `analyze.py` 独立算出来的，
**测试不得通过调用被测函数来生成期望值**。

**夹具 F1 `tiny`**（`tests/fixtures/analysis/results/T1/tiny/rr_seed0.{csv,jsonl,meta.json}`，配置 `tests/fixtures/analysis/configs/T1.yaml`）

配置：`experiment: T1`，`n_workers: 2`，`slo_ms: 300`，`warmup_frac: 0.10`，`q_len: 256`，一个配置
`{name: tiny, num_docs: 3, prefix_len: 512, zipf_s: 0.0, whale_share: 0.0, rate: 2.0, rate_unit: rps, num_req: 20}`，
`policies: [rr]`，`seeds: [0, 1]`，`calibration.kv_capacity_tokens: 100000`。

20 个请求，`req_id = r00 … r19`，`t = 0.5 · idx`（写成三位小数），`ts = 1000.001 + t`，`worker = idx mod 2`，
`prefix_len = 512`，`prompt_tokens = n = 768`，`failed = 0`，`policy = "rr"`。

| idx | key | worker | cached_tokens | ttft_ms | est | 备注 |
|---|---|---|---|---|---|---|
| 0 | A | 0 | 0 | 100 | [60, 60] | warm-up |
| 1 | A | 1 | 0 | 100 | [30, 60] | warm-up |
| 2 | B | 0 | 0 | 100 | [60, 60] | 冷，first_touch |
| 3 | B | 1 | 0 | 100 | [30, 60] | 冷，new_placement |
| 4 | A | 0 | 512 | 40 | [30, 30] | |
| 5 | A | 1 | 512 | 40 | [30, 30] | |
| 6 | A | 0 | 512 | 40 | [30, 30] | |
| 7 | B | 1 | 512 | 40 | [30, 30] | |
| 8 | C | 0 | 0 | 400 | [60, 60] | 冷，first_touch |
| 9 | A | 1 | 512 | 40 | [260, 30] | `in_flight = [1, 0]`，`pending_ms = [230, 0]` |
| 10 | B | 0 | 512 | 40 | [30, 30] | `decision_us = 500` |
| 11 | A | 1 | 512 | 40 | [30, 30] | |
| 12 | A | 0 | 512 | 200 | [30, 230] | `in_flight = [0, 1]`，`pending_ms = [0, 200]` |
| 13 | A | 1 | 512 | 40 | [30, 30] | |
| 14 | C | 0 | 512 | 40 | [30, 30] | |
| 15 | B | 1 | 512 | 40 | [30, 30] | |
| 16 | A | 0 | 512 | 40 | [30, 30] | |
| 17 | B | 1 | 512 | 40 | [30, 30] | |
| 18 | B | 0 | 512 | 40 | [30, 30] | |
| 19 | A | 1 | 512 | 40 | [30, 30] | |

未注明的行：`in_flight = [0, 0]`，`pending_ms = [0, 0]`，`decision_us = 100`。
`matched[w]` = 该 key 此前是否到过 worker w ? 512 : 0（与真实命中一致）。
夹具里的 `est` 是为了手算方便随意取的整数，**不是** cost model 的输出。

期望值（warm-up = r00、r01；post = 18 个；分位数的秩：P50 → 第 9，P90 → 第 17，P95 / P99 → 第 18）：

| 指标 | 期望值 | 手算过程 |
|---|---|---|
| `n_warmup / n_post / n_failed_post` | 2 / 18 / 0 | |
| `p50_ttft_ms` | 40 | 排序后：14 个 40、2 个 100、200、400 |
| `p99_ttft_ms`、`p95_ttft_ms` | 400 | 第 18 个；`n_tail = 0` |
| `mean_ttft_ok_ms` | 75.5556 | 1360 / 18 |
| `slo_viol_rate`（SLO = 300） | 1 / 18 | 只有 400 超标；P99 > SLO |
| `kv_hit_pct` | 55.5556 | 15 × 512 / (18 × 768) |
| `kv_hit_ceiling_pct` / `kv_hit_prefix_pct` | 66.6667 / 83.3333 | 512 / 768；15 / 18 |
| `work_ms_per_worker` | [320.7121664, 292.5768832] | 冷 = `prefill_ms(768, 0)` = 57.5176832；热 = `prefill_ms(768, 512)` = 29.3824（取到下限项）；w0：2 冷 7 热，w1：1 冷 8 热 |
| `imbalance` | 1.045876 | 320.7121664 / 306.6445248 |
| `imbalance_uncached_tok` / `imbalance_req_count` | 1.083333 / 1.0 | [3328, 2816]；[9, 9] |
| `cold_count`（= `cold_zero_count`） | 3 | r02、r03、r08 |
| `cold_first_touch / new_placement / concurrent_miss / evict_miss` | 2 / 1 / 0 / 0 | |
| `cold_work_ms` / `cold_ttft_sum_ms` | 172.5530496 / 600 | 3 × 57.5176832；100 + 100 + 400 |
| `repl_observed` | 1 | r03（r01 在 warm-up 里，不计） |
| `mape_pct` | 33.3333 | (14 × 25% + 2 × 40% + 85% + 85%) / 18 |
| `p90_abs_err_ms` | 170 | 绝对误差排序：14 个 10、2 个 40、170、340；第 17 个 |
| `wmape_pct` / `bias_ms` | 53.6765 / −40.5556 | 730 / 1360；−730 / 18 |
| `noise_frac_pct` | 88.8889 | gap2：15 个 0、1 个 30（r03）、200（r12）、230（r09）；16 个 < 170 |
| `tie_frac_pct` | 83.3333 | 15 / 18 |
| `decision_ms_mean` / `decision_ms_p99` | 0.122222 / 0.5 | (17 × 100 + 500) / 18 微秒 |
| `rate_rps`（实测到达率回退） | 2.0 | 19 / 9.5 |
| `H_rr_sim` = `H_rr_inf` | 55.5556 | 容量远大于工作集；`impossible_hit = 0` |
| 有效性 | 有效 | rr 各 worker 9 / 9 |

`rr_seed1`：把 seed0 的每个 `ttft_ms` 乘 1.5，其余不变 → `p99 = 600`；聚合后 `p99_ttft_ms_mean = 500`，`_std = 141.4214`，
极差 / 均值 = 0.40 → 触发 `seed_p99_spread` 警告（不是无效）。

**由 F1 派生的反例**（测试里在 `tmp_path` 中复制 F1 后改一处）：

| 改动 | 期望 |
|---|---|
| r19 置 `failed = 1`、数值列留空 | `p99 = inf`，`p50 = 40`，`mean_ttft_ok_ms = 77.6471`（1320 / 17）；失败率 5% → 无效 `fail_rate` |
| 删掉 JSONL 里 r05 那行 | `csv_only = 1` 且是成功请求 → 无效；unmatched 文件 1 行；行数 19 ≠ 20 → 同时触发 C1 |
| JSONL 末尾加一行 `req_id = "zz"` 的 decision | `jsonl_only = 1` → 无效 |
| 再造一个 `ll_seed0`，CSV 与 rr 相同但 r10 的 key 改成 C | C7 `seq_hash` 不一致 |
| r02 的 `cached_tokens` 改成 512 | `impossible_hit = 1` → 无效（C8） |
| 删掉 CSV 的一行 | C1 无效 |
| CSV 换成旧格式（`t,doc,ttft_ms`） | `bad_csv_schema` |

**纯函数的单元测试**（不需要文件夹具）

| 函数 | 输入 → 期望 |
|---|---|
| `pctl` | `1..200`，p = 0.99 → 198；`1..200` 再加 2 个 `inf` → 200；`1..197` 加 3 个 `inf` → `inf` |
| 最大 QPS（SLO = 2000） | rates `[1, 2, 3, 4]`：P99 `[500, 900, 2500, 3000]` → `eq 2`；`[500, 2500, 900, 3000]` → `eq 1`、`non_monotonic`、`max_pass_rate = 3`；`[2500, 2600, 2700, 2800]` → `lt 1`；`[100, 200, 300, 400]` → `ge 4`；第 2 档缺失 `[500, —, 900, 3000]` → `eq 1`、`incomplete` |
| E2 的 Δ | P8 三个 seed `[1000, 1100, 900]`，P7 `[800, 990, 810]` → `Δ_s = [20, 10, 10]`，均值 13.3333，标准差 5.7735，标签 `pos` |
| 分支判定 | 人工构造的三张 Δ 表分别落到 A、B、C；含 `degenerate` 的落到"未归类"；E3 的 A / B / C 各一例 |
| `simulate_lru` | 容量 1024、L = 512、Q = 0，序列 `A B A C A B` → cached `[0, 0, 512, 0, 512, 0]`；容量 1600、L = 512、Q = 256，序列 `A B A C B` → `[0, 0, 512, 0, 64]`（B 被淘汰到只剩 64 token，部分命中） |
| 封闭式 vs 模拟 | 固定随机种子生成 M = 20000 的独立同分布序列（D = 30，L = 8192，Q = 256，C = 170000，R = 3，Zipf 0.8），`|H_rr_theory − H_rr_sim| < 2` 个百分点 |
| Wilson 区间、块 bootstrap | 固定种子下结果可复现；全相同样本的区间宽度为 0 |

**表与图的测试。** 表：对 F1 生成的 Markdown 与仓库里的 golden 文件逐字比较（golden 文件顶部带"测试数据"声明）；
检查表头与本文件 T8 的还原表逐列一致。图：冒烟测试——文件存在、是合法 PNG、尺寸正确；
`figures.py` 的作图函数返回 `Figure`，测试里断言 y 轴是否为对数、图例文字和顺序、SLO 线的位置、水印存在。

**端到端（本地，fake_worker，依赖阶段 1–3 完成；`@pytest.mark.integration`）。** 起 2 个 `fake_worker` + router + 新版 load_gen，
60 个请求写到 `tmp_path`，然后 `analyze.py experiment --allow-synthetic`。只断言不变量：退出码、`n_matched == num_req`、
`kv_hit ≤ ceiling`、`impossible_hit == 0`、rr 检查在 `C = ∞` 下通过（fake_worker 不淘汰）、五类输出文件都生成。
不断言任何延迟数值——fake_worker 用的就是 `prefill_ms` 本身，拿它看 E4 的误差是循环论证。

---

## 4. 验收

**本地可验（不需要 GPU）**

| 任务 | 命令 | 通过标准 |
|---|---|---|
| T1–T7 | `pytest tests/test_analysis_align.py tests/test_analysis_metrics.py tests/test_analysis_sweep.py tests/test_analysis_sanity.py -q` | 全部通过；F1 的每个期望值在容差 1e-4 内 |
| T8 | `pytest tests/test_analysis_tables.py tests/test_analysis_branches.py -q` | golden 比较通过；五张表的表头与 T8 还原的表逐列一致 |
| T9 | `pytest tests/test_analysis_figures.py -q` | 冒烟与属性断言通过 |
| T10 | `python analysis/analyze.py experiment --config tests/fixtures/analysis/configs/T1.yaml --results-root tests/fixtures/analysis/results --out-root /tmp/an_out --allow-synthetic; echo $?` | 退出码 0；`/tmp/an_out` 下有 `analysis/T1/{runs,summary,sanity}.csv`；`runs.csv` 两行，`summary.csv` 一行 |
| C6 | 同上但去掉 `--allow-synthetic` | 退出码 1，提示拒绝处理合成数据，不写任何文件 |
| 可复现 | 同一命令跑两次，`diff -r` 两个输出目录（排除 PNG） | 无差异 |
| 旧格式 | `python analysis/analyze.py check-run --csv load_ours.csv --jsonl /dev/null` | 报 `bad_csv_schema`，退出码 2，不崩溃 |
| 端到端 | `pytest -m integration tests/test_analysis_e2e_fake.py`（阶段 1–3 完成后） | 不变量全部成立 |

**必须上 CARC 真机验**

| 检查 | 时机 | 通过标准 / 要记录的东西 |
|---|---|---|
| `check-run` 对第一次真实运行 | 顺序 4（单次运行打通） | 字段齐全、对齐无缺失、退出码 0 |
| 命中时的 `cached_tokens` | 同上 | 前缀命中的请求 `c_i` 是否等于 `16 · floor(L / 16)`（已有 profile 中整串重复时是 `n − 16`）；不符则改 `h_d` 的定义和 `belief_mismatch` 的容差 |
| C12 token 数假设 | 同上 | `prompt_tokens == prefix_len + 256` 对所有请求成立 |
| rr 理论命中率的校准 | E1 第一个 rr 运行 | 记录 `H_meas / H_rr_sim / H_rr_theory`。偏差 ≤ 5 个百分点 → 保持 `strict`；系统性偏差更大 → 先用 `--rr-check warn`，把现象写进 `docs/PROGRESS.md`，等团队决定是否改淘汰模型（§5-Q9） |
| 部分命中是否真的出现 | E1 | 看 `cold_count` 与 `cold_zero_count` 的差、`0 < c_i < L_i` 的请求数，决定 `cold_frac` 是否保持 0.5 |
| E4 的固定偏移 | E1 的 P6、0.25× 档 | `offset_ms` 的大小（预期几毫秒到十几毫秒）；若 > 50 ms 说明 router 这一跳有问题，先查再报 |
| 分析耗时 | E1 全矩阵（约 84 个 run） | 含 bootstrap 在登录节点上 < 5 分钟 |
| 同一配置重跑两次 P99 差异 | 顺序 8 | 由 C11 自动给出；按 T6 的说明解读 |

---

## 5. 风险与未决问题

**对 `00_contracts.md` 的修改建议**

- **Q1　control 行没有字段名。** 约定只用文字描述了内容。本计划假设如下，请步骤 1.7 / 1.8 的计划采用同样的名字，或把定稿写回约定：
  ```
  {"type":"control","ts":float,"period":int,"policy":str,
   "admitted":[{"key":str,"lambda":float,"k":int,"workers":[int]}],
   "new_replicas":[{"key":str,"worker":int}],
   "replicate_checks":[{"key":str,"k_from":int,"lhs_ms":float,"rhs_ms":float,"accepted":bool}]}   # 仅 P9
  ```
- **Q2　建议增加一行 router 侧的完成记录（可选，但对 E4 很有价值）。**
  `{"type":"done","req_id":str,"worker":int,"ttft_router_ms":float,"status":int}`，在收到 worker 第一个 chunk 时写。
  现在 E4 只能拿 router 侧的预测去比客户端的 TTFT，转发开销只能用空闲请求的中位残差间接估计（T4.2 第 1 条）。
  有了这一行就能直接量出 `ttft_client − ttft_router`，并且冷启动分类里的"前一个请求是否已算完"也不必再近似。
  团队定义的主口径（对齐 load_gen）不变，这一行只用于附表。没有它本计划照样能跑。
- **Q3　`meta.json` 建议增加四个字段**：`rate_rps`（解析后的绝对到达率，避免分析侧和 load_gen 各算各的）、
  `workload_sha256`（对全部 prompt 与发送时刻的哈希——CSV 里没有 prompt 正文，本步的 `seq_hash` 验证不了"逐字节相同"）、
  `backend`（`"vllm"` / `"fake"`，用于 C6）、实际使用的 `q_cap`。
- **Q4　表和中间结果的输出目录约定里没有**，本计划用 `results/tables/` 与 `results/analysis/<EXP>/`，建议写进约定 §2。
- **Q5　E0 的输出格式没有约定。** 本计划假设单卡 RATE 扫描走标准的 router（1 个 worker）+ load_gen，产物与其他实验同格式，
  放在 `results/E0/`；并发度 1/2/4/8 的 profile 假设为 `results/E0/concurrency.csv`（至少含 `concurrency, ttft_ms, pred_ms`）。
  需要步骤 3.3 的计划确认。另外 E0 表第 5 行的来源写的是"单卡 RATE 扫描"，而分支表里写的是"单卡并发 1/2/4/8"，两处不一致，请团队定一个。
- **`req_id` 需要是确定性的**（同一 seed 下各策略相同，例如序号），否则逐请求配对和 `reqid_hash` 都用不了。约定目前只说"唯一"。
- **混合前缀长度时 `x_total_qcap` 用哪个 `q_cap`** 约定没说（E3）。本步靠 Q3 的 `rate_rps` 或实测到达率回避了这个问题，但 load_gen 侧需要定义。

**需要团队拍板的口径**

- **Q6　E2 表的两列冷启动数字填谁的。** 本计划 Markdown 填 P7，CSV 给 P7、P8 和差值。
- **Q7　失败请求按 `+inf` 计入分位数**（§3.0）。这是我的提议，原计划没有规定。替代方案是只在成功请求上算并单列失败数；
  在有效运行里两者最多差几个秩，但前者不会因为丢请求而显得更好。
- **Q8　冷启动用阈值（`c < 0.5 · L`）而不是严格的 `cached_tokens = 0`。** 两个口径都输出；主表用哪个请确认。
  同理，表里的"复制次数"对 P6 用观测口径、对 P7–P9 用计划口径（T3.4），两者含义不同，表注里会写明。
- **Q9　rr 理论命中率的淘汰模型与容差需要真机校准。** T7-C9 的 LRU 模型（问题 block 先淘汰、前缀从尾部淘汰、忽略在用 block）
  和 5 / 10 个百分点的容差都是计划阶段定的。第一个真机 rr 运行之后，如果实测与模拟系统性偏离，需要团队决定：
  改模型、放宽容差，还是把这项检查永久降为警告（只保留不依赖容量的 C8 作为硬检查）。
- **Q10　E3 表的 P99 填哪一档 RATE** 原表没写，本计划默认与 E1 一样填 0.75×（`--table-rate`）。
- **非单调扫描时的最大 QPS** 取"此前全部达标的最高档"而不是字面上的"最后一个达标点"（T5），两个值都输出。

**风险**

- **R1　warm-up 可能盖不住 P7 / P8 / P9 的第一个控制周期。** 这三个策略的第一个 30 s 全部走 power-of-two。
  如果一次运行只有 1 到 2 分钟（1200 个请求、到达率十几 req/s 时就是这样），第一个周期占全程的四分之一以上，远超 10% 的 warm-up，
  而且整次运行只有三四个控制周期。此时 E2 / E3 测到的 P7 很大一部分是"还没开始按 λ_b 放置"的行为。
  本步按约定只切 10%，但建议团队考虑：E2 / E3 的 `num_req` 至少覆盖 6 个控制周期；或者这两个实验的 warm-up 改为
  `max(10% 请求, 第一个控制周期)` 并对所有策略一视同仁。需要 E0 的 `q_cap` 才能算出实际时长。
- **R2　P99 的统计功效不足**（详见 T6）。预计 C11 的 10% 警告会频繁触发，E2 落入 C 分支、E3 落入 B 分支的概率被这一点抬高。
  缓解：配对 bootstrap、P95、合并 seed 的 P99。是否把请求数加倍由团队定。
- **R3　rr 理论值依赖一个未经真机验证的淘汰模型。** 若 vLLM 的实际行为（block 级淘汰顺序、正在使用的 block 不可淘汰）
  与 LRU 近似差得多，C9 会把所有 rr 运行误判为无效。所以保留了 `--rr-check warn`，并把首个真机 rr 运行作为校准点（Q9）。
  不依赖容量的 C8（不可能命中）不受影响，它才是抓"worker 没重启"的主要手段。
- **R4　最大 QPS 的分辨率只有 0.25×。** 两个策略落在同一档时这个主指标分不出高下，`≥ 1.0×` 时只是下界。
  若 E1 出现多数策略同档，建议在达标与不达标的两档之间加测一档（属于实验设计，不在本步）。
- **R5　E4 的误差无法完全归因。** 即使做了 T4.2 的四项拆分，"时间模型错"和"continuous batching 下排队模型错"仍然只能按到达时是否空闲粗分。
  报告里应写成"误差的上界与主要来源"，不写成模型系数的精确评价。
- **R6　`cost_model.py` 的接口未定**（约定 §5 只写了 `prefill_ms`）。本步只通过 `analysis/_cost.py` 一个适配函数依赖它。
- **R7　不均衡度用固定的 v0 系数换算**；如果 E0 表明 v0 在空载下也不准（> 5%），"工作量"的绝对值会偏，但各策略用同一把尺子，
  比值受影响较小；同时输出的 `imbalance_uncached_tok` 完全不依赖模型，可作佐证。

---

## 6. 预计工作量与可并行性

| 任务 | 预计（code agent 工时） | 前置 |
|---|---|---|
| T1–T2 加载、对齐、warm-up | 1.5 h | 无 |
| T3 单 run 指标（含冷启动分类） | 2.5 h | T2 |
| T4 预测误差与 E4 附加列 | 1.5 h | T2 |
| T5 最大 QPS | 1 h | T3 |
| T6 聚合、bootstrap、Wilson | 1.5 h | T3 |
| T7 健全性检查（含 LRU 模拟与封闭式） | 2.5 h | T2、T3 |
| T8 表与分支判定 | 2.5 h | T5、T6 |
| T9 图 | 2 h | T6 |
| T10 CLI 与编排 | 1 h | 全部 |
| T11 夹具与测试 | 3 h（与各任务同步写） | — |
| 合计 | 约 19 h，可压到 2 个日历日 | |

**可并行性**

- 整个阶段 4 不需要 GPU，**可与阶段 1、2、3 完全并行**，现在就能开工；只依赖约定里的格式。
- 内部：T3 / T4 / T7 在 T2 完成后可以三路并行；T8 与 T9 在 `summary.csv` 的列名定下来后可以并行。
- 与其他步骤的同步点只有三个：control 行字段名（Q1，影响 T3.4 的两个量和 E3 的 B 分支分析）、
  `cost_model.py` 接口（R6）、E0 的输出格式（Q5）。这三处都做成了"读不到就留空并警告"，不阻塞其余部分。
- 最低可交付版本（E0 表的 q_cap、E1 单 seed 扫描图、E2 的 8K 与 512 两个点、E4 误差曲线）只需要 T1–T5、T8 的四张表和 T9 的三张图，
  bootstrap（T6 的后半）和分支判定可以后补。
