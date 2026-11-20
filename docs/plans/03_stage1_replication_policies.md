# 03 阶段 1：周期性复制策略（P7 / P8 / P9，可选 P10）与 `tools/check_kb.py`

对应原计划步骤：1.7（P7 `cacheroute`、P8 `cacheroute_affinity`）、1.8（P9 `ours_replicate`）、1.9（可选 P10）、
2.5（`tools/check_kb.py`），以及 1.10 中属于这三个策略的单元测试。

本文所有数值例都用现有 cost model（`00_contracts.md` §1 的系数）手算并用草稿脚本复核过；涉及 `q_cap`、KV 容量的
数字在 E0 之前都是**假设值**，文中逐处标明。

---

## 1. 目标与范围

**交付**

1. `policies/replication_core.py`：纯函数（只依赖标准库 `math`），实现"速率估计 → 准入 → k_b → LPT 放置"以及
   P9 的等待时间估计器、代价项、复制决策。router 和 `tools/check_kb.py` 调用同一份代码，保证离线检查与线上行为一致。
2. `policies/cacheroute.py`：策略类 `PeriodicReplicationPolicy`（`pick` / `on_tick`），注册 `cacheroute`（P7）
   和 `cacheroute_affinity`（P8，同一个类，`k_max = 1`）。
3. `policies/ours_replicate.py`：注册 `ours_replicate`（P9），同一个类，只替换"k_b 决策"这一步。
4. `tools/check_kb.py`：读实验 YAML，离线算每个控制周期的 λ_b、k_b，E2/E3 前置检查。
5. `tests/test_replication_core.py`、`tests/test_cacheroute_policy.py`、`tests/test_ours_replicate.py`、
   `tests/test_check_kb.py`：全部用合成速率，不需要 GPU，也不需要起 `fake_worker`。
6. 每周期的 `control` 日志行格式（§3 任务 D）。

**不包含**

- router 的 HTTP 转发、`State` 的维护、JSONL 写文件、周期定时器本身（步骤 1.1–1.5 的计划）。本步只提供
  `pick` / `on_tick`，并对定时器提出一条要求（见 §2）。
- `load_gen.py` 的负载生成（步骤 2.1）。`check_kb.py` 只导入它的生成函数。
- `q_cap`、KV 容量的测量（E0）。
- 结果分析（阶段 4）。本步只保证日志里有分析需要的字段。

**一句话总览**：三个策略共用同一条流水线，区别只在第 3 步。

```
每 T 秒:  counts → λ_b → 准入(按 λ_b 降序, 有预算) → k_target_b = max(1, ceil(λ_b / q_cap))
          → [P7: k_b = k_target_b] [P8: k_b = 1] [P9: 从已有份数起逐份判断不等式, 上限 k_target_b]
          → LPT 放置(sticky) → 路由表 T(b)
周期内:   准入 key → T(b) 中 in_flight 最小者;  未准入 key 与第 0 周期 → power-of-two
```

---

## 2. 依赖

| 依赖 | 来自 | 本步怎么用 |
|---|---|---|
| `Policy` / `State` / `Req` 接口 | `00_contracts.md` §5，步骤 1.5 | `pick(req, state, now)`、`on_tick(state, now)`；只读 `state.in_flight`、`state.pending_ms`、`state.matched()` |
| `cost_model.prefill_ms(n, c)` | 步骤 1.4 | LPT 权重、P9 的 W 估计与代价项。以可调用对象注入策略，测试里直接传现有公式 |
| 环境变量 `Q_CAP`、`CONTROL_PERIOD_S`、`POLICY_PARAMS` | `00_contracts.md` §4 | 见任务 E |
| router 的周期定时器 | 步骤 1.3/1.5 | **要求**：router 每 `CONTROL_PERIOD_S` 秒调用一次 `policy.on_tick(state, now)`，把非 `None` 的返回值原样写成一行 JSONL；`now` 与决策日志的 `ts` 用同一个时钟。定时器从 router 启动算还是从第一个请求算都可以，策略内部按实际经过时间算 λ（任务 B3），但推荐从第一个请求起算（见未决问题 Q10） |
| `load_gen` 的可导入函数 | 步骤 2.1（`04_stage2_loadgen_configs.md` 的 T1、T2） | `check_kb.py` 用 `load_experiment(path)`、`resolve(exp, name, q_cap=...) -> Resolved`（取 `probs`、`doc_len`、`n_workers`、`rate`、`rate_unit`、`q_cap_eff`、`rate_rps`、`num_req`、`expected_duration_s`）和 `build_workload(res, seed, materialize=False)`（取 `t`、`key_idx`）。硬性要求是**份额和序列只有一处实现**，`check_kb` 不得自己再写一遍 Zipf 或 YAML 解析 |
| E0 标定值 | E0 | `q_cap`（按前缀长度）、`kv_capacity_tokens`。E0 之前单元测试和 `check_kb` 的"相对模式"都不需要它们 |

---

## 3. 任务分解

### 3.0 解释清单（原计划没写清的规则，本文的读法与备选）

原计划对 CacheRoute 只有一句话描述（"按 λ_b 排序准入，k_b = max(1, ⌈λ_b / q_cap⌉)，LPT 放置；周期内在 T(b) 中选最
空闲的；未准入流量用 power-of-two"），没有公开代码，我们手里也没有论文的 Algorithm 1 原文。下表每一行都是本文做的
解释。"影响结论"一列为"是"的都进了 §5 的未决问题。所有备选读法都做成 `POLICY_PARAMS` 里的参数，默认值即本文读法。

| # | 规则 | 本文读法（默认） | 备选读法 | 影响结论 |
|---|---|---|---|---|
| I1 | "按 λ_b 排序准入"的预算 | 按 λ_b 降序累加 u_b = λ_b / q_cap(n_b)，累计不超过 `admit_budget × R`（默认 1.0，即准入流量不超过集群总 q_cap）；超出的 key 及上周期没出现的 key 为未准入 | (a) 不设预算，见过就准入；(b) 固定表大小 top-M；(c) 最低速率门槛；(d) 按 KV 容量设预算 | 是（Q6） |
| I2 | 混合前缀长度时 q_cap 取哪个 | 按 key 的前缀长度查 `q_cap_by_len`，没有则用标量 `Q_CAP` | 所有 key 用同一个标量 | 是（Q5） |
| I3 | LPT 里一个 key 的"处理时间" | p_b = λ_b × s_b，s_b = prefill_ms(N_b, n_b)（热命中时的单请求代价，N_b = 前缀 + 问题） | λ_b（按请求数）；u_b（按 q_cap 归一） | 等长前缀下三者完全等价；只影响混合长度（Q5） |
| I4 | LPT 的作业粒度 | 每份副本是一个作业，大小 p_b / k_b；所有作业按大小降序，依次放到"当前负载最小且还没有该 key"的 worker | 按 key 降序，一次放完该 key 的 k_b 份 | 否 |
| I5 | 跨周期是否保留已有放置 | 保留（sticky）：准入 key 先沿用上次的 worker，只有缺的份数才走 LPT | 每周期从空表重排（论文字面的"LPT 放置"） | 是（Q4） |
| I6 | k_b 变小时丢哪份 | 丢最后加入的（T(b) 是有序表，主副本在前） | 丢负载最高的 | 否 |
| I7 | "最空闲"的定义 | `in_flight` 最小；并列时按 key 自己的轮转指针在并列者中轮流 | `pending_ms` 最小；`est` 最小；并列取下标最小 | 可能（Q9） |
| I8 | power-of-two 比较什么 | 随机取 2 个不同 worker，选 `in_flight` 小的 | 比较 `pending_ms` | 否 |
| I9 | λ_b 的估计窗口 | 上一周期计数 ÷ 实际经过秒数；窗口 1 个周期 | 多周期滑动窗口（`rate_window_periods`） | 否（影响噪声） |
| I10 | ⌈·⌉ 的边界 | `ceil(u − 1e-9)`，u 恰好为整数时不进位 | — | 否 |
| I11 | P9 能否超过 P7 的份数 | 不能：P9 只对"P7 会加的那些副本"逐份行使否决 | 份数完全由不等式决定，上限为 worker 数 | 是（Q3） |
| I12 | W_b^{k} 的估计器 | 每个 worker 一个 M/G/1（多类确定性服务时间），见任务 C1 | 用上周期实测的 `pending_ms` 均值 | 是（Q1） |
| I13 | 代价为 0 时的退化 | 判定式写成 `θ·C == 0 or LHS > θ·C` | 严格 `LHS > θ·C`（此时估计收益 ≤ 0 的副本不会加，P9 ≠ P7） | 是（Q2） |
| I14 | 冷启动代价的形式 | prefill_ms(n_b, 0)，n_b 为前缀 token 数（约定原文） | 边际代价 prefill_ms(N_b, 0) − prefill_ms(N_b, n_b) | 否（8K 时 674.7 对 656.3） |
| I15 | 不等式左边算谁的等待 | 只算 key b 自己的请求（原计划公式） | 全系统所有请求的等待变化 | 可能（日志里两个都记） |
| I16 | 分支 B 的"挤占容量"代价 | LRU 的 Che 近似，含问题后缀的垃圾流量项，见任务 C2 | 按速率最低的受害者逐个计 | 是（Q8） |
| I17 | 第 0 周期的路由 | power-of-two（约定原文） | 按 key 哈希固定到一个 worker | 是（Q7） |
| I18 | `whale_share` 的语义 | 巨鲸 key 的总份额恰好等于该值，其余 key 按 Zipf 分剩下的（与 `04` 计划 T2 一致，`check_kb` 直接用 `Resolved.probs`，不自己实现） | 在 Zipf 之上叠加 | 否 |

### 任务 A：`policies/replication_core.py`（步骤 1.7 / 1.8 的公共部分）

纯函数，不读时钟、不读环境变量、不产生随机数。

**A1 数据结构**

```
KeyStat:
    key: str
    count: int            # 窗口内请求数
    lam: float            # req/s
    n_prefix: int         # n_b，来自 req.prefix_len（最近一次）
    n_total: int          # N_b，窗口内 req.n 的均值取整
    s_hot_ms: float       # prefill_ms(N_b, n_b)
    u: float              # lam / q_cap(n_prefix)
    w_obs_ms: float|None  # 窗口内该 key 的请求在决策时看到的 pending_ms[选中 worker] 均值，只进日志

PlannerConfig:
    n_workers: int (R);  period_s: float (T);  q_cap: float;  q_cap_by_len: dict[int,float] | None
    prefill_ms: Callable[[int,int], float]
    以及任务 E 表中的全部参数

Plan:
    admitted: list[str]              # 准入顺序
    not_admitted: list[str]
    k_target: dict[str,int];  k: dict[str,int]
    table: dict[str, list[int]]      # T(b)，有序，主副本在前
    load: list[float]                # 每个 worker 的计划负载（LPT 权重之和）
    added:   list[dict]              # {"key","worker","kind": "primary"|"replica"}
    dropped: list[dict]              # {"key","worker","reason": "shrink"|"deadmit"}
    decisions: list[dict]            # 只有 P9 非空，见任务 D
```

**A2 速率与每 key 统计** — `build_stats(counts, sum_n, last_prefix, elapsed_s, cfg) -> list[KeyStat]`

- `lam = count / elapsed_s`。`elapsed_s` 由调用方给（router 里是实际经过时间，`check_kb` 里是 T）。
- `q_cap(n_prefix)`：若 `q_cap_by_len` 存在，先精确匹配；否则取 `|log(n_prefix) − log(L)|` 最小的 L；没有
  `q_cap_by_len` 就用标量 `q_cap`。
- `n_prefix` 缺失（0 或 None）时退回 `max(n_total − 256, 0)`（与约定 §4 一致）。

**A3 准入** — `admit(stats, cfg) -> (admitted, not_admitted)`

```
cands = [s for s in stats if s.count >= admit_min_count]        # 默认 1
sort cands by (-lam, key)
cum = 0; admitted = []
for s in cands:
    if admitted 非空 and (cum + s.u > admit_budget * R + 1e-9  or  len(admitted) == admit_max_keys):
        break                         # 前缀规则：第一个放不下的 key 之后全部不准入
    admitted.append(s.key); cum += s.u
not_admitted = 其余 cands
```

第一个 key 无条件准入（否则单个超大 key 会让表为空）。`admit_budget = inf`（JSON 里写 `null`）即备选读法 (a)。

**A4 目标份数** — `k_target(s, cfg) = min(k_max, R, max(1, ceil(s.u − 1e-9)))`

`k_max` 默认 R；P8 设 `k_max = 1`。只拿到 2 张卡时 R = 2，自动封顶为 2。

**A5 LPT 放置** — `lpt_place(admitted, k, weight, home, cfg) -> (table, load)`

`weight[b]` 是 p_b（由 `lpt_weight` 决定：`lambda_s` → λ_b × s_hot_ms；`lambda` → λ_b；`u` → u_b）。
`home[b]` 是该 key 最近一次在表里的 T(b)（跨周期保留，key 掉出准入后也不删）。

```
table = {}; load = [0.0] * R; jobs = []
for b in admitted:                                   # 保留阶段
    prev = home.get(b, []) if sticky else []
    keep = prev[: k[b]]                              # k 变小时丢表尾（最后加入的）
    table[b] = list(keep)
    for w in keep: load[w] += weight[b] / k[b]
    for j in range(k[b] - len(keep)): jobs.append((weight[b] / k[b], b, j))
sort jobs by (-size, key, j)                         # LPT：大的先放
for (size, b, j) in jobs:                            # 补齐阶段
    w = argmin over {i not in table[b]} of (round(load[i], 9), i)
    table[b].append(w); load[w] += size
return table, load
```

- `round(load, 9)` 是为了让浮点误差不影响并列判断；并列取下标最小。整个函数是确定性的。
- 不做主动再平衡：已有放置永不移动，只有新 key、新副本、缩容会改表。对平稳的合成负载这已足够；trace 回放下
  负载漂移导致的失衡记为已知限制。

**A6 周期规划** — `plan_period(stats, home, prev_table, cfg, decide_k) -> Plan`

`prev_table` 是上一周期生效的表（第一次规划时为空 dict），只用来算 `dropped` 里的 `deadmit`；`home` 里可能还留着
很久以前掉出准入的 key，不能用它来判断"这次才掉出"。

```
admitted, not_admitted = admit(stats, cfg)
kt = {b: k_target(stat[b], cfg) for b in admitted}
weight = {b: p_b}
k, decisions = decide_k(admitted, kt, weight, home, stats, cfg)     # P7/P8: 直接返回 (kt, [])
table, load = lpt_place(admitted, k, weight, home, cfg)
added   = table 中不在 home[b] 里的 (b, w)；该 key 的 home 为空且 w 是 table[b][0] 时 kind = "primary"，否则 "replica"
dropped = 准入 key 的 home[b] 中不在 table[b] 里的 (b, w, "shrink")，
          以及 prev_table 里有、这次未准入的 key 的全部 (b, w, "deadmit")
```

`plan_period` 不修改 `home`；调用方在采纳计划后做 `home[b] = table[b]`（只更新准入的 key）。

**A7 手算例（必须做成单元测试）**

设定：R = 3，T = 30 s，标量 q_cap = 4.0 req/s（**假设值**），所有 key 前缀 8192、问题 256，
s_hot = prefill_ms(8448, 8192) = 43.2064 ms。等长时 p_b ∝ λ_b，下面负载用 req/s 表示（乘 43.2064 即 `lambda_s` 权重）。
总到达率 9.0 req/s = 0.75 × 3 × q_cap，A 是占 46.7% 的巨鲸。

周期 1 的输入（上一周期计数，elapsed = 30 s，`home` 为空）：

| key | count | λ_b | u_b | P7 的 k_b |
|---|---|---|---|---|
| A | 126 | 4.2 | 1.05 | 2 |
| B | 60 | 2.0 | 0.50 | 1 |
| C | 36 | 1.2 | 0.30 | 1 |
| D | 27 | 0.9 | 0.225 | 1 |
| E | 12 | 0.4 | 0.10 | 1 |
| F | 9 | 0.3 | 0.075 | 1 |

Σu = 2.25 ≤ 3.0，全部准入，准入顺序 A, B, C, D, E, F。

P7：作业降序为 A(2.1), A(2.1), B(2.0), C(1.2), D(0.9), E(0.4), F(0.3)。

| 步 | 作业 | 放到 | 放后负载 [w0, w1, w2] |
|---|---|---|---|
| 1 | A#1 2.1 | w0（全 0，取下标最小） | [2.1, 0, 0] |
| 2 | A#2 2.1 | w1（不能再放 w0） | [2.1, 2.1, 0] |
| 3 | B 2.0 | w2 | [2.1, 2.1, 2.0] |
| 4 | C 1.2 | w2 | [2.1, 2.1, 3.2] |
| 5 | D 0.9 | w0（w0、w1 并列，取下标最小） | [3.0, 2.1, 3.2] |
| 6 | E 0.4 | w1 | [3.0, 2.5, 3.2] |
| 7 | F 0.3 | w1 | [3.0, 2.8, 3.2] |

**P7 周期 1 路由表**：A:[0,1]，B:[2]，C:[2]，D:[0]，E:[1]，F:[1]；负载 [3.0, 2.8, 3.2]。

P8（同一输入，k 全为 1）：A 4.2→w0，B 2.0→w1，C 1.2→w2，D 0.9→w2，E 0.4→w1，F 0.3→w2。
**P8 周期 1 路由表**：A:[0]，B:[1]，C:[2]，D:[2]，E:[1]，F:[2]；负载 [4.2, 2.4, 2.4]。

周期 2（检验 sticky、缩容、新 key、掉出准入）。计数：A 96（λ 3.2，u 0.8，k 1），B 126（4.2，1.05，k 2），
C 36，D 27，E 0，F 9，G 12（新 key，λ 0.4）。Σu = 2.55。准入顺序 B, A, C, D, G, F。`home` 为 P7 周期 1 的表。

- 保留阶段：B 留 [2]（缺 1 份）；A 留 [0]（k 从 2 变 1，丢 w1）；C [2]；D [0]；F [1]；G 无。
  负载：w0 = A 3.2 + D 0.9 = 4.1；w1 = F 0.3；w2 = B 2.1 + C 1.2 = 3.3。
- 补齐阶段：B#2 (2.1) → w1 → [4.1, 2.4, 3.3]；G (0.4) → w1 → [4.1, 2.8, 3.3]。
- **P7 周期 2 路由表**：B:[2,1]，A:[0]，C:[2]，D:[0]，G:[1]，F:[1]。
  `added` = (B, 1, replica)、(G, 1, primary)；`dropped` = (A, 1, shrink)、(E, 1, deadmit)；`home["E"]` 仍为 [1]。
- 对照：`sticky = false` 时同一输入得到 B:[1,2]，A:[0]，C:[1]，D:[2]，G:[2]，F:[0]，6 个 key 里 4 个搬了家。
  这说明 I5 的选择会直接决定冷启动次数。

### 任务 B：`policies/cacheroute.py`（P7、P8，步骤 1.7）

**B1 构造**

`PeriodicReplicationPolicy(name, n_workers, period_s, q_cap, params: dict, prefill_ms, decide_k)`。
具体怎么注册进 `POLICY` 取值表服从步骤 1.5 的计划；本步只要求能拿到这些值。`Q_CAP` 未设置时在启动阶段报错退出
（P8 也要求，因为准入预算用到 u_b）。

内部状态（策略自己的，不写 `State`）：

```
period: int = 0                    # 0 = bootstrap
table: dict[str, list[int]] | None = None
home: dict[str, list[int]] = {}
counts, sum_n: dict[str,int];  last_prefix: dict[str,int];  last_req: dict[str,Req]
obs_wait_sum: dict[str,float]      # w_obs 用
rr_cursor: dict[str,int]
window_start: float | None         # 第一个请求到达时置为 now
rng = random.Random(params.seed)   # 只用于 power-of-two
```

**B2 `pick(req, state, now) -> int`**

```
if window_start is None: window_start = now
记账: counts[key] += 1; sum_n[key] += req.n; last_prefix[key] = req.prefix_len; last_req[key] = req
if table is None:                        # 第 0 周期
    i = bootstrap(req, state)            # 默认 p2c；bootstrap = "hash" 时为 crc32(key) % R
elif key in table:
    cands = table[key]
    m = min(idle(state, w) for w in cands)
    tied = [w for w in cands if idle(state, w) == m]          # 保持 T(b) 的顺序
    i = tied[rr_cursor[key] % len(tied)]; rr_cursor[key] += 1
else:
    i = p2c(state)
obs_wait_sum[key] += state.pending_ms[i]
return i
```

- `idle(state, w)`：`idle_metric = "in_flight"`（默认）→ `state.in_flight[w]`；`"pending_ms"` →
  `round(state.pending_ms[w], 3)`；`"est"` → `round(state.est(req, w), 3)`。三个策略必须用同一个取值，
  否则 P7 与 P9 的差别就不只来自复制决策。
- 并列轮转的理由：低负载下 `in_flight` 经常全为 0，若并列取下标最小，流量会长期压在主副本上，副本很少被访问，
  在容量压力下更容易被 LRU 淘汰，反复冷启动。轮转是确定性的，不引入额外随机数。
- `p2c(state)`：R = 1 返回 0；否则 `a, b = rng.sample(range(R), 2)`，返回 `in_flight` 较小者，相等取 a。
  R = 2 时等价于 least-load。
- 决策耗时：查表 + 至多 R 次比较，远低于 1 ms 的要求。

**B3 `on_tick(state, now) -> dict | None`**

```
if window_start is None: return None                       # 还没有请求
elapsed = now - window_start
if elapsed < min_period_frac * period_s: return None       # 默认 0.5；计数不清零，留到下次
stats = build_stats(counts, sum_n, last_prefix, elapsed, cfg)   # rate_window_periods > 1 时合并最近几个窗口
plan  = plan_period(stats, home, table or {}, cfg, decide_k)
for (b, w) in plan.added: 记 matched_est = state.matched(last_req[b], w)   # router 认为该 worker 已缓存的 token 数
采纳: table = plan.table; home 更新; period += 1; 清空 counts/sum_n/obs_wait_sum; window_start = now
if 本窗口总请求数 == 0 and 旧表为空: return None           # 负载结束后不再刷日志
return control 行 (任务 D)
```

- `on_tick` 内不能有 `await`，保证换表对 `pick` 是原子的。
- 用实际经过时间而不是名义 T 算 λ，是为了在定时器与第一个请求不对齐时不低估速率。
- `matched_est` 只进日志，用来区分"新副本是真冷还是在第 0 周期已被 power-of-two 暖过"（见 Q7）。注意 router 的
  命中表不模拟淘汰，这个值在容量压力下偏乐观。

**B4 P8**：`cacheroute_affinity` = 同一个类，`k_max = 1`，`decide_k` 与 P7 相同。不另写模块。

### 任务 C：`policies/ours_replicate.py`（P9，步骤 1.8）

P9 = 任务 A/B 的全部流程，只把 `decide_k` 换成下面的 `decide_k_ours`。放置函数、准入、周期内路由与 P7 逐字相同。

**C1 等待时间估计器 W**

对一份完整的计划 P（表 + 每个 key 的份数），定义每个 worker 的平均排队等待：

```
λ_{b,w} = λ_b / k_b            若 w ∈ T(b)，否则 0
s_b     = prefill_ms(N_b, n_b) / 1000                       [秒]，热命中服务时间
ρ_w     = Σ_b λ_{b,w} · s_b  +  (Λ_na / R) · s̄_na
A_w     = Σ_b λ_{b,w} · s_b² +  (Λ_na / R) · (s²)̄_na       [秒]
Wq_w    = 1000 · A_w / (2 · (1 − ρ_w))                                若 ρ_w < ρ_max        [ms]
        = 1000 · ( A_w / (2 · (1 − ρ_max)) + (ρ_w − ρ_max) · T / 2 )   否则
W_b(P)  = (1 / |T(b)|) · Σ_{w ∈ T(b)} Wq_w
```

Λ_na 是未准入 key 的速率之和，s̄_na、(s²)̄_na 是它们按速率加权的 s 与 s² 均值（未准入流量按 power-of-two 视为
均摊到 R 个 worker）。`ρ_max` 默认 0.95。

这是 Pollaczek–Khinchine 公式用在"多类到达、每类服务时间确定"的 M/G/1 上。它与"路由器 pending_ms 模型"的关系：
router 把每个 worker 当作一条串行队列，`pending_ms[w]` 就是队列里未完成的 prefill 工作量；Poisson 到达看到的平均
未完成工作量（PASTA）正是 M/G/1 的 Wq。所以 Wq_w 就是"在 router 自己的模型下，`pending_ms[w]` 的稳态期望"。

第二个分支处理 ρ_w ≥ ρ_max：稳态公式发散，改用流体近似（一个周期内积压线性增长，平均等待约为超出部分 × T / 2），
并在 ρ_max 处与第一支连续、对 ρ 单调增。

假设（都写进报告）：

1. 每个 key 的到达是 Poisson，下一周期的速率等于上一周期的估计值。
2. worker 串行处理 prefill。真实 vLLM 是 continuous batching，所以这个模型**高估**等待，也就高估复制的收益。
3. 服务时间取热命中值；冷启动只出现在不等式右边。
4. 一个 key 的流量在它的 k 份副本间均分。实际周期内路由是"选最空闲"，比均分好，所以模型**低估** k ≥ 2 时的收益。
   假设 2 与 4 的偏差方向相反，净偏差要靠 E4 和日志里的 `w_obs_ms` 判断。
5. 收益只算一个周期，而副本会 sticky 地保留很多周期，所以不等式对复制是偏保守的。
6. 左边只算 key b 自己的请求（原计划公式）。全系统版本 `lhs_system_ms` 同时算出并写日志，不参与决策。

孤立 key（它的副本所在 worker 上没有别的负载）时有闭式，记 x = λ_b · s_b（erlang）：

```
W_b^{k}                 = (s_b / 2) · x / (k − x)
LHS(k → k+1)            = λ_b · T · (W^{k} − W^{k+1}) = T · x² / (2 · (k − x) · (k + 1 − x))
```

LHS 只取决于 T 和 x。这个恒等式做成单元测试。

**C2 代价项 C**（`cost_term` 选择）

- `"cold"`（默认）：C = C_cold = prefill_ms(n_b, 0)（`cold_cost_mode = "prefix"`，约定原文）；
  `cold_cost_mode = "marginal"` 时为 prefill_ms(N_b, 0) − prefill_ms(N_b, n_b)。
- `"displacement"`（E2 走分支 B 时用）：C = C_disp，见下。
- `"cold+displacement"`：两者之和。

C_disp 是"多放这一份副本，使全集群一个周期内多出来的未命中重算时间"。对计划 P 的每个 worker 用 LRU 的 Che 近似：

```
K     = kv_capacity_tokens（E0 实测，经 POLICY_PARAMS 传入；cost_term 含 displacement 时必填）
Δ_b   = prefill_ms(N_b, 0) − prefill_ms(N_b, n_b)                       [ms]，一次未命中多花的时间
junk_w = Σ_{b: w ∈ T(b)} λ_{b,w} · (N_b − n_b) + (Λ_na / R) · N̄_na      [token/s]；junk = false 时取 0
f_w(τ) = Σ_{b: w ∈ T(b)} n_b · (1 − exp(−λ_{b,w} · τ)) + junk_w · τ
τ_w    = +inf                    若 junk_w == 0 且 Σ n_b ≤ K
       = f_w(τ) = K 的唯一根      否则（二分：上界从 1 s 起翻倍到 f ≥ K，再迭代 100 次）
miss_w = T · Σ_b λ_{b,w} · exp(−λ_{b,w} · τ_w) · Δ_b                    [ms / 周期]；τ_w = inf 时为 0
D(P)   = Σ_w miss_w
C_disp = max(0, D(加副本后的计划) − D(加副本前的计划))
```

τ_w 是该 worker 上 cache 的"特征时间"：一个前缀两次访问的间隔超过 τ_w 就会被淘汰。`junk` 项（默认开）表示每个请求
各不相同的 256-token 问题后缀：它们永远不会再被命中，但在被淘汰前同样占用 block。这一项不能省，量级很大：
K = 170 000、单卡 5 req/s 时，问题后缀每秒流入 1 280 token，约 133 秒就能把整个 cache 冲一遍。
这个模型假设 vLLM 的 prefix cache 是按 block 的 LRU（请求结束后 block 回到空闲队列尾，分配时从队列头取并使其失效）；
这是我们对 vLLM block pool 的理解，须在 E0 用 `cached_tokens` 实测确认（Q8）。

数值参考（K = 170 000，前缀 8192，问题 256，巨鲸 λ = 4.2，尾部 key 各 0.16 req/s；由草稿脚本数值求解，
实现后单元测试要复算到 1% 以内）：

| 三个 worker 上的尾部 key 数（巨鲸在 w0，副本加到 w1） | τ 加副本前 (s) | τ 加副本后 (s) | D 前 → D 后 (ms/周期) | C_disp |
|---|---|---|---|---|
| 5 / 12 / 12（低容量压力） | 94 / 146 / 146 | 163 / 62 / 146 | 0.0 → 1.9 | 1.9 |
| 17 / 21 / 21（工作集约为总容量的 0.96 倍） | 17.5 / 15.2 / 15.2 | 21.7 / 11.7 / 15.2 | 14 874 → 17 669 | 2 795 |

第二行里同一次复制的排队收益 LHS 只有约 383 ms（W 从 9.21 ms 降到 6.18 ms，λT = 126），远小于 2 795，
P9 会否决；第一行 C_disp 接近 0，P9 与 P7 相同。这正是分支 B 想刻画的区间。

**C3 决策过程** — `decide_k_ours(admitted, kt, weight, home, stats, cfg) -> (k, decisions)`

```
k = {b: min(kt[b], max(1, len(home.get(b, []) if sticky else [])))  for b in admitted}
        # 已经存在的副本是暖的，保留它们不需要判断；只有"新增"才判断
for b in admitted (准入顺序) with kt[b] > k[b]:
    while k[b] < kt[b]:
        plan0 = lpt_place(admitted, k,  weight, home, cfg)
        k1    = k 的拷贝，k1[b] += 1
        plan1 = lpt_place(admitted, k1, weight, home, cfg)
        W0 = W_b(plan0);  W1 = W_b(plan1)
        lhs  = λ_b · T · (W0 − W1)                       # T 取名义周期 period_s
        C    = 按 cost_term 计算（plan0、plan1 用于 C_disp）
        rhs  = theta · C
        accept = (rhs == 0) or (lhs > rhs)
        decisions.append({... 任务 D ...})
        if accept: k = k1
        else: break                                       # 第一份被否决后不再考虑更多份
return k, decisions
```

- 最终的表由 `plan_period` 用返回的 k 再调一次 `lpt_place` 得到，所以**放置永远是同一个函数**。
- 比较的是两份完整计划，所有 key 的负载都已计入，不依赖遍历顺序里"后面的 key 还没放"。
- **退化性质**：`theta = 0` 时 rhs 恒为 0，每个候选都接受，k = kt，表 = `lpt_place(admitted, kt, ...)` = P7 的表。
  对多周期用归纳法（两者的 `home` 逐周期相同）仍成立。约定里"冷启动代价设为 0"在本实现中就是 `theta = 0`。
- 为什么需要 `rhs == 0 or` 这一支：估计的 W0 − W1 可以 ≤ 0。例：b 在 w0 上 ρ = 0.5，候选 worker 上已有 ρ = 0.6 的
  其他负载，加副本后 b 的两个 worker 分别是 ρ = 0.25 和 0.85，W_b 从 21.6 ms 升到 64.8 ms。严格的 `lhs > 0` 会拒绝，
  而 P7 照加，退化性质就不成立了。`theta > 0` 时这类副本被否决，`reason` 记为 `nonpositive_benefit`，
  分析时与"因冷启动被否决"分开统计。
- `theta` 默认 1.0；原计划的"保守版本（阈值乘 0.5）"即 `theta = 0.5`（更容易复制）。
- 计算量：候选数 ≤ Σ(kt_b − 1)，每个候选两次 `lpt_place`（O(B log B + B·R)），可忽略。

**C4 数值例**（cost model 现有系数；实测对照：8K 冷约 680 ms、热约 43 ms）

常数：prefill_ms(8192, 0) = 674.66，prefill_ms(8448, 8192) = 43.2064，prefill_ms(512, 0) = 39.78，
prefill_ms(768, 512) = 29.3824（单位 ms）。

例 1，孤立巨鲸，q_cap = 4 req/s（假设），λ_b = 4.8（u = 1.2，P7 给 k = 2），T = 30 s，λ_b·T = 144：

| 前缀 | x = λ·s | W^1 (ms) | W^2 (ms) | LHS (ms) | RHS θ=1 | 结论 θ=1 | RHS θ=0.5 | 结论 θ=0.5 |
|---|---|---|---|---|---|---|---|---|
| 8192 | 0.2074 | 5.653 | 2.499 | 454.1 | 674.7 | 不复制（与 P7 不同） | 337.3 | 复制 |
| 512 | 0.1410 | 2.412 | 1.115 | 186.9 | 39.8 | 复制（与 P7 相同） | 19.9 | 复制 |

同样的速率、同样的份数规则，只因前缀长度不同而得到相反的决定，这就是 H2 想要的行为。

例 2，A7 的周期 1（有其他 key 共享 worker）。plan0 是 k 全为 1 的表（即 P8 的表），plan1 是 P7 的表。

| 前缀 | Wq(plan0) [w0,w1,w2] | Wq(plan1) | W_A^1 | W_A^2 | LHS (×126) | RHS | 结论 | lhs_system |
|---|---|---|---|---|---|---|---|---|
| 8192 | [4.789, 2.499, 2.499] | [3.217, 2.973, 3.466] | 4.789 | 3.095 | 213.5 | 674.7 | 否决，P9 的表 = P8 的表 | 91.3 |
| 512 | [2.068, 1.115, 1.115] | [1.420, 1.317, 1.525] | 2.068 | 1.369 | 88.2 | 39.8 | 接受，P9 的表 = P7 的表 | 36.3 |

（8192 时 θ = 0.5 的 RHS 为 337.3，仍否决。）

例 3，q_cap 接近串行饱和点时：q_cap = 20 req/s（假设，热命中串行饱和点为 1 / 0.0432 = 23.1 req/s），λ_b = 24。
k = 1 时 ρ = 1.037 ≥ ρ_max，W^1 = 1752 ms（流体分支）；k = 2 时 ρ = 0.518，W^2 = 23.3 ms；
LHS = 24 × 30 × 1729 ≈ 1.24 × 10^6 ms，比 674.7 大三个数量级。此时不等式必然成立，P9 ≡ P7。

**C5 P9 什么时候会、什么时候不会改变 P7 的决定**

用孤立 key 的闭式解出盈亏平衡点 x*（LHS = C_cold），以及对应的速率 λ* = x* / s_b：

| 前缀 | C_cold (ms) | s_b (ms) | T=30: x* | T=30: λ* (req/s) | θ=0.5: λ* | T=10: λ* | T=60: λ* |
|---|---|---|---|---|---|---|---|
| 512 | 39.8 | 29.38 | 0.069 | 2.35 | 1.69 | 3.92 | 1.69 |
| 2048 | 149.8 | 32.15 | 0.128 | 3.97 | 2.89 | 6.42 | 2.89 |
| 8192 | 674.7 | 43.21 | 0.244 | 5.65 | 4.23 | 8.60 | 4.23 |
| 16384 | 1585.9 | 57.95 | 0.340 | 5.87 | 4.50 | 8.50 | 4.50 |

P7 在 λ_b > q_cap 时加第 2 份；P9 在 λ_b > λ* 时才同意。所以（冷启动代价、孤立 key、1 → 2 份）：

- **P9 与 P7 不同，当且仅当 q_cap(n_b) < λ_b < λ*(n_b)。这个区间存在的条件是 q_cap(n_b) < λ*(n_b)**，
  即 8K 前缀下 E0 测出的 q_cap 要小于约 5.7 req/s（θ = 1，T = 30）。
- 热命中串行饱和点是 23 req/s。如果 E0 的 q_cap 是在"几乎全命中"的负载下测的（十几 req/s），那么 P7 触发复制时
  单副本已接近或超过饱和，LHS 是 C_cold 的上千倍，**P9 在任何前缀长度下都不会否决**，E3 必然落在分支 B
  （"P9 与 P7 相同"）。只有当 q_cap 是在带大量未命中的混合负载下测得（几 req/s）时，区间才存在。
  `04` 计划给 E0 定的 q_cap 测法是"单 worker 只承担自己那份 affinity 文档，热身后几乎全是命中"，属于前一种。
- 共享 worker 的其他负载会改变区间：候选 worker 较空时 ΔW 变大（更容易复制），候选 worker 较忙时 ΔW 变小甚至为负
  （否决，`reason = nonpositive_benefit`，这一类与冷启动无关）。
- T 越长摊薄越充分，区间越窄；T 是一个直接决定"P9 是否不同于 P7"的参数。
- 换成 `cost_term = "displacement"` 后，决定因素变成容量压力：低压力下 C_disp ≈ 0，P9 ≡ P7；工作集接近总容量时
  C_disp 可达数千 ms / 周期，P9 否决（C2 的表）。
- 单巨鲸负载下每次运行只有一个 key 的 k_target ≥ 2，P9 的整个行为就是"给巨鲸 2 份还是 1 份"，
  即 P9 在行为上要么等于 P7 要么等于 P8（见 Q3）。

`check_kb.py --compare-p9`（任务 F）把上述判断对每个配置离线算出来，在花 GPU 时间之前就能知道某个配置下
P9 与 P7 是否可能不同。

### 任务 D：`control` 日志行（每个采纳的计划一行）

`on_tick` 返回的 dict，router 原样写入 `ROUTER_LOG`。三个策略字段相同，P7/P8 的 `decisions` 为空列表。

```
{"type":"control","ts":<now>,"policy":str,
 "period":int,                    # 这张表生效的周期序号；第 0 周期（bootstrap）没有 control 行
 "period_s":float,"elapsed_s":float,"n_req":int,          # 名义 T、统计窗口实际长度、窗口内请求数
 "q_cap":float,"params":{...生效的全部参数...},
 "keys":[ {"key":str,"count":int,"lam":float,"n_prefix":int,"n_total":int,"u":float,
           "k_target":int,"k":int,"T":[int],"w_obs_ms":float|null} ... ],      # 只含准入 key，按准入顺序
 "not_admitted":{"n_keys":int,"lam_sum":float,"keys":[str 最多 20 个]},
 "added":[ {"key":str,"worker":int,"kind":"primary"|"replica","matched_est":int} ],
 "dropped":[ {"key":str,"worker":int,"reason":"shrink"|"deadmit"} ],
 "load":[float per worker],                                # LPT 计划负载
 "wq_ms":[float per worker],                               # 任务 C1 的 Wq_w，三个策略都算，便于横向比较
 "decisions":[ {"key":str,"k_from":int,"k_to":int,"T_before":[int],"T_after":[int],"new_workers":[int],
                "lam":float,"n_prefix":int,
                "W_before_ms":float,"W_after_ms":float,
                "lhs_ms":float,"lhs_system_ms":float,      # 不等式左边；全系统版本仅供分析
                "cold_ms":float,"disp_ms":float|null,      # 两种代价都记（没有 kv_capacity_tokens 时 disp 为 null）
                "cost_term":str,"cost_ms":float,"theta":float,"rhs_ms":float,   # 不等式右边 = theta × cost_ms
                "accept":bool,
                "reason":"benefit_gt_cost"|"zero_cost"|"cost_ge_benefit"|"nonpositive_benefit"} ]}
```

- "新增副本列表"就是 `added` 中 `kind = "replica"` 的项。
- `decisions` 中每一条都是"P7 会加、P9 被问到"的副本，所以 E3 分支 B 的"决策差异比例"=
  `accept = false` 的条数 ÷ 总条数，只用 P9 自己的日志即可算出（同一 seed 下各策略每周期的计数基本相同）。
- 同时记 `cold_ms` 和 `disp_ms`，分析时可以对同一次运行离线重放"换一种代价项 / 换一个 θ 会不会改变决定"。
- `w_obs_ms` 与 `wq_ms` 的对比用来检验 C1 的估计器（E4 的补充材料）。

### 任务 E：`POLICY_PARAMS` 参数表

全部可选，缺省即本文读法。`run_matrix` 只需为不同变体传不同的 JSON，不改代码。

| 参数 | 默认 | 适用 | 含义 |
|---|---|---|---|
| `seed` | 0 | P7–P9 | power-of-two 的随机种子 |
| `k_max` | null（= worker 数） | P7–P9 | 份数上限；`cacheroute_affinity` 固定为 1 |
| `q_cap_by_len` | null | P7–P9 | `{"512": x, "8192": y, ...}`，覆盖标量 `Q_CAP` |
| `admit_budget` | 1.0 | P7–P9 | 准入预算（每 worker 的 q_cap 倍数）；null = 不设预算 |
| `admit_min_count` | 1 | P7–P9 | 窗口内最少请求数 |
| `admit_max_keys` | null | P7–P9 | 表大小上限 |
| `rate_window_periods` | 1 | P7–P9 | λ 的估计窗口（周期数） |
| `min_period_frac` | 0.5 | P7–P9 | 统计窗口短于该比例 × T 时本次不规划 |
| `sticky` | true | P7–P9 | 是否保留已有放置 |
| `lpt_weight` | `"lambda_s"` | P7–P9 | `"lambda_s"` / `"lambda"` / `"u"` |
| `idle_metric` | `"in_flight"` | P7–P9 | `"in_flight"` / `"pending_ms"` / `"est"` |
| `bootstrap` | `"p2c"` | P7–P9 | 第 0 周期路由：`"p2c"` / `"hash"` |
| `theta` | 1.0 | P9 | 阈值乘数。0 = 退化为 P7；0.5 = 保守版本 |
| `cost_term` | `"cold"` | P9 | `"cold"` / `"displacement"` / `"cold+displacement"` |
| `cold_cost_mode` | `"prefix"` | P9 | `"prefix"` = prefill_ms(n_b, 0)；`"marginal"` |
| `kv_capacity_tokens` | null | P9 | 单卡 KV 容量；`cost_term` 含 displacement 时必填，否则启动报错 |
| `junk` | true | P9 | Che 模型里是否计入问题后缀的垃圾流量 |
| `rho_max` | 0.95 | P9 | W 估计器切换到流体近似的利用率 |

E3 各变体的取值：主表 `{}`；保守版本 `{"theta": 0.5}`；分支 B
`{"cost_term": "displacement", "kv_capacity_tokens": <E0>}`；退化检查 `{"theta": 0}`。

### 任务 F：`tools/check_kb.py`（步骤 2.5）

**命令行**

```
python tools/check_kb.py configs/E2.yaml
    [--config NAME]            只检查一个配置
    [--q-cap JSON|FLOAT]       覆盖 calibration.q_cap（E0 之前试算用）
    [--margin 0.15]            建议份额时留的余量：目标 u >= 1 + margin
    [--replay] [--seeds 0,1,2] 回放带种子的请求序列
    [--min-trigger-frac 0.8]   回放模式下，至少这么大比例的周期要有 k_b >= 2，否则警告
    [--min-periods 4]          运行时长至少覆盖的控制周期数，否则警告
    [--compare-p9]             额外离线跑 ours_replicate 的决策，报告与 P7 不同的决策数
    [--allow GLOB ...]         这些配置允许没有 k_b >= 2（例如 E3 的低 RATE 档）
    [--strict]                 把警告也当失败
    [--json OUT]               机器可读输出
```

退出码：0 = 全部通过；1 = 至少一个被检查的配置失败；2 = 用法或配置错误（例如需要 q_cap 但没有）。

**检查哪些配置**：YAML 的 `policies` 含 `cacheroute` 或 `ours_replicate` 时检查全部 `configs`（除去 `--allow` 匹配的）；
否则打印"该实验不含复制策略，跳过"并返回 0。

**解析模式（默认）**，对每个配置：

```
res   = load_gen.resolve(exp, name, q_cap=...)      # 不自己解析 YAML
p_b   = res.probs[b];   n_b = res.doc_len[b]        # 含 whale_share；混合长度时每个 key 的前缀长度
R     = res.n_workers;  T = exp.control_period_s
q(n)  = calibration.q_cap[n] 或 --q-cap
Λ     = res.rate_rps                                # rps: = rate；x_total_qcap: = rate × R × q_cap_eff
λ_b   = p_b × Λ;   u_b = λ_b / q(n_b);   k_b = min(R, max(1, ceil(u_b − 1e-9)))     # 调用 replication_core.k_target
```

- **相对模式**：`rate_unit = x_total_qcap` 且前缀等长时，u_b = p_b × rate × R，与 q_cap 的数值无关。
  所以 E2 的配置在 E0 之前就能检查。实现方式：`calibration.q_cap` 未回填且没有 `--q-cap` 时，用
  `resolve(..., q_cap=1.0)` 取 `probs`（`resolve` 在 q_cap 缺失时会报错退出），只输出 u_b、k_b，
  不输出依赖绝对速率的量。混合长度或 `rps` 需要真实 q_cap，缺失时退出码 2 并说明。
- `q_cap_eff`（`04` 计划 T1 的流量加权调和平均）使 Σ_b u_b = rate × R，即"总负载是总 q_cap 的 rate 倍"。
  `check_kb` 用 `res.rate_rps`，不自己再算一遍。
- 有绝对 q_cap 时再给出：每周期期望计数 μ_b = λ_b × T；一个周期内 P7 判 k_b ≥ 2 的概率
  P(Poisson(μ_b) > q(n_b) × T)（用 `scipy.stats.poisson.sf`）；运行覆盖的周期数 num_req / (Λ × T)。
- 输出：每个配置一张表，列出份额最高的 5 个 key 的 n_b、份额、λ_b、u_b、期望 k_b、触发概率，以及周期数。

**判定**

- 失败（退出码 1）：没有任何 key 的期望 k_b ≥ 2。信息必须包含当前最热 key 的 u、以及建议的巨鲸份额：
  `w_min = (1 + margin) × q(n_whale) / Λ`（等长 + `x_total_qcap` 时化简为 `(1 + margin) / (rate × R)`），
  同时给出刚好触发的下限（margin = 0）。若 w_min ≥ 1，改为提示"该负载档位下任何份额都无法触发复制，
  需要 rate × n_workers > 1 + margin"。示例：

  ```
  [FAIL] E2/len8k_s1.2_r0.75: 没有 key 达到 k_b >= 2（最热 key 份额 0.339，u = 0.762，k = 1）。
         请把 whale_share 提高到 >= 0.511（u >= 1.15；刚好触发的下限是 0.444）。
  ```
- 警告：最热 key 的 u ∈ (1, 1 + margin)，或触发概率 < 0.95（k_b 会在 1 和 2 之间抖动）；周期数 < `--min-periods`；
  warm-up（前 10% 请求）短于一个控制周期（此时 bootstrap 周期的请求会进入指标）。

**回放模式（`--replay`）**：对每个 seed 调 `load_gen.build_workload(res, seed, materialize=False)`，按计划发送时刻
`t` 以 T 为宽度分箱（从第一个请求的时刻起算），逐周期调用 `replication_core.plan_period`（与 router 同一份代码，带 sticky 的 `home`），
输出每周期的 λ_b、k_b 和表。判定：没有任何周期出现 k_b ≥ 2 → 失败；出现比例低于 `--min-trigger-frac` → 警告。
`--compare-p9` 时再用 `decide_k_ours` 跑一遍，打印每条决策的 lhs / rhs / accept，并汇总"P9 与 P7 不同的决策数"；
为 0 时打印提示"该配置下 P9 与 P7 的表完全相同"。

**必须复现的检查（团队自己的粗算）**：Zipf s = 1.2、24 篇文档、`whale_share = 0`、`rate = 0.75`、
`rate_unit = x_total_qcap`、3 个 worker、等长前缀。H = Σ_{i=1..24} i^{-1.2} = 2.9545，最热 key 份额 = 0.3385
（约 34%），u = 0.3385 × 0.75 × 3 = 0.7616，k = 1 → 失败，退出码 1。

同一设置下的参考值（做成参数化测试）：

| whale_share | 最热 key 的 u | k | 结果 |
|---|---|---|---|
| 0 | 0.762 | 1 | 失败 |
| 0.40 | 0.900 | 1 | 失败 |
| 0.45 | 1.0125 | 2 | 通过但警告（余量不足） |
| 0.50 | 1.125 | 2 | 通过但警告（u < 1.15） |
| 0.60 | 1.350 | 2 | 通过 |

注意原计划写的"单篇文档占 40–60% 流量"里，40% 在 0.75 × 3 档是**不够**的（下限 44.4%）；只有 2 张卡时下限是 66.7%。

### 任务 G：可选 P10 `kvrouting`（步骤 1.9）

只在 P7–P9、`check_kb` 和它们的测试全部通过之后、且还有空余时间时才做，任何其他步骤都不得等它。需要的工作：
读 KVRouting 仓库，确认它的打分规则用到哪些量；把这些量映射到 `State` 已有的 `matched` / `in_flight` / `pending_ms`
（缺的量如果要改 router 的状态维护，就放弃移植）；写成 `policies/kvrouting.py` 的一个 `pick`，没有 `on_tick`；
加一个典型场景的单元测试；slides 里标明 reimplementation。它不进默认实验矩阵，只在 E1 的中等负载档补跑一次。
预估超过半天就不做，并在 `docs/PROGRESS.md` 里记一句原因。

### 任务 H：单元测试（合成速率，无 GPU）

`State` 用一个测试替身（带 `in_flight`、`pending_ms` 列表和返回固定值的 `matched` / `est`），不起 HTTP。
`prefill_ms` 直接用现有公式。

`tests/test_replication_core.py`

| 测试 | 输入 | 期望 |
|---|---|---|
| `test_k_target` | u = 0.2, 1.0, 1.0000000001, 1.05, 2.0, 2.3, 7；R = 3 | k = 1, 1, 1, 2, 2, 3, 3；`k_max = 1` 时全为 1；R = 2 时封顶 2 |
| `test_admit_all` | A7 周期 1 | 6 个 key 全准入，顺序 A–F |
| `test_admit_budget` | A7 周期 1，`admit_budget = 0.6` | 预算 1.8：A, B 准入（累计 1.55），C 放不下，C–F 未准入 |
| `test_admit_first_always` | 单个 key u = 5，`admit_budget = 1` | 准入，k = 3 |
| `test_p7_table_period1` | A7 周期 1 | 表与负载等于 A7 手算结果（`lpt_weight = "lambda"` 时负载精确为 [3.0, 2.8, 3.2]；`"lambda_s"` 时表相同） |
| `test_p8_table_period1` | 同上，`k_max = 1` | A:[0] B:[1] C:[2] D:[2] E:[1] F:[2] |
| `test_sticky_period2` | A7 周期 2，`home` = 周期 1 的表 | 表、`added`、`dropped` 等于 A7；`home["E"]` 保留 |
| `test_nonsticky_period2` | 同上，`sticky = false` | B:[1,2] A:[0] C:[1] D:[2] G:[2] F:[0] |
| `test_replica_distinct_workers` | 随机速率 200 组 | 每个 T(b) 无重复 worker，长度 = k_b ≤ R |
| `test_deterministic` | 同一输入调两次、key 的字典顺序打乱 | 输出完全相同 |
| `test_q_cap_by_len` | 混合长度 + `q_cap_by_len` | u_b 用对应长度的 q_cap；未列出的长度取对数最近 |

`tests/test_cacheroute_policy.py`

| 测试 | 期望 |
|---|---|
| `test_bootstrap_is_p2c` | 第一次 tick 之前所有请求走 p2c；同一 `seed` 两次运行序列相同；R = 2 时等于 least-load |
| `test_routes_within_T` | 换表后，准入 key 的选择 ∈ T(b)，且是 `in_flight` 最小者 |
| `test_rr_tiebreak` | `in_flight` 全 0、T(b) = [0, 1] 时连续请求交替 0, 1, 0, 1 |
| `test_non_admitted_p2c` | 表里没有的 key 走 p2c |
| `test_tick_before_first_request` | 返回 None，`period` 不变 |
| `test_tick_short_window` | elapsed < 0.5 T 返回 None，计数保留到下一次 |
| `test_rate_uses_elapsed` | 窗口实际 20 s、60 个请求 → λ = 3.0 而不是 2.0 |
| `test_control_line_schema` | 任务 D 的字段齐全、可 `json.dumps`；P7 的 `decisions == []` |
| `test_p8_is_p7_with_kmax1` | `cacheroute_affinity` 与 `cacheroute` + `{"k_max": 1}` 多周期逐表相同，且所有 `len(T(b)) == 1` |

`tests/test_ours_replicate.py`

| 测试 | 期望 |
|---|---|
| `test_wq_values` | A7 的 plan0 / plan1（8192）：Wq = [4.789, 2.499, 2.499] 与 [3.217, 2.973, 3.466]，容差 1e-3 |
| `test_isolated_closed_form` | 孤立 key 时数值 LHS 等于 T·x² / (2(k − x)(k + 1 − x))，k = 1, 2，x 取若干值，相对误差 < 1e-9 |
| `test_wq_overload_branch` | ρ 从 0.90 扫到 1.20：Wq 单调增，在 ρ_max 处连续；C4 例 3 的 W^1 = 1752.3 ± 0.5 |
| `test_example_isolated` | C4 例 1：8192 → LHS 454.1、RHS 674.7、拒绝；θ = 0.5 → RHS 337.3、接受；512 → LHS 186.9、RHS 39.8、接受 |
| `test_example_shared` | C4 例 2：8192 → LHS 213.5、拒绝、最终表 = P8 的表；512 → LHS 88.2、接受、最终表 = P7 的表 |
| `test_degenerate_equals_p7` | **约定要求**。`theta = 0`：对 R ∈ {2, 3}、50 组带种子的随机速率序列 × 6 个周期（含等长与混合长度、含 k_target = 3 的 key），P9 每周期的表、k、`added`、`dropped` 与 P7 完全相同 |
| `test_nonpositive_benefit` | C3 的反例（候选 worker 更忙）：θ = 1 拒绝且 `reason = "nonpositive_benefit"`；θ = 0 接受 |
| `test_existing_replica_not_retested` | `home[b]` 已有 2 份、k_target = 2：不产生 decision，k = 2 |
| `test_stop_after_first_reject` | k_target = 3、第 2 份被拒：只有 1 条 decision，k = 1 |
| `test_cold_cost_modes` | 8192：`prefix` = 674.66，`marginal` = 656.27 |
| `test_che_closed_form` | 单 worker、4 个 key（n = 1000，λ = 1）、K = 2000、`junk = false`：τ = ln 2，每 key 未命中概率 0.5 |
| `test_che_fits` | `junk = false` 且 Σ n_b ≤ K：τ = inf，D = 0，C_disp = 0 |
| `test_displacement_reference` | C2 表的两行，容差 1% |
| `test_cost_term_switch` | 同一输入只改 `POLICY_PARAMS.cost_term`，`decisions[*].cost_term` 与 `cost_ms` 随之改变；缺 `kv_capacity_tokens` 时构造报错 |
| `test_decision_log_both_sides` | 每条 decision 都有 `lhs_ms`、`rhs_ms`、`W_before_ms`、`W_after_ms`、`accept`，且 `rhs_ms == theta × cost_ms` |

`tests/test_check_kb.py`（`load_gen` 的生成函数用测试内的桩，或步骤 2.1 完成后用真的）

| 测试 | 期望 |
|---|---|
| `test_team_back_of_envelope` | Zipf 1.2 × 24 篇、无巨鲸、0.75 × 3：份额 0.3385 ± 0.001，u = 0.7616 ± 0.001，k = 1，退出码 1，stderr 含 `whale_share` 和建议值 0.511 |
| `test_whale_table` | 任务 F 参考表的 5 行（u、k、通过 / 警告 / 失败） |
| `test_two_workers` | R = 2、rate 0.75：下限 0.667 |
| `test_impossible_tier` | rate = 0.25、R = 3：提示任何份额都无法触发 |
| `test_relative_mode_no_qcap` | 等长 + `x_total_qcap`、`q_cap` 为 null：正常给出 u_b |
| `test_needs_qcap` | 混合长度且 `q_cap` 为 null：退出码 2 |
| `test_skip_without_replication_policies` | `policies` 不含 P7 / P9：退出码 0 |
| `test_replay_matches_core` | 回放模式每周期的表与直接调 `plan_period` 的结果相同 |
| `test_allow_and_strict` | `--allow` 豁免失败配置；`--strict` 把警告变成退出码 1 |

---

## 4. 验收

**本地即可验（不需要 GPU，不需要 fake_worker）**

| 任务 | 命令 | 通过标准 |
|---|---|---|
| A | `pytest tests/test_replication_core.py -q` | 全部通过；其中 `test_p7_table_period1`、`test_p8_table_period1`、`test_sticky_period2` 对应原计划 1.7 的验收"给定已知速率时，生成的路由表与手算结果一致" |
| B | `pytest tests/test_cacheroute_policy.py -q` | 全部通过 |
| C | `pytest tests/test_ours_replicate.py -q` | 全部通过；`test_degenerate_equals_p7` 对应原计划 1.8 的验收"冷启动代价设为 0 时，P9 退化为 P7" |
| F | `pytest tests/test_check_kb.py -q` | 全部通过 |
| F | `python tools/check_kb.py configs/E2.yaml; echo $?` | 对最终的 E2、E3 配置返回 0（原计划 2.5：每个配置至少一个 key 的 k_b ≥ 2）；把某个配置的 `whale_share` 临时改成 0 后返回 1 并给出建议值 |
| F | `python tools/check_kb.py configs/E3.yaml --replay --compare-p9` | 打印每个配置下 P9 与 P7 不同的决策数。**这个数字要记进 `docs/PROGRESS.md`**，全为 0 时在跑 E3 之前上报团队（Q1） |
| 决策耗时 | 在 `test_cacheroute_policy.py` 里对 `pick` 计时 1 万次（100 个 key、R = 3） | 平均 < 50 µs；`on_tick`（100 个 key）< 20 ms |

**本地用 fake_worker 可验（依赖步骤 1.1–1.5 完成）**

- 起 3 个 `fake_worker` + router，`POLICY=cacheroute CONTROL_PERIOD_S=2 Q_CAP=2`，用 load_gen 发一个带巨鲸的小负载
  （约 20 s）。通过标准：JSONL 里 `control` 行数 = 经过的完整周期数（± 1）；第一条 `control` 之前的 `decision` 行
  的 worker 分布覆盖所有 worker；之后每条准入 key 的 `decision.worker` ∈ 当时生效的 T(b)；至少一条 `control` 行里
  有 k = 2 的 key。
- 同样跑 `POLICY=ours_replicate`，`POLICY_PARAMS='{"theta":0}'`：`control` 行里的表与 `cacheroute` 那次逐周期相同
  （请求序列相同；周期边界上个别请求的归属可能差 1 个计数，所以这里只作为冒烟检查，严格相等由单元测试保证）。
- `POLICY=cacheroute_affinity`：所有 `control` 行里 `k` 全为 1。

**必须上 CARC 真机验**

- 用 E2 的一个 8K 巨鲸配置各跑一次 P7、P8、P9（单 seed）：三次都产出合法 CSV / JSONL；P7 的 `control` 行里巨鲸 k = 2
  的周期比例与 `check_kb --replay` 的预测相差不超过 1 个周期。
- P7 运行里，`added` 中 `kind = "replica"` 的每一项，在 CSV 中能找到对应 worker 上该 key 的第一个请求；统计其中
  `cached_tokens = 0` 的比例。如果大部分不为 0，说明副本在 bootstrap 周期已被暖过（Q7），要先解决再跑 E2 全矩阵。
- `w_obs_ms` 与 `wq_ms` 的量级对比（同一 worker、同一周期）：记录比值，供团队判断 C1 的估计器偏差（不设通过线）。

---

## 5. 风险与未决问题

按"对实验结论的影响"排序。Q1–Q4 建议在跑 E2 之前由团队拍板。

**Q1（最重要）P9 可能在结构上永远等于 P7。** 见 C5：P7 触发复制的条件是 λ_b > q_cap；如果 q_cap 接近单卡饱和点，
那时单副本的估计等待已经是秒级，不等式左边比 8K 冷启动代价大三个数量级，P9 不可能否决。只有 E0 测出的
8K q_cap 低于约 5.7 req/s（串行热饱和点是 23 req/s）时，才存在 P9 与 P7 不同的速率区间。所以 **E0 里 q_cap 的
定义直接决定 E3 的走向**；而 `04` 计划目前的 E0 测法（几乎全命中）会给出偏高的 q_cap，按本文的估计器 P9 将恒等于 P7。
建议：E0 出数后立刻跑 `check_kb --compare-p9`；若差异为 0，直接按原计划的 E3 分支 B 处理
（报告"代价项在什么参数下才改变决策"，C5 的表就是这个边界），或者改用 `cost_term = "displacement"`。
另一种读法是 W 不用模型而用上周期实测 `pending_ms` 均值；它同样会在 λ_b > q_cap 时给出很大的等待，结论不变。

**Q2 退化性质靠判定式里的 `rhs == 0 or` 保证。** 严格按"LHS > C"写，C = 0 时估计收益 ≤ 0 的副本仍会被拒，
P9 ≠ P7，约定的单元测试过不了。本文选择保证约定成立，并用 `reason` 字段把"因冷启动被否决"和"因估计收益非正被否决"
分开。需要团队确认：报告里 P9 相对 P7 的改进是否把后一类也算作"cost-aware"的功劳。

**Q3 P9 只能否决、不能多加；单巨鲸负载下它只有一个二元决定。** 为了满足退化要求，P9 的份数上限取 P7 的 k_target
（I11）。原计划另一处的说法是"复制份数由不等式决定"，那种读法下代价为 0 时 P9 会把所有 key 复制到每张卡，
与退化要求矛盾。后果：单巨鲸配置下每次运行只有巨鲸的 k_target ≥ 2，P9 的行为要么等于 P7 要么等于 P8，
E3 的 P9 对 P7 就等价于 E2 的 P8 对 P7（按巨鲸的前缀长度）。要让 E3 的混合长度真正起作用，需要至少两个
k_target ≥ 2 且长度不同的 key（例如一短一长两个巨鲸，各 35–40%，负载取 1.0 × 3 档）。这需要 YAML 支持多个巨鲸
（见下面的约定修改建议）。`04` 计划的 E3 混合配置里巨鲸是文档 0，长度 16384，只有这一个 key 会触发复制。

**Q4 sticky 与否会改变冷启动次数。** 本文默认 sticky（I5）。若每周期从空表重排，速率的小波动会让大量 key 搬家
（A7 的对照：6 个 key 搬了 4 个），长前缀下 P7 会因为"重排"而不是"复制"变差，H1 的检验被污染。但 sticky 是否是
论文 Algorithm 1 的行为我们无从核对。建议主实验用 sticky，slides 里写明这是我们的实现选择。

**Q5 混合长度下的 q_cap。** 约定里 `Q_CAP` 是一个标量，而 YAML 的 `calibration.q_cap` 按前缀长度分。本文用
`POLICY_PARAMS.q_cap_by_len` 解决（不改约定），需要 `run_matrix` 在混合长度配置下把标定值填进去；如果只传
`Q_CAP = q_cap_eff` 这一个标量，16K 巨鲸的 k_b 会按混合后的 q_cap 算，偏小。
LPT 权重（I3）在混合长度下也有三种读法，默认 λ_b × s_b。

**Q6 准入预算与尾部 key 的抖动。** 默认预算是总 q_cap 的 1.0 倍。在 1.0 × 3 的负载档，Poisson 波动会让约一半的
周期超预算，速率最低的几个 key 被挤出准入、走 power-of-two、落到没有缓存的 worker 上（8K 一次未命中约 680 ms）。
另外，窗口只有一个周期时，每周期只来 1–2 个请求的尾部 key（Zipf 1.2 × 24 篇的末位 key 份额 0.75%）会有相当比例的
周期计数为 0，下一周期变成未准入。两者对 P7 / P8 / P9 的影响相同，但会抬高三者的 P99、压缩它们之间的差别。
可选的缓解：`admit_budget = null`、`rate_window_periods = 2`。是否启用请团队决定（会偏离"上一周期计数"的字面描述）。

**Q7 bootstrap 周期会提前把副本暖好。** 第 0 周期全部走 power-of-two，巨鲸占 40–60% 流量，几秒内就会落到所有
worker 上。于是 P7 在第 1 周期"新增"的副本很可能已经是热的，冷启动代价发生在被剔除的 warm-up 段里，
E2 测到的 Δ 天然偏向"复制有益"（分支 B）。`added[*].matched_est` 和真机验收里的 `cached_tokens` 检查用来确认这一点。
若确认，可选方案：`bootstrap = "hash"`（第 0 周期每个 key 固定一个 worker，偏离约定原文）；或保持 p2c 但在报告里
明确 H1 检验的是"周期中途新增副本"的情形（只在巨鲸份额随时间变化的负载下才出现）。需要团队拍板。

**Q8 容量挤占模型依赖两个未验证的假设。** (1) vLLM 的 prefix cache 按 block LRU 淘汰；(2) 每个请求的 256-token
问题后缀会占用并冲刷 cache。若 (2) 成立，它对其他步骤也有影响：按"工作集 = 单卡容量的 1.5 倍"反推文档数时没有计入
这部分，实际可缓存的文档数会更少。建议 E0 加一个小测量：单 worker、固定文档数、不同到达率下的 `cached_tokens`
命中率，与 Che 模型的预测对比。

**Q9 "最空闲"的定义。** 默认 `in_flight` + 轮转并列。若用 `est`，冷副本会被自然回避（它的 prefill 估计高），
P7 的冷启动会被推迟到主副本排队时才发生，可能缩小 P7 与 P8 的差别。三个策略必须用同一个定义。

**Q10 运行时长相对控制周期太短。** 约定示例里 `num_req = 1200`。若 q_cap = 4 req/s，0.75 × 3 档是 9 req/s，
一次运行 133 s，只有 4.4 个周期，其中第 0 个是 bootstrap；10% 的 warm-up 只有 13 s，bootstrap 周期剩下的 17 s
会进入指标（三种策略在这段完全相同，稀释差别）。若 q_cap 更高，1200 个请求甚至跑不满一个周期，P7 / P8 / P9
全程都是 power-of-two。建议 E2 / E3 的 `num_req` 按时长定：至少 10 个周期（300 s），使 10% warm-up 恰好覆盖
bootstrap 周期。`04` 计划 T11 独立得出了同样的结论（E2 / E3 取 330 s），两份计划一致；代价是单次运行从约 4 分钟
增加到约 7–8 分钟，超出 11–12 节点小时的预算，需要团队确认。缩短 T 不是等价的替代：
不等式左边正比于 T（C5 表里 T = 10 时 8K 的 λ* 从 5.65 升到 8.60），T 本身就是实验变量。`check_kb` 会对周期数
和 warm-up 覆盖给出警告。

**Q11 巨鲸份额的下限比原计划写的高。** 0.75 × 3 档需要 > 44.4%（留余量建议 ≥ 51%），不是"40–60%"；0.5 × 3 档
需要 > 66.7%；0.25 × 3 档任何份额都不行；只有 2 张卡时 0.75 档需要 > 66.7%。E3 的 4 档 RATE 扫描里低两档
注定不触发复制，按原计划 2.5 的字面要求（"每个配置至少一个 key 的 k_b ≥ 2"）会失败。`04` 计划已把巨鲸份额定为
0.6（u = 1.35），但它的 E3 四档里 `r0.25`（u = 0.45）和 `r0.5`（u = 0.90）仍然不触发。本文提供 `--allow` 豁免，
建议团队明确哪些档位预期不触发（这两档里 P7 = P8 = P9，跑不跑都可以）。另外 u 略大于 1 时 k_b 会抖动（q_cap = 4 时 u = 1.125 的触发概率约 0.90），
每次抖动都是一次缩容再扩容。

**其他风险（不需要拍板）**

- 冷副本上的并发冷启动：副本第一次 prefill 期间（8K 约 0.68 s）到达的同 key 请求也可能各自冷算一遍，真实冷启动
  代价高于 prefill_ms(n_b, 0)。周期内路由按 `in_flight` 选会自然避开正在冷算的副本，但不保证。分析时以
  `cached_tokens = 0` 的请求数为准。
- router 的命中表不模拟淘汰，`matched_est` 在容量压力下偏乐观。
- 没有主动再平衡：trace 回放下速率漂移可能累积失衡。
- 只拿到 2 张卡时 k ≤ 2，LPT 几乎没有选择空间，P7 的表基本由"巨鲸占两张卡"决定。

**对 `00_contracts.md` 的修改建议**

1. §4 环境变量：注明混合长度时 P7–P9 的 q_cap 通过 `POLICY_PARAMS.q_cap_by_len` 传入，`kv_capacity_tokens` 同理；
   由 `run_matrix` 从 `calibration` 填写。
2. §4 YAML：支持多个巨鲸并能指定其前缀长度，例如 `whales: [{share: 0.4, prefix_len: 512}, {share: 0.4, prefix_len: 16384}]`
   （保留 `whale_share` 作为单巨鲸简写）；E2 / E3 的 `num_req` 改为可按时长或周期数指定；增加每配置的
   `expect_replication: false` 以取代 `check_kb --allow`。
3. §4 `x_total_qcap`：写明混合长度下"总 q_cap"的定义（`04` 计划的 `q_cap_eff`，本文沿用）。
4. §4 `control` 行：采用任务 D 的字段表。
5. §5 策略接口：补充策略的构造方式（怎样拿到 `n_workers`、`Q_CAP`、`CONTROL_PERIOD_S`、`POLICY_PARAMS`、
   `prefill_ms`），以及 `on_tick` 的调用时机（建议定时器从第一个请求起算，每 `CONTROL_PERIOD_S` 秒一次）。
6. §6 规则 4：对 P7–P9，warm-up 取"前 10% 请求"与"第一个控制周期"中较长者，保证 bootstrap 周期不进指标。

---

## 6. 预计工作量与可并行性

| 任务 | 工作量 | 前置 | 可并行 |
|---|---|---|---|
| A `replication_core.py` + `test_replication_core.py` | 0.5 天 | 无（纯函数，现在就能开始） | 与阶段 1 其他步骤、阶段 2 完全并行 |
| C 的纯函数部分（W、Che、`decide_k_ours`）+ `test_ours_replicate.py` | 0.5–1 天 | A | 与 B、F 并行 |
| B `cacheroute.py` 策略类 + `test_cacheroute_policy.py` | 0.5 天 | A；注册和 `State` 依赖步骤 1.5（可先用测试替身开发） | 与 C、F 并行 |
| C 的注册 `ours_replicate.py` | 0.1 天 | B、C | — |
| F `check_kb.py` 解析模式 + 测试 | 0.5 天 | A | 与 B、C 并行；E0 之前就能对 E2 配置使用 |
| F 回放模式与 `--compare-p9` | 0.25 天 | A、C、步骤 2.1 的生成函数 | — |
| fake_worker 集成冒烟 | 0.25 天 | 步骤 1.1–1.5、2.1–2.4 | — |
| 真机验收（3 次单 seed 运行） | 约 30 分钟 GPU | E0、步骤 3.1 | 可并入 E2 的第一批运行 |
| G 可选 P10 | ≤ 0.5 天，否则放弃 | 以上全部 | 不阻塞任何步骤 |

合计约 2.5–3 人天（不含 P10）。关键路径是 A → C → `check_kb --compare-p9`：这条线不依赖 router 重构和 GPU，
应最先完成，因为它的输出（Q1）可能改变 E3 的设计。
