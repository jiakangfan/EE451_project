# 00 共享约定（所有分步计划必须遵守）

本文件是各分步计划之间的接口约定。分步计划之间不能互相矛盾；如果某一步认为这里的约定需要改，
不要自行改动，在自己计划末尾的"未决问题"里写明理由。

原始计划全文（PDF 提取的文字，表格列顺序被打乱，需要对照上下文阅读）：

- `docs/source/experiment_plan.txt`：理论/实验计划（假设 H1/H2、指标、策略 P1–P9、E0–E4、分支预案）
- `docs/source/implementation_plan.txt`：实现计划（阶段 0–4、目标代码结构、执行顺序与验收）

## 1. 现状（repo 根目录即本目录）

| 文件 | 现状 |
|---|---|
| `router.py` | FastAPI，108 行。`N_WORKERS` 环境变量决定 worker 数，端口固定 8001+i。策略 `rr / ll / lt / p2c / hash / cache / ours` 是模块级函数，状态是模块级 list（`in_flight`、`pending_tok`、`pending_ms`、`seen`）。cache 命中用"已见 prompt 的最长公共前缀字符数"估计（数字串下 1 字符 = 1 token）。 |
| `load_gen.py` | 56 行。均匀随机选文档，Poisson 到达，`DOC_LEN=8192`、`Q_LEN=256`、`NUM_REQ=200`，输出 `t,doc,ttft_ms`。不带 header，不记 usage。 |
| `real_ttft.py` | 单 worker 串行冷/热 TTFT profile，已记录 `prompt_tokens` 和 `cached_tokens`。 |
| `fake_worker.py` | 用 `prefill_ms` sleep 的假 worker，一把全局锁串行 prefill。只能用于单元测试。 |
| `run_router.sl` | 2× L40S 的 Slurm 脚本：`--partition=gpu --gres=gpu:l40s:2`，`source ~/ee451/venv/bin/activate`，`CUDA_HOME=/apps/spack/2607/pkgs/linux-x86_64_v3/cuda-13.0.3-dafo5ba`，`vllm serve Qwen/Qwen3-8B --gpu-memory-utilization 0.90 --enable-prefix-caching`。 |
| `ttft_8b_13955170.txt` | 已有 profile：8K 冷约 678 ms / 热约 43 ms；16K 冷约 1597 ms / 热约 57 ms。 |

已固定的事实：vLLM 0.31.0（`--disable-log-requests` 已移除）、CUDA 13.0、模型 `Qwen/Qwen3-8B`、GPU L40S 48 GB、集群 USC CARC。

**已有 profile 的运行条件**（来自 CARC 作业日志，原文存于 `docs/source/carc_job13955170.log`）：

| 项目 | 值 | 对后续的影响 |
|---|---|---|
| GPU | 1× L40S，46068 MiB，功耗上限 350 W，驱动 580.159.04，CUDA 13.0 | indus 是 RTX 6000 Ada（49140 MiB），复核见步骤 0.4 |
| `gpu_memory_utilization` | **0.92**（注意：`run_router.sl` 写的是 0.90，两者不一致） | 实验统一用 0.92，与 profile 一致 |
| KV cache 容量 | `kv_cache_size_tokens = 179648`（`num_gpu_blocks = 11228` × `block_size = 16`） | 每卡约 21 篇 8K 文档（179648 / 8448）；indus 显存更大，同样 0.92 下容量会多约 10%，以 E0 实测为准 |
| `kv_cache_max_concurrency` | 4.3859，对应 `max_model_len` = 40960（Qwen3-8B 默认） | |
| 模型版本 | `Qwen/Qwen3-8B`，snapshot `b968826d9c46dd6066d109eabc6255188de91218` | indus 下载时固定到同一 revision |
| prefix caching | 开启，`prefix_caching_hash_algo = sha256` | |
| `cached_tokens` | profile 输出里 hot 请求的 `cached_tokens` 非 0（= n − 16） | 说明流式 usage 能报告命中数；当时是否加了 `--enable-prompt-tokens-details` 日志里看不出，indus 上仍需验证 |
| `max_num_batched_tokens` | **日志里没有** | 仍未知；indus 上用 vLLM 默认值并记录启动日志里的实际值 |

可选做法（未决）：在 indus 上用 `--num-gpu-blocks-override 11228` 把 KV 容量压到与 L40S 相同，使文档数和 profile 条件完全可比。

现有 cost model（**系数不许改**，除非 E0 证明需要重新拟合，且新旧两套并存）：

```
prefill_ms(n, c):  m = n - c
    floor   = 28 + 0.0018 * n
    compute = 5 + 0.067 * m + 0.0000036 * (m * c + m*m / 2)
    return max(floor, compute)
```

## 2. 目标目录结构

```
router.py                  入口不变（uvicorn router:app），只做 HTTP 转发、状态维护、日志
policies/                  每个策略一个模块
cost_model.py              prefill_ms，系数从文件读
load_gen.py                合成负载 + trace 回放
real_ttft.py               扩展出并发度参数（E0 用）
tools/check_kb.py          离线算每周期 k_b（E2/E3 前置检查）
tools/fit_cost_model.py    用 E0 并发数据重新拟合
configs/                   每个实验一个 YAML；configs/cost_model_v0.yaml 存现有系数
scripts/run_one.sh         单次运行（原计划的 slurm/run_one.sl；indus 没有 Slurm，见 6a）
scripts/run_matrix.sh      遍历矩阵，可断点续跑（原计划的 slurm/run_matrix.sl）
analysis/analyze.py        对齐、指标、表、图
tests/                     pytest，用 fake_worker
results/<实验>/<配置>/<策略>_seed<k>.{csv,jsonl,meta.json}
results/figures/           PNG
env/versions.txt  env/topology.txt
docs/RUNBOOK.md  docs/PROGRESS.md
```

## 3. 策略编号与 `POLICY` 取值

| ID | `POLICY` | 说明 |
|---|---|---|
| P1 | `rr` | 轮流 |
| P2 | `ll` | in_flight 最少 |
| P3 | `cache` | 前缀匹配最长，平局选 in_flight 少的 |
| P4 | `sglang` / `sglang_tuned` | SGLang-style：负载均衡时 cache-aware（命中率 > 0.5 选匹配最长的），负载不均（差值 > abs 阈值 **且** 比值 > rel 阈值）时走 shortest queue。`sglang` 用默认 abs = 32，`sglang_tuned` 用调小的阈值（例如 abs = 2） |
| P5 | `dynamo` | Dynamo-style：cost = w × 需 prefill 的 block 数 + active block 数，block = 16 token，w = 1.0，选 cost 最小 |
| P6 | `ours` | Ours-v0：est = pending_ms + prefill_ms(n, c)，选最小 |
| P7 | `cacheroute` | 每周期（T = 30 s）按 λ_b 排序准入，k_b = max(1, ⌈λ_b / q_cap⌉)，LPT 放置；周期内在分配集合 T(b) 中选最空闲的；未准入流量用 power-of-two。λ_b 用上一周期计数估计，第一个周期全部走 power-of-two |
| P8 | `cacheroute_affinity` | 同 P7，强制 k_b = 1 |
| P9 | `ours_replicate` | 同 P7 框架，但每增加一份副本前判断 λ_b · T · (W_b^{k} − W_b^{k+1}) > prefill_ms(n_b, 0)，满足才加。冷启动代价设为 0 时必须退化为 P7 |
| P10 | `kvrouting` | 可选，不阻塞其他步骤 |

现有的 `lt / p2c / hash` 保留但不进实验矩阵。

## 4. 进程间接口

**环境变量（router）**

| 变量 | 含义 | 默认 |
|---|---|---|
| `WORKERS` | 逗号分隔的 worker URL 列表 | 未设置时退回 `N_WORKERS` + 端口 8001+i |
| `POLICY` | 见上表 | `rr` |
| `COST_MODEL` | 系数文件路径 | `configs/cost_model_v0.yaml` |
| `ROUTER_LOG` | 决策日志 JSONL 路径 | `router_decisions.jsonl` |
| `CONTROL_PERIOD_S` | P7/P8/P9 控制周期 | `30` |
| `Q_CAP` | P7/P8/P9 用的单卡负载拐点（req/s），由 E0 测出 | 无默认，P7–P9 必填 |
| `POLICY_PARAMS` | JSON 字符串，策略专属参数（阈值、w、保守系数等） | `{}` |

**HTTP header（load_gen → router）**。不往请求 body 里加任何字段，router 转发给 vLLM 的 body 与收到的一致。

| Header | 含义 |
|---|---|
| `X-Doc-Key` | 文档 id（key b） |
| `X-Req-Id` | 请求唯一 id，CSV 与 JSONL 靠它对齐 |
| `X-Prefix-Len` | 该 key 的前缀 token 数 n_b。**这是对原计划的补充**（原计划只有前两个）：P9 需要 n_b，直接带上比从 prompt 反推可靠。缺失时 router 退回 `len(prompt) - 256` |

**router 决策日志（JSONL，每个请求一行，`type = "decision"`）**

```
{"type":"decision","ts":<unix 秒, float>,"req_id":str,"key":str,"policy":str,
 "worker":int,"n":int,"matched":[int per worker],"est":[float per worker],
 "in_flight":[int per worker],"pending_ms":[float per worker],"decision_us":float}
```

- `est[i]` 是 router 对"这个请求放到 worker i 的 TTFT"的预测，所有策略都要算并记录（即使策略本身不用它），
  E4 用 `est[worker]` 与实测 TTFT 比较。
- `in_flight` / `pending_ms` 是**做决策时**（加上本请求之前）的值。
- P7/P8/P9 每个控制周期额外写一行 `type = "control"`：周期序号、每个准入 key 的 λ_b、k_b、分配集合 T(b)、
  新增副本列表；P9 还要写每次复制判断的不等式两边数值（用于 E3 分支 B 的"决策差异比例"分析）。

**load_gen 输出 CSV**

```
req_id,t,key,prefix_len,ttft_ms,prompt_tokens,cached_tokens,failed
```

`t` 是计划发送时刻（相对起点的秒）；`failed` 为 0/1；失败行的 `ttft_ms` 等留空。

**实验 YAML（`configs/<实验>.yaml`）**。load_gen、check_kb、run_matrix、analyze 读同一份。

```yaml
experiment: E1
model: Qwen/Qwen3-8B
n_workers: 3
slo_ms: 2000
warmup_frac: 0.10
q_len: 256
control_period_s: 30
cost_model: configs/cost_model_v0.yaml
configs:                       # 每项是一个"配置"，对应 results/<实验>/<name>/
  - name: len8k_s0.8_r0.75
    num_docs: 30               # 由 E0 容量反推
    prefix_len: 8192           # 整数，或列表表示混合 [512, 2048, 8192, 16384]
    zipf_s: 0.8
    whale_share: 0.0           # 巨鲸 key 占的流量份额，0 表示没有
    rate: 0.75                 # 见 rate_unit
    rate_unit: x_total_qcap    # x_total_qcap（乘以 n_workers × q_cap）或 rps（绝对值）
    num_req: 1200
policies: [rr, ll, cache, sglang, sglang_tuned, dynamo, ours]
seeds: [0, 1, 2]
calibration:                   # E0 结束后回填，其余实验引用
  kv_capacity_tokens: null
  q_cap: {512: null, 2048: null, 8192: null, 16384: null}
```

**每次运行的 `meta.json`**：git commit hash、配置副本、策略、seed、worker 数、`env/versions.txt` 的摘要、
起止时间、是否有效（失败率 < 0.5% 且请求数正确）。

## 5. 策略接口（`policies/`）

router 持有一个共享的 `State`，策略只读它，返回选中的 worker 下标。

```
class Req:   req_id: str; key: str; n: int; prefix_len: int; prompt: str
class State: n_workers: int; in_flight: list[int]; pending_ms: list[float]; pending_tok: list[int]
             matched(req, i) -> int          # 该请求在 worker i 上预计命中的 token 数
             est(req, i) -> float            # pending_ms[i] + prefill_ms(req.n, matched(req, i))
class Policy:
    name: str
    def pick(self, req: Req, state: State, now: float) -> int
    def on_tick(self, state: State, now: float) -> dict | None   # 控制周期回调，返回要写的 control 日志
```

状态更新（`in_flight`、`pending_ms`、命中表）留在 router 里，对所有策略用同一套代码，保证公平。

## 6. 不可违反的规则

1. 报告里的数字只能来自真实 vLLM 运行，并能追溯到 git commit、配置文件、原始数据文件。`fake_worker` 只用于单元测试。
2. 每种策略用完全相同的请求序列（同一 seed 逐字节相同）。
3. 每次运行前**重启**所有 vLLM worker 清空 prefix cache，不跨策略复用未重启的 worker。
4. 前 10% 请求为 warm-up，不计入指标。每个配置 3 个 seed，报告均值 ± 标准差（时间不够时先跑 1 个 seed）。
5. 不修改已拟合的 `prefill_ms` 系数；E0 若显示误差 > 15%，新增一套系数文件，新旧并存、可切换、分别报告。
6. 执行顺序 E0 → E1 → E2 → E3，E4 复用 E1 中 P6 的日志。每完成一个实验就提交结果并更新 `docs/PROGRESS.md`。
7. 需要人工确认的情况：E2 结果落在哪个分支及对应 E3 方案；同一关口连续两次修复仍不通过；
   **每一批要用 indus GPU 的运行开始之前**（见 6a 的硬性规则，取代原计划的"GPU 节点长时间拿不到"）。

## 6a. 运行平台：实验室服务器 indus（2026-11-19 决定，取代 CARC）

**所有实验在 indus 上跑，不再用 CARC。** 原始计划和本文件第 1 节里凡是写 CARC、Slurm、`sbatch`、L40S 的地方，
一律按本节替换：

- 3 个 vLLM worker 各占一张 RTX 6000 Ada（默认 GPU 0、1、2，启动前确认空闲），端口 8001–8003。
- 没有 Slurm：运行脚本是普通 bash，放在 `scripts/run_one.sh`、`scripts/run_matrix.sh`（取代第 2 节的 `slurm/*.sl`），
  在 tmux 会话里跑，断线不中断；没有作业时限，但仍要支持断点续跑。
- 通过 SSH 别名 `indus` 登录（用户 `jiakang`，需要 USC VPN），不需要两步验证。
- 环境优先复用 `~/ee451_serving/venv`（已有 vLLM 0.31.0），先核对再决定是否新建。
- **用 6 张卡，分成两组并行跑**（2026-11-19 repo 所有者决定）：A 组 GPU 0–2（端口 8001–8003，router 8000），
  B 组 GPU 3–5（端口 8011–8013，router 8010）。前提是先做一次干扰测试：同一配置单独跑与两组同时跑各一次，
  P99 差异在同配置两次重跑的正常波动以内才并行，否则退回单组。
  **分配规则：同一配置的所有策略必须在同一组里跑**（按实验或按配置分给 A/B，不按策略分），
  这样即使两组之间有系统差异，也不会影响策略之间的比较。每次运行的 `meta.json` 记录所在组和 GPU 编号。
- 先每个配置只跑 1 个 seed，再视时间补到 3 个。
- 共享机器：每次运行前后记录 `nvidia-smi` 和 `uptime`（负载），写进 `meta.json`；运行期间出现外部 GPU 进程
  或 CPU 负载明显升高的，该次运行标记为"受干扰"，重跑。

以下是 2026-11-19 的只读查询结果：

| 项目 | 实测 |
|---|---|
| GPU | 8× NVIDIA RTX 6000 Ada Generation，每张 49140 MiB，查询时全部空闲 |
| 驱动 / CUDA | 595.99.02 / 13.2 |
| CPU / 内存 / 磁盘 | 64 核 / 1007 GB / 根分区剩 773 GB（已用 89%） |
| 系统 | Ubuntu，glibc 2.35，Python 3.10.12，有 `uv`、`tmux`、`git`、`nvcc` |
| 调度器 | **没有 Slurm**，`sbatch` 不存在 |
| 已有环境 | `~/ee451_serving/venv` 里已装 vLLM 0.31.0；HF cache 里**没有** Qwen3-8B（只有 Qwen2.5-1.5B） |
| 其他用户 | 共享机器，查询时有另一位用户的 tmux 会话在线 |

与原计划的差别：GPU 不是 L40S（同为 48 GB、同一代芯片，但不能假定延迟相同），现有 profile
`ttft_8b_13955170.txt` 和 `prefill_ms` 系数必须先在 indus 上按步骤 0.4 复核（偏差 ≤ 5%），不通过就走 E0 重新拟合。
没有 Slurm，`slurm/*.sl` 需要改成普通 bash 脚本在 tmux 里跑。

**indus 上的硬性规则（来自 repo 所有者，优先级高于本文件其他内容）：**

1. 每次要用 indus 的 GPU 之前，必须先告诉他并得到同意：要跑什么、用哪几张卡、大约多久。一次同意不能沿用到下一次。
2. 不启动任何未经同意的 GPU 进程。只读查询（`nvidia-smi`、`ls`）不算。
3. 不碰、不停、不干扰任何已经在跑的东西，包括别人的进程和 tmux 会话。
4. 启动前重新查 `nvidia-smi`；目标卡上只要有别的进程，就停下来报告，不换卡硬上。

## 7. 分步计划的统一格式

每份 `docs/plans/NN_*.md` 按以下小节写。只写计划，不写实现代码；函数签名、数据结构、伪代码、命令行可以写。

1. **目标与范围**：这一步交付什么，不包含什么。
2. **依赖**：依赖哪些其他步骤的产出、哪些约定。
3. **任务分解**：编号的任务列表。每个任务写清：改/建哪个文件，关键函数和数据结构，算法（伪代码），边界情况，
   与原计划对应的步骤号（如 1.7）。细到 code agent 不需要再做设计决定。
4. **验收**：每个任务的可执行检查（具体命令、输入、通过标准），区分"本地用 fake_worker 可验"和"必须上 CARC 真机验"。
5. **风险与未决问题**：原计划没说清、需要团队拍板或需要 E0 数据才能定的事；对本约定的修改建议。
6. **预计工作量与可并行性**。
