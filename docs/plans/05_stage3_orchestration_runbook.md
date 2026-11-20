# 05 阶段 3：运行编排（3.1–3.5）与 E0→E3 执行 runbook

本文遵守 `docs/plans/00_contracts.md`（下称"约定"），尤其是 §6a 的 indus 硬性规则。只写计划，不写实现代码；
命令行、伪代码、文件格式是规格的一部分。凡是我认为约定需要改的地方，正文都按现约定设计，修改建议只写在 §5。

与兄弟计划的关系：router（`02`）、P7–P9 与 `check_kb`（`03`）、load_gen 与 configs（`04`）、分析（`06`）里已经写清的东西，
本文只引用、不重复。`01_stage0_environment.md`（并行编写中）负责环境、模型下载和步骤 0.4 复核，本文假设它的产出见 §2。

先给结论：

- **默认用 6 张卡分两组并行**（约定 §6a，owner 2026-11-19 决定）：A 组 GPU 0–2（worker 8001–8003，router 8000），
  B 组 GPU 3–5（worker 8011–8013，router 8010）。`run_one.sh`/`run_matrix.sh` 以 `--group A|B` 为参数。
  并行之前必须通过一次干扰测试（G3b / T8b，在 B1 里、E0 之前做）；不通过就退回单组（A）。
- **同一配置的所有策略永远在同一组里跑**：`run_matrix` 以"配置"为单位让两组动态认领，认领后该配置的全部策略、重试和以后的 seed
  都留在认领它的组（T3）。组和 GPU 编号写进 `meta.json`。
- **默认先跑每个配置 1 个 seed**（约 60 次），seed 1–2 视时间再补（G8）。
- 每次运行都完整重启 worker（约定规则 3）。`T_over` 估计 1.5–2.5 分钟（与 `04` T11 的 2 分钟一致），B1 实测后回填。
  E1 每次约 6 分钟，E2/E3 每次约 7.5 分钟。
- vLLM 启动条件对齐已有 profile（约定 §1 的新表）：`--gpu-memory-utilization 0.92`、模型固定到 snapshot `b968826d…`、
  `max_num_batched_tokens` 用默认值并从启动日志记录实际值。
- indus 上没有排队时间，但**每批 GPU 运行之前都必须停下来问 owner**，现在一次申请通常覆盖 6 张卡。真正的瓶颈是批次边界上 owner 是否在线。
  本文把运行切成 B0–B8 批次，每批给出可直接发送的申请模板（§3B.2）。
- 墙钟时间（§3A.T9）：阶段 0 约 1 h，打通 + 干扰测试约 1.25 h，E0 约 1.6–2 h（GPU 0 与 3 各跑两个长度），试点约 0.5 h，
  E1/E2/E3 的 seed 0 两组并行约 3.2–3.8 h；合计约 7.5–8.5 h 拿到完整的单 seed 结果（单组退路约 12–14 h）。补齐 seed 1–2 两组并行约 7 h（单组约 13.6 h）。
- 在 E0 之后、E2/E3 之前有一个**试点关口**（G5）：用真实数据检查 `03`/`04`/`06` 提出的几个风险（P9 ≡ P7、bootstrap 预热副本、
  冷启动在指标里看不见、噪声），然后停下来交给团队决定是否改负载设计。E1 不受这些风险影响，可以在团队讨论期间先跑。

---

## 1. 目标与范围

**交付（全部是新文件；现有文件一个不改）**

| 文件 | 对应原计划 | 内容 |
|---|---|---|
| `scripts/env.sh` | 0.3 / 3.1 | indus 上的路径、venv、模型与 revision、固定的 vLLM 参数、A/B 两组的 GPU 与端口。路径类数值取自 `01` |
| `scripts/lib.sh` | 3.1 | 被 `run_one.sh`、`run_e0.sh` 共用的 bash 函数：起/停进程组、`wait_up`、端口检查、GPU 检查、快照 |
| `scripts/preflight.sh` | 3.1 | 只读检查（不起任何 GPU 进程），输出用于 GPU 申请的状态摘要 |
| `scripts/run_one.sh` | 3.1 | 单次运行：起 worker → 探活 → 起 router → load_gen → 收集 → 停止 → 判定有效/受干扰 |
| `scripts/run_matrix.sh` + `scripts/matrix.py` | 3.2 | 按 YAML 遍历 配置 × 策略 × seed，断点续跑，在 tmux 里运行，进度可轮询，可干净停止 |
| `scripts/run_e0.sh` | 3.3 | E0 驱动：KV 容量、并发 profile、q_cap 自适应扫描 |
| `tools/run_monitor.py` | 3.1 | 运行期间每 5 s 采样 GPU 进程、显存、CPU，判定"受干扰" |
| `tools/calibrate.py` | 3.3 | 解析 KV 容量；q_cap 扫描的下一步决策与拐点选取；把标定值回填到各实验 YAML |
| `tools/fit_cost_model.py` | 3.4 | 评估 cost model 在并发下的误差、重新拟合、生成新系数文件 |
| `configs/smoke.yaml` | 3.1 | 打通用的小配置（不产生报告数字） |
| `configs/interference.yaml` + `scripts/run_interference.sh` | 3.5 | 两组并行之前的干扰测试（T8b，关口 G3b） |
| `configs/policy_params.yaml` | 3.1 | 每个策略的固定 `POLICY_PARAMS`（如 `sglang_tuned` 的阈值），见 §5-Q6 |
| `scripts/tests/` | 3.1/3.2 | 本地（fake 后端）验收脚本与桩（`tests/bin/nvidia-smi` 桩等） |
| 本文 §3B | 执行顺序表 1–9 | 分关口的执行 runbook：命令、验收、记录、失败处理、停下来问人的点 |

**不包含**

- 环境搭建、模型下载、步骤 0.2–0.5 的具体检查（`01`）。本文只规定这些检查用哪个批次申请 GPU，以及它们要交给本文的产出。
- router、策略、load_gen、`check_kb`、`analyze.py` 的实现（`02`/`03`/`04`/`06`）。本文只调用它们已经定义的命令行。
- `cost_model.py` 里新公式类的注册代码（属于 `02` T3 的扩展点）；本文只规定 `fit_cost_model.py` 产出的 YAML 格式和要注册的 `form` 名。
- trace 回放（2.6）的运行。它在 B8 里作为可选项，最先砍。

---

## 2. 依赖

| 依赖 | 来自 | 本文怎么用 |
|---|---|---|
| venv 路径、`CUDA_HOME`、`HF_HOME`、模型 snapshot `b968826d9c46dd6066d109eabc6255188de91218` 已在 HF cache、`env/versions.txt`、`env/topology.txt` | `01` | 填进 `scripts/env.sh`；`meta.json` 引用 `env/versions.txt` 的 sha256 |
| 已有 profile 的启动条件：`gpu_memory_utilization = 0.92`、L40S 上 `kv_cache_size_tokens = 179648`、`max_num_batched_tokens` 未知 | 约定 §1（`docs/source/carc_job13955170.log`） | `VLLM_ARGS` 用 0.92；`max_num_batched_tokens` 不显式设置，用 vLLM 默认值，每次运行从启动日志读出实际值写进 `meta.json`；KV 容量的预期范围（T6） |
| 步骤 0.4 结论（indus 与 L40S profile 的偏差，是否 ≤ 5%） | `01` | 决定 E0 的 cost model 路径（§3A.T7） |
| `vllm serve --help` 里是否有 `--enable-prompt-tokens-details` | `01`（只读检查，不需要 GPU） | 有就写进 `VLLM_ARGS`，否则 `cached_tokens` 可能全为 0（`04` 5.1-6） |
| indus 上的 repo 位置 | `01` | 本文默认 `~/ee451/router`（工作副本）+ `~/ee451/router.git`（裸仓库，用来从笔记本传代码）。`01` 定了别的路径就用它的 |
| router 的 `/health`、`/router/info`、SIGTERM 下日志落盘、`--timeout-graceful-shutdown 5`、`POLICY_PARAMS` 顶层保留键（`kv_capacity_tokens`、`tie_seed` 等） | `02` T1、T7、§5.3-C1/C4/C6 | `run_one.sh` 探活、存 `router_info_*.json`、构造 `POLICY_PARAMS`、校验 `tick_errors == 0` |
| `POLICY_PARAMS` 的 P7–P9 参数（`seed`、`q_cap_by_len`、`theta`、`cost_term`）；`tools/check_kb.py` 的命令行与退出码；`control` 行字段 | `03` 任务 D/E/F | `run_one.sh` 给 P7–P9 填 `q_cap_by_len`；`run_matrix --require-check-kb`；试点关口读 `control` 行 |
| `load_gen.py plan/run/list` 的命令行、退出码 0/2/3/4、`meta.json` 只写 `loadgen` 键；`real_ttft.py` 的并发命令；各 YAML 的内容与回填公式 | `04` T6、T7、T9、T10、T11 | `run_one.sh` 先 `plan --json` 再 `run`；`run_e0.sh` 的 profile 步；`calibrate.py writeback` 按 `04` T10 的公式回填 |
| `analysis/analyze.py check-run / experiment / e4 / all`、`branches.md`、`sanity.csv`、最近秩分位数 | `06` T10、T7、T8 | 每次运行后自检；每个实验后出表；分支判定作为"停下来问人"的依据 |
| 约定 §4 的环境变量、header、日志格式、YAML schema；§6 规则；§6a 硬性规则 | 约定 | 全文 |

本文的脚本任务（§3A）不依赖 GPU，可以与 `02`/`03`/`04`/`06` 的实现并行写；本地验收用 fake 后端（§4.1）。

---

## 3. 任务分解

### 3A 脚本

#### T1 `scripts/env.sh` 与 `scripts/lib.sh`（3.1）

**`scripts/env.sh`**（被 source；只做变量定义，不做任何 I/O）

```
EE451_ROOT=${EE451_ROOT:-$HOME/ee451/router}
VENV=${VENV:-$HOME/ee451_serving/venv}          # 以 01 的结论为准
MODEL=Qwen/Qwen3-8B
MODEL_REVISION=b968826d9c46dd6066d109eabc6255188de91218   # 与已有 profile 相同的 snapshot（约定 §1）
export HF_HOME=<01>                              # 模型所在的 HF cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1   # 每次启动不联网查 hub：省启动时间，也避免 hub 限流导致启动失败
export CUDA_HOME=<01>; export PATH=$CUDA_HOME/bin:$PATH     # FlashInfer JIT 需要 nvcc（沿用 run_router.sl 的做法）
VLLM_ARGS=(--host 127.0.0.1 --revision $MODEL_REVISION --tokenizer-revision $MODEL_REVISION
           --gpu-memory-utilization 0.92 --enable-prefix-caching [--enable-prompt-tokens-details])
# 两组（约定 §6a）。n_workers < 3 时取该组的前 n_workers 张卡和端口（E0 用 A 组的 GPU 0、端口 8001、router 8000）
GROUP_A_GPUS=(0 1 2); GROUP_A_PORTS=(8001 8002 8003); GROUP_A_ROUTER=8000
GROUP_B_GPUS=(3 4 5); GROUP_B_PORTS=(8011 8012 8013); GROUP_B_ROUTER=8010
STARTUP_TIMEOUT_S=600; STOP_TIMEOUT_S=60; GPU_RELEASE_TIMEOUT_S=90
GPU_IDLE_MEM_MIB=1024       # 目标卡显存占用超过它就视为"有人在用"
```

- `--gpu-memory-utilization 0.92`：与已有 profile 一致（约定 §1）。`run_router.sl` 里的 0.90 不再使用。
- `--revision`：把模型固定到 profile 用过的 snapshot。仍然用模型名 `Qwen/Qwen3-8B` 启动（而不是 snapshot 路径），
  这样 `/v1/models` 的 id 与 load_gen 请求体里的 `model` 字段一致。启动后核对日志里解析出的模型目录含这个 sha。
- **不设 `--max-num-batched-tokens`**：profile 的日志里没有它的值（约定 §1），用 vLLM 默认值；`run_one.sh` 每次从启动日志
  读出实际生效值（vLLM 在引擎配置行和 chunked prefill 提示里打印 `max_num_batched_tokens=…`），写进 `meta.json` 并纳入
  `result_code_hash`。所有运行的这个值必须相同，B1 记录它；它若因为默认值随环境变化而改变，`matrix.py` 会把旧结果判为过期并停下来。
- `--host 127.0.0.1`：共享机器上，我们的端口只对本机开放，别人的程序不会误打到我们的 worker，我们也不会被外部流量干扰。
- 不设 `--enforce-eager`，不改 vLLM 默认的编译和 CUDA graph 行为，与已有 profile 的条件一致。
- `--num-gpu-blocks-override 11228`（把 KV 容量压到与 L40S 完全相同）默认**不用**，见 §5-Q14。
- `env.sh` 在 git 里；改它会改变 `result_code_hash`（T3），已有结果会被判为过期，这是有意的。

**`scripts/lib.sh` 的函数**（`set -Eeuo pipefail` 由调用方设置）

| 函数 | 行为 |
|---|---|
| `spawn ROLE LOGFILE CMD...` | `setsid CMD... > LOGFILE 2>&1 &`；取 `$!`，确认 `ps -o pgid= -p $!` 等于 `$!`（即新进程组组长），否则立即杀掉这个 PID 并失败。向 `$RUN_DIR/pids.tsv` 追加一行 `role pid pgid starttime cmd`，`starttime` 取 `/proc/<pid>/stat` 第 22 字段。用进程组的原因：vLLM 0.31 的 API server 会再派生 EngineCore 子进程，只杀 API server 的 PID 会留下占着显存的孤儿 |
| `ours PGID STARTTIME` | 组长进程仍存在且 `starttime` 与记录相同时返回真。防 PID 复用：我们只对自己记录过、且没被复用的进程组发信号 |
| `stop_group ROLE TIMEOUT` | 若 `ours`：`kill -TERM -- -PGID`，每 0.5 s 查一次组内是否还有进程（`pgrep -g PGID`，这是按组号查询，不是按名字），超时后 `kill -KILL -- -PGID`。**禁止** `pkill`/`killall`/`fuser -k`/按 GPU 杀进程/`nvidia-smi --gpu-reset` |
| `wait_up PORT ROLE` | 沿用 `run_router.sl` 的 `wait_up`：每 2 s 一次，先 `kill -0` 组长（死了就 `tail -40` 它的日志并失败），再 `curl -sf http://127.0.0.1:PORT/health`；另外 grep 日志里的致命模式（`CUDA out of memory`、`Address already in use`、`Traceback`、`RuntimeError`），一出现就失败，不必等满超时。超时 `STARTUP_TIMEOUT_S` |
| `port_free PORT` | 依次尝试 `ss -Hltn "sport = :PORT"`、`lsof -nP -iTCP:PORT -sTCP:LISTEN`（笔记本上没有 `ss`）、Python `socket.bind(("127.0.0.1", PORT))`。被占用时打印占用者信息并返回假。**不换端口** |
| `gpu_check GPUS` | 只读：`nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits` 与 `--query-compute-apps=gpu_uuid,pid,used_memory,process_name`。目标卡上有任何 compute 进程，或 `memory.used > GPU_IDLE_MEM_MIB`，或利用率 > 5%：打印并返回假。PID 属于本次运行之前遗留的、我们自己记录过的进程组时，返回"自己的残留"（区别于"别人的进程"），由调用方决定（T2 退出码 14 与 11） |
| `snapshot DIR` | 写 `nvidia-smi.txt`（完整输出）、`gpu.csv`、`apps.csv`、`uptime.txt`、`loadavg`、`free.txt`、`df.txt`（repo 所在分区） |
| `log MSG` | 带 UTC 时间戳写到 stdout 和 `$RUN_DIR/run_one.log` |

#### T2 `scripts/run_one.sh`（3.1）

**参数**

```
scripts/run_one.sh --config configs/E1.yaml --name len8k_s0.8_r0.75 --policy ours --seed 0
                   --group A|B                    # 决定 GPU 与端口（T1 的 GROUP_* 表）；必填
                   [--gpus 0 ...]                 # 只能取该组 GPU 的子集（E0 用 --group A --gpus 0）；不能跨组
                   [--batch NAME]                 # 批次名，用来找批准文件（T3）；--backend fake 时不需要
                   [--policy-params JSON]         # 叠加在 configs/policy_params.yaml 之上
                   [--cost-model PATH]            # 覆盖 YAML 的 cost_model 字段
                   [--rate X --rate-unit U --num-req N]   # 透传给 load_gen（E0、smoke 用）
                   [--start-barrier PATH]         # 干扰测试用：router 就绪后等另一组也就绪再开始负载（T8b）
                   [--out-root results] [--backend vllm|fake] [--allow-uncalibrated]
                   [--force] [--dry-run]
```

- 实际使用的卡 = `--gpus`（若给出）或该组的前 `n_workers` 张卡；端口取该组端口表的对应位置，router 端口取该组的。
  个数与 YAML 的 `n_workers` 不符、或 `--gpus` 含不属于该组的卡 → 退出码 2。端口不提供单独的覆盖参数，避免两组撞端口。
- `--backend fake`：起 `uvicorn fake_worker:app` 代替 vLLM，跳过 GPU 检查和 KV 容量解析，`--out-root` 强制为 `results_fake`，
  `meta.json` 写 `"backend": "fake"`（`06` C6 会拒绝处理）。只用于本地验收脚本本身。
- `--dry-run`：打印将要设置的环境变量、命令行、输出路径、预计时长，不起任何进程。

**目录**

- 运行目录 `logs/runs/<实验>/<配置>/<label>_seed<k>/<UTC 时间戳>/`（`label` = `POLICY`，见 §5-Q5）。所有中间产物都先写在这里。
- 结果路径（约定 §2）：`<out-root>/<实验>/<配置>/<label>_seed<k>.{csv,jsonl,meta.json}`。
- 旧尝试：`results/_attempts/<实验>/<配置>/<label>_seed<k>/<UTC 时间戳>/`。

**流程**

```
0  预检（不起任何进程）
   a. source env.sh、激活 venv；cd 到 repo 根目录；ulimit -n 65536（04 T5 的要求，router 和 vLLM 继承）
   b. 结果路径已有 meta.json 且 valid=true 且 result_code_hash 与本次相同，且没给 --force：打印 SKIP，退出 0
      已有但无效、过期或给了 --force：把旧的三件套移到 results/_attempts/...（不删除）
   c. python load_gen.py plan --config C --name N --seed S [覆盖参数] --json > RUN_DIR/plan.json
      退出码非 0 → 退出码 2。从中取 q_cap_eff、expected_duration_s、num_req、workload_sha256
   d. 实验不是 E0/SMOKE 且 calibration.kv_capacity_tokens 为 null，且没给 --allow-uncalibrated → 退出码 2（02 R4）
   e. 批准检查（T3 的批准文件；--backend fake 时跳过）：不存在、GPU 不在批准范围内、已过期 → 退出码 15
   e2. 组归属检查（T3 的认领表）：该 (实验, 配置) 已被另一组认领 → 退出码 2（防止同一配置的策略跨组）
   f. 端口：router 端口和 N 个 worker 端口逐个 port_free；任一被占 → 退出码 10
   g. GPU：gpu_check；别人的进程或显存被占 → 退出码 11；自己上一次运行的残留 → 等 GPU_RELEASE_TIMEOUT_S，仍在 → 退出码 14
   h. 磁盘：repo 所在分区剩余 < 50 GB → 退出码 2
   i. snapshot RUN_DIR/pre；起 run_monitor（T4）先采 10 s 基线
1  起 worker：对 i = 0..N-1 并行
      spawn worker$i RUN_DIR/vllm_$port.log env CUDA_VISIBLE_DEVICES=${GPUS[i]} vllm serve $MODEL --port $port "${VLLM_ARGS[@]}"
   对每个 worker wait_up；任一失败 → 退出码 12
   读每个 worker 的生效配置：GET /metrics 里的 vllm:cache_config_info 行（含 kv_cache_size_tokens、num_gpu_blocks、
   gpu_memory_utilization、enable_prefix_caching、block_size；约定 §1 的数字就是从这一行读出的），
   启动日志作为后备（"GPU KV cache size: N tokens"）；max_num_batched_tokens 与模型 snapshot 目录从启动日志读
   （tools/calibrate.py kv --metrics ... --log ...）。
   gpu_memory_utilization ≠ 0.92、enable_prefix_caching 不为真、snapshot 不是 MODEL_REVISION → 退出码 12（配置错了，跑了也没用）
   N 个 kv_cache_size_tokens 相差 > 1% → 无效原因 kv_capacity_mismatch；calibration 已回填且与之相差 > 2% → 无效原因 kv_capacity_drift
   （A、B 两组之间同样适用：两组的卡是同型号，容量应相同）
   GET /v1/models 必须含 $MODEL；/health 的响应里不能含 "fake"（02 C6）
   编译热身：对每个 worker 直接发 2 个 64 个字母 "x" 的请求（max_tokens=1）。它们与数字串负载没有任何公共 block，
   不会被 router 看见，作用只是把首个请求的一次性开销挪出运行。结果记进 meta，不进 CSV
2  起 router：
      env POLICY=P WORKERS=http://127.0.0.1:8001,... COST_MODEL=<解析结果> ROUTER_LOG=RUN_DIR/router.jsonl
          CONTROL_PERIOD_S=<YAML control_period_s> [Q_CAP=<q_cap_eff>] POLICY_PARAMS=<合并结果>
      spawn router RUN_DIR/router.log uvicorn router:app --host 127.0.0.1 --port $ROUTER_PORT --log-level warning --timeout-graceful-shutdown 5
   等 /health（30 s），失败 → 退出码 13。存 GET /router/info 为 router_info_start.json，
   核对其中 policy、workers、cost model sha256 与本次期望一致，不一致 → 退出码 13
3  跑负载：
      timeout --signal=TERM $((expected_duration_s + 300)) python load_gen.py run --config C --name N --seed S
          --out RUN_DIR/run.csv --meta RUN_DIR/meta.json --url http://127.0.0.1:$ROUTER_PORT/v1/completions [覆盖参数]
   记录退出码（0/2/3/4；124 表示看门狗超时）
4  收集：GET /router/info → router_info_end.json；每个 worker GET /metrics 存 worker_metrics_<port>.txt
   （prefix cache 计数，沿用 run_router.sl 的 grep）；kill -0 每个 worker（运行中途有没有死）
5  停止：stop_group router 15；stop_group worker* STOP_TIMEOUT_S；stop_group monitor 5
   等目标卡显存回到 pre 快照的水平（± GPU_IDLE_MEM_MIB），超时 → 本次标无效并退出码 14（不再起下一次，交人处理）
   snapshot RUN_DIR/post
6  判定并写 meta.json（读入—只改自己的键—原子写回；loadgen 键保持原样，04 T6）
   python analysis/analyze.py check-run --csv RUN_DIR/run.csv --jsonl RUN_DIR/router.jsonl --meta RUN_DIR/meta.json
          --config C --config-name N --rr-check warn  → 结果存 check_run.json
7  落盘：mkdir -p 结果目录；依次 mv run.csv、router.jsonl 到 <label>_seed<k>.csv/.jsonl，最后 mv meta.json
   （meta.json 最后出现，它的存在就是"这次运行已完整落盘"的标志）
8  退出码见下表
```

**`POLICY_PARAMS` 的合并顺序**（后者覆盖前者）

1. router 级保留键（`02` §3.0）：`kv_capacity_tokens` = `calibration.kv_capacity_tokens`；`tie_seed` = 运行的 seed。
2. 只对 `cacheroute`、`cacheroute_affinity`、`ours_replicate`：`seed` = 运行的 seed；`q_cap_by_len` = `calibration.q_cap` 里非空的项
   （`03` Q5：混合长度下不能只靠标量 `Q_CAP`）。`Q_CAP` 环境变量 = `plan.json` 的 `q_cap_eff`（`04` 5.2-3）。
3. `configs/policy_params.yaml` 里该策略的条目（例如 `sglang_tuned: {abs: <G5 定的值>}`）。
4. `--policy-params` 命令行。

合并后的 JSON 原样写进 `meta.json`。`tie_seed` 和 `seed` 取运行 seed 的理由：不同 seed 之间的差异同时包含负载和路由随机性，
方差估计更诚实；同一 `(配置, seed)` 重跑时两者都相同，可以检验可重复性。

**`COST_MODEL` 的解析**：`--cost-model` > YAML 的 `cost_model` 字段。`run_one.sh` 总是显式给 router 设置 `COST_MODEL`。
调用者环境里已经有 `COST_MODEL` 且与解析结果不同 → 退出码 2（不允许环境变量悄悄改变实验条件）。§3A.T7 说明怎样用它切换重拟合的模型。

**`meta.json` 中由 `run_one.sh` 写的顶层键**（`loadgen` 键由 `load_gen.py` 写，`04` T6）

| 键 | 内容 |
|---|---|
| `format` | `"run-1"` |
| `experiment`、`config_name`、`policy`、`label`、`seed`、`batch`、`attempt` | 标识；`attempt` 从 1 起，`_attempts/` 里的旧尝试数 + 1 |
| `backend` | `"vllm"` 或 `"fake"` |
| `git_commit`、`git_dirty_files` | `git rev-parse HEAD`；`git status --porcelain` 的非空行（只允许 `configs/E0.yaml`、`configs/interference.yaml`，见 T3） |
| `result_code_hash` | T3 的定义 |
| `config_file`、`config_sha256`、`config_copy` | YAML 路径、文件哈希、该配置项与顶层字段合并后的完整副本 |
| `rate_rps`、`q_cap_eff`、`workload_sha256`、`num_req` | 从 `plan.json` 复制（`06` Q3 要的字段） |
| `group`、`n_workers`、`gpus`、`gpu_uuids`、`ports`、`router_port` | `group` 是 `"A"` 或 `"B"`（约定 §6a 要求记录组和 GPU 编号） |
| `model`、`model_revision`、`vllm_args`、`vllm_version`、`env_versions_sha256` | `vllm_version` 每批只查一次（批次开始时 `python -c 'import vllm; print(vllm.__version__)'`，缓存在批次目录） |
| `vllm_effective` | 每个 worker 的 `cache_config_info` 全部字段、`max_num_batched_tokens`、解析出的 snapshot 目录 |
| `cost_model` | `{path, sha256, name}`，与 `router_info_start.json` 里 router 报告的一致 |
| `policy_params`、`q_cap_env`、`control_period_s` | 实际传给 router 的值 |
| `kv_cache_tokens` | 每个 worker 的 `kv_cache_size_tokens` |
| `timing` | `t_start`、`t_workers_up`、`t_router_up`、`t_load_start`、`t_load_end`、`t_stopped`、`worker_startup_s[]`、`t_over_s` = 总时长 − 负载阶段时长 |
| `snapshots` | `pre`、`post` 各自的 `gpu`（每卡 index/memory.used/util）、`compute_apps`、`uptime`、`loadavg`、`free_mem_gb` |
| `monitor` | T4 的汇总 |
| `router_info_end` | `tick_errors`、`missing_req_id/doc_key/prefix_len`、`bad_prefix_len`、`in_flight`、`pending_ms`、`parse_us`、`log_us` |
| `worker_metrics_end` | 每个 worker 的 prefix cache queries / hits 计数 |
| `counts` | `csv_rows`、`decision_lines`（`grep -c '"type":"decision"'`）、`control_lines` |
| `loadgen_exit`、`check_run` | load_gen 退出码；`check-run` 的退出码与无效原因 |
| `valid`、`invalid_reasons[]`、`disturbed`、`disturbed_reasons[]` | 判定结果 |

**有效性判定**：`valid = true` 当且仅当以下全部成立，否则把不满足的项写进 `invalid_reasons`：

1. `loadgen.valid_loadgen` 为真且 `loadgen_exit == 0`（约定的"失败率 < 0.5% 且请求数正确"，加上 `04` 的迟到检查）；
2. `decision_lines == num_req`；`router_info_end` 里 `tick_errors == 0`、四个 header 回退计数都为 0、`in_flight` 全 0；
3. 所有 worker 坚持到第 5 步之前没死；KV 容量一致（第 1 步）；
4. `check-run` 没有报硬检查失败（尤其 `06` C8 `impossible_hit`：它是"worker 没真正清空 cache"的直接证据）；
5. 没有受干扰（T4）。受干扰时 `disturbed = true`，同时 `valid = false`、`invalid_reasons` 含 `disturbed:<原因>`，这样 `06` 的 C5 会自动排除它。

**退出码**

| 码 | 含义 | 结果文件 | `run_matrix` 的反应 |
|---|---|---|---|
| 0 | 有效（或 SKIP） | 有 | 下一个 |
| 2 | 配置/用法错误、未标定、磁盘不足、`COST_MODEL` 冲突 | 无 | 停止整个批次 |
| 10 | 端口被占 | 无 | 停止，报告占用者 |
| 11 | 目标卡上有别人的进程或显存被占 | 无 | **停止并报告**（硬性规则 4，不换卡） |
| 12 | worker 启动失败 | 无（日志在运行目录） | 重试 1 次，仍失败则停止 |
| 13 | router 启动失败或生效配置不符 | 无 | 停止 |
| 14 | 我们自己的进程没释放显存 | 视阶段 | **立即停止**，人工查看（不允许按 GPU 杀进程） |
| 15 | 批准文件缺失、范围不符或过期 | 无 | 停止，重新申请 |
| 20 | 跑完但无效（不含受干扰） | 有，`valid=false` | 同一组合最多再试 1 次（`--max-attempts 2`）；连续 3 个组合无效则停止 |
| 21 | 受干扰 | 有，`valid=false`、`disturbed=true` | 只读等待 10 分钟后重试，最多 2 次；GPU 上的外来进程仍在则走 11 |
| 30 | 收到 SIGINT/SIGTERM | 无（中间产物移入 `_attempts`） | 视为"停止请求" |

**trap 清理**：`trap cleanup EXIT`，`trap 'on_signal INT' INT`，`trap 'on_signal TERM' TERM HUP`。
`on_signal` 只设标志并让当前阶段尽快结束（load_gen 收到 SIGTERM 会按 `04` T5 提前中止）；`cleanup` 按启动的逆序
（monitor → load_gen → router → worker）对 `pids.tsv` 里每个仍然 `ours` 的进程组调用 `stop_group`，再做第 5 步的显存释放检查，
把运行目录里已有的 CSV/JSONL/meta 标成无效并移入 `_attempts`，最后写 `exit_code` 文件。清理逻辑只依据 `pids.tsv`，
不按进程名、端口或 GPU 推断"哪些是我们的"。

**重启的时间成本**（B1 实测后回填到 `docs/PROGRESS.md`，并替换 T9 里的 2 分钟）

| 阶段 | 估计 | 依据 |
|---|---|---|
| 3 个 worker 并行启动到 `/health` | 60–120 s | 16 GB 权重从页缓存读入 10–20 s；torch.compile 命中 `~/.cache/vllm` 后 10–30 s；CUDA graph 捕获 10–20 s；三个进程同时启动会争 CPU。第一次启动（没有编译缓存）可能 3–4 分钟 |
| KV 解析、编译热身、router 启动 | 5–10 s | |
| load_gen 生成负载 | 1–3 s | `04` T2 只用 `Generator.random()` |
| 停 router + 停 worker + 等显存释放 | 10–30 s | |
| `check-run` 与落盘 | 5–10 s | |
| 合计 `T_over` | **约 1.5–2.5 分钟** | 与 `04` T11 的 2 分钟一致。180 次运行合计约 4.5–7.5 小时花在重启上。两组的重启时刻可能重叠（6 个 worker 同时启动争 CPU 和磁盘），B1 分别记录"单组重启"和"两组同时重启"的耗时 |

用 `POST /reset_prefix_cache` 代替重启可以省掉其中大部分，但与约定规则 3 冲突，需要先验证，见 §5-Q1。

#### T3 `scripts/run_matrix.sh` 与 `scripts/matrix.py`（3.2）

**命令行**

```
scripts/run_matrix.sh start  --batch NAME --groups A,B | A | B --configs configs/E1.yaml[,configs/E2.yaml,...]
                             [--seeds 0[,1,2]] [--only-configs GLOB[,GLOB]] [--policies p[,p]]
                             [--policy-params JSON] [--require-check-kb] [--check-kb-allow GLOB[,GLOB]]
                             [--max-attempts 2] [--accept-stale | --redo-stale]
scripts/run_matrix.sh plan   (同上参数)      # 不起 tmux、不起进程：打印有序列表、每项状态、预计时长、按两组估算的墙钟
scripts/run_matrix.sh status [--batch NAME] [--json]
scripts/run_matrix.sh stop   --batch NAME [--group A|B] [--now]
```

`run_matrix.sh` 只负责 tmux、锁和信号；遍历、认领、跳过、重试、进度都在 `scripts/matrix.py` 里（Python，直接 `import load_gen` 取配置列表）。
`--groups A,B` 时启动两个驱动进程，每组一个，共享同一份组合清单和认领表；`--seeds` 省略时默认 `0`（约定 §6a：先每个配置 1 个 seed）。

**tmux**

- `start` 不在 tmux 里时：确认没有同名会话（`tmux has-session -t ee451_<batch>_<组>`，只读），然后每组
  `tmux new-session -d -s ee451_<batch>_<组> "scripts/run_matrix.sh _inside --group <组> <原参数>"`，打印会话名后立即返回。
  这样笔记本上的 ssh 断开（VPN 掉线）不影响运行。
- 已存在同名会话 → 拒绝。所有 tmux 操作只针对 `ee451_` 前缀的会话；`tmux ls` 只用于查看。**不 attach、不发送按键、不杀**任何非 `ee451_` 的会话。
- 批次结束后会话自然退出（最终状态都在 `status.json` 和日志里）。

**锁**：每组一把 `flock -n logs/matrix/group_<组>.lock`（同一组的卡和端口同时只能有我们的一个驱动在用）。拿不到 → 拒绝。

**组合清单的顺序**（"先把每样都跑完一个 seed，再跑第二个 seed"）

```
for seed in sorted(--seeds ∩ 每个 YAML 的 seeds):          # 最外层是 seed，跨所有 YAML 文件
  for cfgfile in --configs（给定顺序）:
    for cfg in YAML 的 configs（文件内顺序，按 --only-configs 过滤）:
      policies = YAML 的 policies（按 --policies 过滤）
      order = 用 sha256(f"{experiment}/{cfg}/{seed}") 作种子对 policies 做确定性洗牌
      unit (cfgfile, cfg, seed) = [(policy) for policy in order]      # 一个"单元" = 一个配置在一个 seed 下的全部策略
```

策略顺序在每个单元内确定性地打乱：如果一晚上 GPU 温度或别人的负载有趋势，固定顺序会让某个策略总排在最后，
打乱后这种漂移会在配置之间抵消。顺序本身写进 `plan.txt`，可复现。

**两组之间的分配：按配置认领**（约定 §6a 的分配规则）

- 认领表：`logs/claims/<实验>/<配置>`，文件内容是组名，用 `os.open(O_CREAT | O_EXCL)` 原子创建，谁先创建归谁。认领粒度是 `(实验, 配置)`，**不含 seed**。
  `--claim-unit sweep`（干扰测试发现两组本身有系统差异时使用，T8b）把粒度放大到"扫描组"：同一实验里除 `name/rate/num_req` 外字段都相同的配置一起认领，
  认领文件放在 `logs/claims/<实验>/sweep_<字段哈希>`。
- 每个驱动按清单顺序取下一个单元：该配置已被本组认领 → 跑；未被认领 → 尝试认领，成功就跑；已被另一组认领 → 跳过（留给那一组）。
- 认领之后，该配置的**全部策略、所有重试、以后补跑的 seed**都在这一组里跑。于是两组之间即使有系统差异（卡、PCIe、NUMA），
  也只会落在"配置之间"，不会落在同一配置的策略之间，也不会混进 seed 间方差。
- 动态认领自动平衡两组：一组跑完手上的单元就去认领下一个未认领的配置。单个单元的长度只有 2–7 个策略 × 6–7.5 分钟，最后的等待最多一个单元。
- 一个驱动在认领表里看到"清单剩下的单元全部属于另一组"时结束，状态 `done_waiting_other`。
- `run_one.sh` 预检时再查一次认领表（T2 第 0e2 步），双重保证。
- 退回单组（干扰测试不通过，或 B 组的卡被占）：`scripts/run_matrix.sh reassign --from B --to A --experiment X` 把 B 组认领的、
  **尚未全部完成**的配置改归 A，并把这些配置已有的 B 组结果移入 `results/_attempts/`（它们要在 A 组重跑，保证同一配置全在一组）；
  B 组已经全部完成的配置保持不变。
- 认领表不进 git（在 `logs/` 下），但每次运行的 `meta.json` 记录了 `group`，分析时可以复核（§5 对 `06` 的建议）。

**跳过与过期**

- 组合"已完成" = 结果路径上的 `meta.json` 存在、`valid = true`、并且 `result_code_hash` 与现在相同。
- `result_code_hash` = sha256，输入是：`router.py`、`cost_model.py`、`policies/`、`load_gen.py` 的 git blob id；
  该组合解析后的配置项（`config_copy`，不是整个 YAML 文件）；`cost_model` 文件的 sha256；合并后的 `POLICY_PARAMS`；`VLLM_ARGS`；`vllm_version`。
  不含 `scripts/`、`analysis/`、`tools/`（改这些不影响测量）。
- 已有有效结果但哈希不同 = "过期"。默认**停下来**列出过期组合（混用不同代码的结果是可追溯性问题，需要人决定）；
  `--accept-stale` 保留旧结果并在 `progress.log` 里记一笔，`--redo-stale` 把它们当作未完成。
- 工作区要求：上述影响测量的文件以及 `scripts/env.sh` 必须与 HEAD 一致（`git diff --quiet HEAD -- <文件>`），否则拒绝启动。
  例外只有两个：`configs/E0.yaml`（E0 的自适应扫描会在末尾追加档位，T6）和 `configs/interference.yaml`（干扰测试开始时按 B1 的 KV 容量回填，T8b）。
  每次运行的 `config_copy` 已经记下了实际用的配置项，这两个文件在批次结束后回传笔记本提交。

**批准文件**（硬性规则 1 的机械护栏，不能代替 owner 在聊天里的同意）

- 路径 `logs/approvals/<batch>.json`（`logs/` 不进 git），由执行 agent 在**收到 owner 明确同意之后**写入：
  `{"batch", "gpus": [...], "approved_at": ISO8601, "max_hours": 数字, "start_by": ISO8601, "scope": "一句话", "approver_reply": "owner 回复原文（短）"}`。
- `matrix.py` 启动时检查：文件存在；本驱动所在组的卡 ⊆ `gpus`（两组并行时批准文件必须含 0–5）；现在早于 `start_by`（默认 `approved_at` + 2 h，过了就重新问，因为卡的状态可能变了）。
- 运行中：每次运行开始前检查已用时间；超过 `max_hours` 打警告；超过 `1.25 × max_hours` 在当前运行结束后停止（状态 `approval_expired`），agent 申请延长。
- `run_one.sh` 自己也检查一次（防止有人绕过 `matrix.py` 直接调用）。

**`--require-check-kb`**：批次开始前，对每个含 P7/P9 的 YAML 运行
`python tools/check_kb.py <yaml> --replay --seeds <批次的 seeds> --allow <--check-kb-allow 的各项>`，退出码非 0 → 不启动，状态 `check_kb_failed`，把它的输出贴进 `status.json`。

**进度**（笔记本端 agent 只读轮询）

- `logs/matrix/<batch>/<组>/status.json`（每组一份，每次状态变化原子写）：
  `{batch, group, state: running|stopping|done|done_waiting_other|stopped|blocked, blocked_reason, started_at, updated_at, gpus, total, done, valid, invalid, disturbed, skipped, retried,
    claimed_configs: [...], current: {experiment, config, policy, seed, attempt, phase, started_at, run_dir}, eta_s, t_over_median_s, last: [最近 10 次的摘要]}`。
  `phase` 由 `run_one.sh` 写进运行目录的 `phase` 文件（`preflight / workers / router / load / collect / stop / judge`），`matrix.py` 转抄。
- `logs/matrix/<batch>/status.json`：两组的合并视图（由 `status` 子命令或任一驱动在写自己那份之后重写），含整个批次的完成数和墙钟 ETA。
- `logs/matrix/<batch>/progress.log`：每次运行结束追加一行 TSV（两组写同一个文件，用 `flock` 保护）
  `ts batch group experiment config policy seed attempt exit valid disturbed dur_s t_over_s p99_ms reasons`（`p99_ms` 取自 `check_run.json`）。
- `logs/matrix/<batch>/plan.txt`：启动时写出完整的有序单元列表与每项预计时长。
- `eta_s`（墙钟）：把剩余单元按"每个单元的 Σ `expected_duration_s` + 策略数 × `T_over` 中位数（还没有实测时用 120 s）"
  模拟分给最早空闲的组，取两组中较晚的结束时刻。
- `scripts/run_matrix.sh status` 把合并视图格式化输出（一屏），`--json` 原样输出。

**停止**

- `stop --batch X [--group G]`：创建 `logs/matrix/X/STOP`（或 `logs/matrix/X/G/STOP` 只停一组）。驱动在每次运行之间检查，看到就在当前运行结束后退出（状态 `stopped`）。
  只停一组时，另一组继续，但不会去认领已被停掉那组认领的配置。
- `stop ... --now`：向 `logs/matrix/X/<组>/driver.pid` 记录的 `matrix.py` 发 SIGTERM；它把 SIGTERM 转给当前的 `run_one.sh`（自己的子进程），
  后者的 trap 完成清理（退出码 30），然后 `matrix.py` 退出。不使用 `tmux kill-session`，除非 `driver.pid` 已不存在且会话还挂着。

**`matrix.py` 自身的退出码**：0 全部有效；1 有组合在用完重试后仍无效；2 收到停止请求；3 被阻塞（GPU 被占、批准问题、过期、check_kb）。
一组被阻塞（例如退出码 11：它的卡上出现了别人的进程）时，另一组不受影响继续跑；agent 照常停下来报告被阻塞的那一组。

#### T4 `tools/run_monitor.py`："受干扰"的判定（3.1）

```
python tools/run_monitor.py --group A --gpus 0,1,2 --pids-file RUN_DIR/pids.tsv --interval 5 --out RUN_DIR/monitor.csv
                            --phase-file RUN_DIR/phase --summary RUN_DIR/monitor_summary.json
```

每 5 s 一行：`ts, phase, loadavg1, total_busy_cores, our_cores, foreign_cores, gpu<i>_mem_mib, gpu<i>_util, foreign_gpu_pids`。

- `total_busy_cores`：`/proc/stat` 两次采样之差。`our_cores`：`pids.tsv` 里所有进程组的成员（遍历 `/proc/*/stat`，第 5 字段 pgrp 属于我们的组）的
  utime + stime 之差。每次重读 `pids.tsv`（router、load_gen 是后来才起的；load_gen 也用 `spawn` 起，有自己的组）。
- 兄弟组：`run_one.sh` 启动时把自己的 `pids.tsv` 路径写进 `logs/active/<组>`，结束时删除。monitor 同时读另一组的那份，
  把它的进程算作 `sibling_cores`，**不算外来**（两组并行是 owner 批准的常态，它的影响由干扰测试 G3b 单独评估）。
  `foreign_cores = total − ours − sibling`。
- 每行另记 `sibling_active`（另一组此刻是否在负载阶段），分析时可以按它分组比较。
- 外来 GPU 进程：`--query-compute-apps` 在我们的卡上出现、且 pgrp 不属于我们的 PID。
- 我们的卡显存漂移：负载阶段内 `memory.used` 相对"worker 就绪后"的值变化 > 1024 MiB（vLLM 预分配显存，正常情况下几乎不变）。

**判定规则（初值，B1 时用实测基线校准，见 §5-Q3）**，只看 `phase = load` 的样本：

| 结果 | 条件 |
|---|---|
| 受干扰：GPU | 任一样本里我们的卡上有外来进程；或显存漂移 > 1024 MiB |
| 受干扰：CPU | `foreign_cores` 的 30 s 滑动平均 > max(16, 预检基线 + 12) 持续 ≥ 30 s；或任一样本 `loadavg1 > 56`（64 核） |
| 只记录 | 我们两组以外的卡上出现新的 GPU 进程（可能争 PCIe/CPU，记 `foreign_gpu_other`）；`foreign_cores` > 8 |

另外 `04` 的 `late_frac > 1%`（load_gen 自己跟不上计划）已经让运行无效，与这里互补。
"受干扰"的运行按 T2 的退出码 21 处理：只读等待、重试；外来 GPU 进程还在就停下来报告。

#### T5 `scripts/preflight.sh`（只读）

```
scripts/preflight.sh --groups A,B | A | B  [--gpus 0] [--json]
```

输出（不起任何进程，不需要批准）：全部 8 张卡的 index / 显存占用 / 利用率 / compute 进程数（只列 PID、进程名、显存，不查属主）；
所选组的卡是否空闲；所选组的端口（8000–8003、8010–8013）是否空闲；`uptime`；`foreign` CPU 的 10 s 平均；repo 分区剩余空间；是否已有 `ee451_` 会话；
`git rev-parse HEAD` 与工作区是否干净；`VLLM_ARGS`。这份输出贴进 GPU 申请（§3B.2）。

#### T6 E0 标定：`scripts/run_e0.sh` 与 `tools/calibrate.py`（3.3）

E0 是单 worker 实验，每条扫描只占 1 张卡。干扰测试（G3b）通过后，E0 用两组各自的第一张卡并行：
A 组 GPU 0（端口 8001、router 8000）跑 profile、8K 扫描、512 扫描；B 组 GPU 3（端口 8011、router 8010）跑 2K 扫描、16K 扫描、8K `qcapfull`。
分配按"长度"（即扫描组）划分，同一扫描组的所有档位都在同一张卡上，档位之间的比较不受卡的差异影响。
干扰测试不通过时，全部在 GPU 0 上顺序执行（`--layout serial`）。

```
scripts/run_e0.sh --batch B2_E0 [--layout parallel|serial] [--steps kv,profile,sweep,full]
                  [--lengths-a 8192,512] [--lengths-b 2048,16384]
```

`parallel` 时 `run_e0.sh` 起两个 tmux 会话 `ee451_B2_E0_A`、`ee451_B2_E0_B`，各自顺序执行自己的步骤；状态文件格式与 `run_matrix` 相同。

**步骤 kv：KV 容量**

- 首选来源：B1 打通时 6 张卡的 `/metrics` `cache_config_info` 与启动日志（`run_one.sh` 已经写进每次运行的 `meta.json` 的 `vllm_effective`），不需要额外 GPU 时间。
  `python tools/calibrate.py kv --meta 'results/SMOKE/**/*.meta.json'` 输出每张卡的 `kv_cache_size_tokens`、`num_gpu_blocks`、`max_num_batched_tokens`，取最小值。
- 判定：6 张卡相差 ≤ 1%。参照值：L40S 上 0.92 时为 179648 token（11228 块 × 16，约 21 篇 8K+256 文档，约定 §1）；
  indus 每卡显存多约 6.7%，扣掉固定的权重和激活占用后 KV 部分约多 10%，预期约 19–20 万 token（约 23 篇 8K 文档）。落在 17–22 万之间属于预期。
  超出这个范围仍以实测为准，但要在 `PROGRESS` 里写出原因；< 15 万 token 时先查 `gpu_memory_utilization`、`max_model_len` 和卡上是否有别的显存占用，查不出原因就停下来问。
- 所有 `num_docs` 公式（`04` T10）一律用实测值，不用 L40S 的 179648。
- 回填（在笔记本上做，然后提交、推到 indus，保证 E0 扫描开始时工作区干净）：
  `python tools/calibrate.py writeback --kv <C> --targets configs/E0.yaml --apply`，只填 `calibration.kv_capacity_tokens` 和 E0 的 `num_docs = round(0.5 × C / (L + 256))`（`04` T10）。
- 只有 B1 的数据缺失时，`run_e0.sh --steps kv` 才在 GPU 0 上起一个 worker、读 `/metrics` 和日志、停掉（约 2–3 分钟）。

**步骤 profile：单 worker 并发 1/2/4/8 的 TTFT**

- 在 A 组：`lib.sh` 起一个 worker（GPU 0，端口 8001），`wait_up`，然后执行 `04` T9 给出的命令：
  `python real_ttft.py --url http://127.0.0.1:8001/v1/completions --lengths 512,2048,8192,16384 --concurrency 1,2,4,8 --modes cold,hot,mixed --q-len 256 --repeats 5 --seed 0 --out results/E0/profile_conc.csv`
  约 900 个请求、5–10 分钟。期间 `run_monitor.py` 照常运行；受干扰则整步重跑。
- 同时写 `results/E0/profile_conc.meta.json`（与 T2 的 meta 同样的环境、快照、监控字段，`valid` 由"无受干扰 + `hot` 行 `cached_tokens ≥ n − 16` 的比例 ≥ 95%"决定，16K × 并发 8 那一格可以例外但要记下）。

**步骤 sweep：q_cap 的自适应 RATE 扫描**

定义（与 `04` T10 一致）：单 worker 经过 router（`WORKERS` 只有一个地址、`POLICY=rr`），只承担自己那份 affinity 文档
（`num_docs = 0.5 × C / (L + 256)`，全部放得进显存），Zipf 0.8，每档运行约 180 s 且 ≥ 1000 个请求；
`q_cap[L]` = 该长度下 P99 TTFT ≤ `slo_ms` 的最高一档，并且所有更低的已测档也都达标（与 `06` T5 的 `j*` 同一规则）。
P99 用 `06` §3.0 的最近秩法，失败请求按 `+inf`，去掉前 10% 热身。

```
for L in 本组的长度（A：8192, 512；B：2048, 16384。8K 和 512 是最低可交付版本需要的，放在 A 组最前面）:
  for step in 1..10:                                   # 每个长度最多 10 次运行
    action = python tools/calibrate.py qcap-next --config configs/E0.yaml --length L --results results/E0 --apply
    case action:
      "run <name>": scripts/run_one.sh --config configs/E0.yaml --name <name> --policy rr --seed 0 --group <组> --batch B2_E0
                    （n_workers = 1，所以自动只用该组的第一张卡：A → GPU 0，B → GPU 3）
      "done q_cap=X bound=eq|ge|lt": break
      "ask <原因>": 停止整个 E0 批次，报告
```

`qcap-next` 的决策（纯函数，可单测）：

```
levels = E0.yaml 中 prefix_len == L、名字以 "qcap_len" 开头的配置，按 rate 升序
对每个 level 取结果：有效 → p99；无效两次 → 返回 "ask level <name> 两次无效"
阶段 1（升序）：
  若最低档 r1 不达标：在 r1/2 处追加新档（最多连续 3 次）；3 次后仍不达标 → "ask"
  否则找第一个没有结果的档 → "run"；直到出现第一个不达标档 r_f（其下最高达标档 r_p）
  若全部达标：在 1.5 × r_max 处追加新档（最多 2 次）；仍全部达标 → "done q_cap=r_max bound=ge"，并附 "ask"（预测严重偏离）
阶段 2（二分，最多 2 步）：r_m = round(sqrt(r_p × r_f), 1)，追加档并 "run"；
  达标 → r_p = r_m，否则 r_f = r_m；r_f / r_p < 1.10 时提前结束
结束：q_cap[L] = r_p，bound = eq；若任何高于 r_p 的档反而达标，加标记 non_monotonic
```

- "追加档" = 在 `configs/E0.yaml` 末尾追加一行，格式与 `04` T10 相同，名字 `qcap_len8k_rps020p5`（一位小数，`p` 代替小数点），
  `num_req = ceil50(max(1000, rate × 180))`。`06` 按 YAML 字段分组扫描，所以追加的档自动进入同一个扫描组。
  两组并行时两个 `qcap-next` 可能同时追加，所以追加操作在 `flock configs/E0.yaml.lock` 之内"读—追加一行—写临时文件—rename"。
- 为什么要自适应：`04` 的网格按现有 cost model 的"全热串行速率"猜（8K 约 23 req/s）。但热请求只需算 256 个新 token，
  vLLM 会把多个请求的 prefill 合进同一步，真实饱和点可能远高于串行估计；GPU 也不是 L40S。固定网格很可能全部达标或全部不达标。
- 停止规则保证每个长度 ≤ 10 次运行：升序最多 6 次 + 外推最多 3 次 + 二分 2 次，实际一般 5–8 次。
- 另外记录"负载拐点"（P50 达到最低档 P50 两倍的速率）作为参考，只写进 `results/E0/qcap_summary.json`，不用于回填。

**步骤 full（推荐，约 30 分钟）**：`04` T10 提到的可选第二组 `qcapfull_len8k_rpsNNN`（单 worker 承担整个 1.5 × 单卡工作集，有驱逐），
升序跑、第一档超 SLO 即停。它量化"q_cap 不唯一"，更重要的是给试点关口提供另一种 q_cap 定义下的数值：
`03` C5 指出 8K 下只有 q_cap < 约 5.7 req/s 时 P9 才可能与 P7 不同，而 affinity 定义的 q_cap 预计远高于此。

**E0 的输出文件**（回答 `06` Q5）

| 文件 | 内容 |
|---|---|
| `results/E0/<配置>/rr_seed0.{csv,jsonl,meta.json}` | 扫描运行，标准格式 |
| `results/E0/profile_conc.csv`、`.meta.json` | 并发 profile（`04` T9 的长表） |
| `results/E0/concurrency.csv` | `fit_cost_model.py eval` 产出，`06` T8 要的 `concurrency, ttft_ms, pred_ms` 三列，外加 `n, mode, rep, slot, model` |
| `results/E0/cm_eval_<模型名>.json` | 每个候选模型的 MAPE（总体、按并发度、按模式、按长度）、带符号平均误差、扫描口径 MAPE |
| `results/E0/qcap_summary.json` | 每个长度的各档 P99/P50、`q_cap`、`bound`、`non_monotonic`、负载拐点、`qcapfull` 的结果 |
| `results/E0/kv_capacity.json` | 每张卡的解析值与来源日志路径 |

**回填**（在笔记本上，CPU 即可）

```
python tools/calibrate.py writeback --e0 configs/E0.yaml --qcap results/E0/qcap_summary.json --kv results/E0/kv_capacity.json \
       --targets configs/E1.yaml,configs/E2.yaml,configs/E3.yaml,configs/E3_ctrl512.yaml,configs/E2B.yaml [--apply]
```

- 按 `04` T10 的公式重算每个配置项的 `num_docs`、`num_req`（`D_target` E1 240 s、E2/E3 330 s）、`whale_share`，填 `calibration` 块。
- 不带 `--apply` 时打印"字段 / 旧值 / 新值"对照表；带 `--apply` 时按行编辑（只改 `calibration:` 块和单行 flow 格式的配置项，保留注释），
  遇到不认识的格式就报错，不猜。
- 回填后必须通过：每个文件 `python load_gen.py plan --config <f> --all`（`04` B6）；`python tools/check_kb.py configs/E2.yaml --replay --seeds 0,1,2`；
  `python tools/check_kb.py configs/E3.yaml --replay --seeds 0 --compare-p9 --allow '*_r0.25' '*_r0.5'`（低两档不可能触发复制，`03` Q11、`04` 5.1-3）。

#### T7 cost model 的复核与重新拟合：`tools/fit_cost_model.py`（3.4）

**命令行**

```
python tools/fit_cost_model.py eval --profile results/E0/profile_conc.csv --model configs/cost_model_v0.yaml
                                    [--sweep results/E0] --out results/E0/cm_eval_v0.json [--concurrency-csv results/E0/concurrency.csv]
python tools/fit_cost_model.py fit  --profile results/E0/profile_conc.csv --form piecewise_max_v1|piecewise_max_conc_v1
                                    [--base configs/cost_model_v0.yaml] [--free all|conc] --train-reps 0,1,2 --test-reps 3,4
                                    --out configs/cost_model_v1.yaml
```

**预测口径**（`04` T9 的建议，`02` T3 的 `conc` 定义）：一个突发里 k 个请求按 `slot` 顺序视为依次进入同一 worker 的队列，
第 j 个（0 起）的 `conc = j`；预测完成时刻 = Σ_{i ≤ j} `prefill_ms(n_i, c_i, conc=i)`，`c_i` 用实测 `cached_tokens`；
把预测值和实测 TTFT 各自升序排列后配对，求 `|pred − meas| / meas`。

- 决策用的数 `M` = 并发度 2、4、8 的全部模式与长度合并后的 MAPE。并发度 1 的结果单列（那是步骤 0.4 的复核）。
- "系统性偏差" = 带符号平均误差的绝对值 > 15%，且在 2/4/8 三个并发度上同号。
- 扫描口径（辅助）：E0 扫描中 `rate ≤ q_cap` 的各档，router 日志里 `est[worker]` 与实测 TTFT 的 MAPE（与 E4 同口径）。写进 E0 表第 5 行时格式为 "profile / 扫描"。

**两种公式**（新 `form` 需要在 `cost_model.FORMS` 里注册，`02` T3 D8 已经留好接口）

| `form` | 公式 | 何时用 |
|---|---|---|
| `piecewise_max_v1` | 与 v0 同形，5 个系数在 indus 的并发度 1 数据上重拟合（`scipy.optimize.least_squares`，相对残差） | 步骤 0.4 不通过（indus 与 L40S 在单请求下就差 > 5%） |
| `piecewise_max_conc_v1` | `base(n, c) × (1 + a · conc)`；`--free conc` 只拟合 `a`（`base` 用 `--base` 的系数），`--free all` 6 个系数一起拟合 | 并发下误差中等或大 |

`a` 拟合的是"排队模型已经算过前面请求的 prefill 之后，剩下的残差"，即 continuous batching 下同批请求互相拖慢的部分，
不会与 router 的 `pending_ms` 重复计算（`02` Q7）。生成的 YAML 的 `fit:` 块记录：数据文件 sha256、行数、训练/测试 rep、
训练与测试 MAPE、`gpu: RTX 6000 Ada`、`vllm: 0.31.0`。`configs/cost_model_v0.yaml` 永远不改（约定规则 5）。

**决策树**（按顺序判断）

```
步骤 0.4 不通过（01 的结论）:
    fit --form piecewise_max_v1 → cost_model_v1.yaml（indus 基线）；用 v1 重新 eval 得 M
    主模型 = v1；v0 保留并作为"L40S 模型在 indus 上的误差"写进 E4
    若 v1 的 M ≥ 15%：再 fit --form piecewise_max_conc_v1 --base cost_model_v1.yaml → cost_model_v2.yaml，按下面同样的规则选主模型
步骤 0.4 通过:
    M < 15% 且无系统性偏差        → 保持 v0（所有 YAML 的 cost_model 不变）
    15% ≤ M ≤ 40% 且无系统性偏差  → fit --form piecewise_max_conc_v1 --free conc → v1；主矩阵仍用 v0；
                                     追加变体实验 E1_cmv1（P6，4 档，seed 0）、E3_cmv1（P6、P9，0.75 与 1.0 两档，seed 0）"新旧两版都报告"
    M > 40% 或有系统性偏差         → fit --form piecewise_max_conc_v1 --free all → v1；所有主 YAML 的 cost_model 改为 v1（所有策略同一个模型，公平）；
                                     追加变体实验 E1_cmv0（P6，4 档，seed 0）作为"旧模型失效"写进 E4
profile 口径与扫描口径落在不同档（例如一个 < 15%，另一个 > 40%）→ 停下来问
```

**`COST_MODEL` 是切换的唯一通道**：router 只认 `COST_MODEL` 环境变量（`02` T3）；`run_one.sh` 按"`--cost-model` > YAML 的 `cost_model`"解析后显式设置它（T2）。
变体实验用单独的 YAML（`configs/E1_cmv1.yaml` 等，`experiment` 字段即目录名，`cost_model` 指向新文件，`policies` 只列需要的策略），
这样结果落在 `results/E1_cmv1/...`，不与主矩阵混在一起，`06` 不用改就能分析。变体 YAML 是 E1/E3 的复制品，只改这三个字段，由 `calibrate.py writeback` 同步配置项。

#### T8 `configs/smoke.yaml` 与 `configs/policy_params.yaml`

```yaml
# configs/smoke.yaml —— 只用于打通（G3），数字不进任何报告
experiment: SMOKE
model: Qwen/Qwen3-8B
n_workers: 3
slo_ms: 2000
warmup_frac: 0.10
q_len: 256
control_period_s: 30
cost_model: configs/cost_model_v0.yaml
configs:
  - {name: smoke_8k_rps2,  num_docs: 30, prefix_len: 8192, zipf_s: 0.8, whale_share: 0.0, rate: 2, rate_unit: rps, num_req: 400}
  - {name: smoke_8k_whale, num_docs: 30, prefix_len: 8192, zipf_s: 1.2, whale_share: 0.6, rate: 3, rate_unit: rps, num_req: 600}
policies: [rr, cache, cacheroute]
seeds: [0]
calibration:
  kv_capacity_tokens: null
  q_cap: {512: 2.0, 2048: 2.0, 8192: 2.0, 16384: 2.0}   # 假设值，只为让 P7 能在冒烟里触发复制
```

```yaml
# configs/policy_params.yaml —— 每个策略的固定参数；改动即改变 result_code_hash
sglang: {}
sglang_tuned: {abs: null}      # G5 按 02 Q5 的规则定死后填入，之后不再改
dynamo: {}
cacheroute: {}
cacheroute_affinity: {}
ours_replicate: {}
```

`sglang_tuned.abs` 为 `null` 时 `run_one.sh` 拒绝运行该策略（退出码 2），防止在阈值定下来之前跑出数据。

#### T8b 干扰测试：`configs/interference.yaml` 与 `scripts/run_interference.sh`（并行两组的前置关口 G3b）

问题：两组同时跑时，CPU、内存带宽、PCIe 的争用会不会改变 TTFT？判据（约定 §6a）：同一配置"单独跑"与"两组同时跑"的 P99 差异，
必须落在该配置两次单独重跑的正常波动之内。

**配置**（7 个内容完全相同、只有名字不同的配置项；同一 seed 下 `workload_sha256` 相同，因为 `04` T3 的哈希不含配置名）

```yaml
experiment: ITF
model: Qwen/Qwen3-8B
n_workers: 3
slo_ms: 2000
warmup_frac: 0.10
q_len: 256
control_period_s: 30
cost_model: configs/cost_model_v0.yaml
# num_docs = round(1.5 × C / 8448)，C 取 B1 打通时测得的 KV 容量（预计 34–36）；rate 6 rps × 400 s = 2400 个请求
configs:
  - {name: itf_A_alone1, num_docs: 35, prefix_len: 8192, zipf_s: 0.8, whale_share: 0.0, rate: 6, rate_unit: rps, num_req: 2400}
  - {name: itf_A_alone2, ...同上}
  - {name: itf_B_alone1, ...同上}
  - {name: itf_A_par1,   ...同上}
  - {name: itf_B_par1,   ...同上}
  - {name: itf_A_par2,   ...同上}
  - {name: itf_B_par2,   ...同上}
policies: [rr]
seeds: [0]
calibration: {kv_capacity_tokens: <B1 实测>, q_cap: {512: null, 2048: null, 8192: null, 16384: null}}
```

- 为什么用这个配置：E1 形状（8K、Zipf 0.8、工作集 1.5 × 单卡）；`rr` 的路由不依赖状态，两次运行之间的差异只来自时序；
  按 L40S 的 cost model 粗算，每个 worker 约 2 req/s、约 25% 未命中，利用率约 0.4，P99 由"排在冷请求后面"决定，对变慢敏感；
  2400 个请求让单次 P99 的抽样误差约 ±10%（`04` T11 的表）。它在 E0 之前就能跑，所以 E0 也能享受并行。
- 如果 `itf_A_alone1` 无效（过载、失败率超标）或 P99 > 2 × SLO：把 `rate` 减半（7 项一起改，名字不变），重新开始，只允许一次。

**顺序**（`scripts/run_interference.sh --batch B1_smoke`，在一个 tmux 会话里驱动；共 7 次运行、5 个时段，每个时段约 8.7 分钟，合计约 45 分钟）

| 时段 | A 组（GPU 0–2） | B 组（GPU 3–5） |
|---|---|---|
| 1 | `itf_A_alone1` | 空闲 |
| 2 | 空闲 | `itf_B_alone1` |
| 3 | `itf_A_alone2` | 空闲 |
| 4 | `itf_A_par1` | `itf_B_par1` |
| 5 | `itf_A_par2` | `itf_B_par2` |

时段 4、5 用 `run_one.sh --start-barrier logs/itf/barrier_<时段>`：两边 router 就绪后各写一个 `ready.<组>` 文件，
都就绪（最多等 300 s）后同时启动 load_gen，保证两个负载阶段完全重叠。`meta.json` 记录 barrier 的等待时间和对方负载阶段的起止时刻。

**判定**（`python tools/calibrate.py itf --results results/ITF`，P99 用 `06` 的最近秩法）

```
s   = |P99(A_alone1) − P99(A_alone2)| / mean(两者)          # 该配置的正常重跑波动
tol = max(s, 0.05)                                          # 只有一对样本，s 可能偶然很小，设 5% 下限
若 s > 0.15：结论不可靠 → 追加 itf_A_alone3（再一个时段），s 取三者两两相对差的最大值；仍 > 0.15 → 停下来问
d_A = |mean(P99(A_par1), P99(A_par2)) − mean(P99(A_alone1), P99(A_alone2))| / mean(A_alone)
d_B = |mean(P99(B_par1), P99(B_par2)) − P99(B_alone1)| / P99(B_alone1)
g   = |mean(A_alone) − P99(B_alone1)| / mean(A_alone)         # 两组本身的差异（不是并行的影响）
并行通过 ⇔ d_A ≤ tol 且 d_B ≤ tol，且 7 次运行全部有效、没有受干扰、late_frac = 0、workload_sha256 全部相同
```

- 通过 → 后续批次默认 `--groups A,B`。
- `d_A` 或 `d_B` 超过 `tol` → 退回单组（只用 A 组，GPU 0–2），按 T9 的单组时间重新排期，并在 PROGRESS 和下一次 GPU 申请里说明。
- `g > tol`（两组的卡/拓扑本身有系统差异）不阻止并行——分配规则已经保证同一配置的策略都在同一组——但会影响"跨配置"的比较
  （例如 E1 的 RATE 扫描曲线、E2 的 Δ 随长度变化）。此时分配粒度从"配置"改为"扫描组"：同一扫描组（同一实验里只有 `rate` 不同的配置）整体归一个组
  （`run_matrix --claim-unit sweep`），代价是两组负载不够均衡。
- P50 的同样比较一并报告，不作为判据。

#### T9 资源预算（3.5）

**单次运行时长**：`T_over` 按 2 分钟（B1 实测后替换）；负载阶段按 `04` T11：E0 扫描约 180 s（单卡启动更快，`T_over` 约 1–1.5 分钟）、E1 240 s、E2/E3 330 s。
q_cap 偏小时低负载档会被"≥ 1000 个请求"拉长（8K 的 q_cap = 2 req/s 时 E1 的 0.25 档约 11 分钟）。

两组并行时的墙钟不是简单除以 2：工作以"单元"（一个配置的全部策略）为粒度分给两组，单元长度 15–45 分钟，最后会有不满一个单元的空转；
批次之间还有关口（试点、E2 分支）必须等人。下表的"两组墙钟"按单元做了排布估算，"单组墙钟"是干扰测试不通过时的退路。

| 批次 | 内容 | 运行次数 | 卡 | 两组墙钟 | 单组墙钟 |
|---|---|---|---|---|---|
| B0 | 阶段 0 检查（`01`：启动、0.4 profile、0.5 官方工具对比） | — | 以 `01` 为准 | 约 1 h | 约 1 h |
| B1 | 打通（两组各跑一个 SMOKE 配置 + 重复 + 中断测试）+ 干扰测试（T8b，7 次、5 个时段） | 8 + 7 | 0–5 | 约 1.25 h | — |
| B2 | E0：profile + 4 个长度的扫描 + 8K `qcapfull`（A：GPU 0；B：GPU 3） | 约 26–34 | 0、3 | 约 1.6–2 h | 约 3–3.5 h（GPU 0） |
| B3 | 试点（G5），其中 7 次直接复用为 E1/E2 的 seed 0 | 8 | 0–5 | 约 0.5 h | 约 1 h |
| B4 | E1 seed 0（扣除试点已跑的 2 次；4 个单元，每个 30–45 分钟） | 26 | 0–5 | 约 1.4 h（q_cap 偏小时至多约 2 h） | 约 2.6–4 h |
| B5 | E2 seed 0（扣除试点已跑的 5 次） | 7（实际按单元 8） | 0–5 | 约 0.5 h | 约 0.9 h |
| B6 | E3 seed 0 + 对照组 seed 0（4 个 30 分钟单元 + 2 个 15 分钟单元） | 16 + 4 | 0–5 | 约 1.3 h | 约 2.5 h |
| **单 seed 一轮合计（默认交付）** | B0–B6 | 约 105 | | **约 7.5–8.5 h** | 约 12–14 h |
| B7 | seed 1、2，按优先级分 4 个子批次（G8，可选） | 120 | 0–5 | 约 7 h | 约 13.6 h |
| B8 | 可选/分支追加（见下） | — | 视情况 | 1–4 h | 2–8 h |

分支追加（单组时间）：E2 分支 B 的 `E2B`（8 次/seed，约 1 h/seed）；E2 分支 C 的加 seed 与加倍请求（只做 8K 和 512、s = 1.2：2 × 2 × 5 = 20 次 × 约 13 分钟 ≈ 4.3 h）；
E3 分支 C 的保守版本 θ = 0.5（2 档 × 1 seed = 2 次，约 15 分钟；补 seed 时 × 3）；cost model 变体（4–8 次，约 0.5–1 h）；§5-Q1 的 reset 验证约 45 分钟。两组并行时大约减半。

- 没有排队时间。默认两组并行（6 张卡，约定 §6a），干扰测试不通过时退回单组（3 张卡）。
- 默认交付是每个配置 1 个 seed（约定 §6a）；补 seed 是 B7，视时间进行。
- 这与原计划"11–12 个节点小时"的差异来自 `04` T11 的结论（每次 6–7.5 分钟而不是 4 分钟），这里不重复论证；两组并行把它抵消了大半。
- 时间线（假设代码在 11 月 20 日周五上午就绪）：周五 B1（含干扰测试）+ B2 + B3（约 3.5–4 h），试点报告；周五晚 B4（E1 seed 0，与团队讨论负载同时进行）；
  周六 B5 → E2 分支判定（停下来问）→ B6；周六晚到周日按优先级跑 B7；周一出最终分析，周二汇报。
  周日前完成 E0、E1、E2（原计划要求）只需要 B1–B5，两组并行约 5.5 h GPU 墙钟，余量主要取决于 owner 在批次边界上是否在线。

---

### 3B 执行 runbook（对应执行顺序表 1–9）

#### 3B.1 执行 agent 在哪里运行

**推荐：agent 在 owner 的笔记本上，通过 SSH 驱动 indus；长任务在 indus 的命名 tmux 会话里运行。**

| 需要什么 | 说明 |
|---|---|
| USC VPN 已连接，`ssh indus` 免交互可用 | 建议 owner 在 `~/.ssh/config` 的 `Host indus` 里加 `ControlMaster auto`、`ControlPath ~/.ssh/cm-%r@%h:%p`、`ControlPersist 30m`、`ServerAliveInterval 30`、`ServerAliveCountMax 4`（owner 自己改，agent 不改） |
| 代码传输：indus 上的裸仓库 `~/ee451/router.git` 与工作副本 `~/ee451/router` | 一次性设置（`01` 或本 runbook 的 G2 里做）：笔记本 repo 加远端 `indus` → `indus:ee451/router.git`。每批开始前 `git push indus HEAD:refs/heads/run`，indus 上 `git -C ~/ee451/router fetch -q && git -C ~/ee451/router checkout -q --detach <sha>`，再核对两边 `git rev-parse HEAD` 相同。这不涉及共享的 GitHub 远端 |
| 结果回传 | `rsync -a --exclude '_attempts/' indus:ee451/router/results/<EXP>/ results/<EXP>/`；日志 `rsync -a indus:ee451/router/logs/ ~/ee451_archive/logs/`（不进 git） |
| 轮询 | 每 15–30 分钟 `ssh indus 'cd ~/ee451/router && scripts/run_matrix.sh status --batch <batch> --json'`（两组的合并视图）。VPN 掉线不影响 indus 上的运行，重连后继续轮询即可。笔记本需要保持唤醒才能轮询，但运行本身不依赖它 |
| 分析 | 在笔记本上跑 `analysis/analyze.py`（需要笔记本 venv 装齐 numpy/scipy/pandas/matplotlib/pyyaml）。**不在 indus 上跑 bootstrap 等重计算**，避免与正在进行的运行争 CPU；`run_one.sh` 内置的单次 `check-run` 很轻，且发生在 worker 停止之后 |

**备选：agent 直接运行在 indus 上。**

| 需要什么 | 说明 |
|---|---|
| owner 同意在共享机器上安装并运行 Claude Code（用户目录内安装 Node 与 CLI） | 这是在别人也在用的机器上新增长期进程，需要 owner 明确同意 |
| indus 能访问 Anthropic API；登录/凭据由 owner 本人完成 | agent 不处理凭据 |
| agent 运行在它自己的 tmux 会话（如 `ee451_agent`）里；owner 通过 `ssh indus` + `tmux attach -t ee451_agent` 或远程控制与它对话 | GPU 申请仍然在聊天里向 owner 提出，规则完全相同 |
| 建议 owner 在该 agent 的权限设置里禁止 `pkill`、`killall`、`sudo`、`nvidia-smi -r`/`--gpu-reset`、对非 `ee451_` 会话的 `tmux` 写操作 | 降低误伤别人进程的风险 |
| git：工作副本直接在 indus；提交在 indus 本地分支上，笔记本按需 `git fetch indus` 拉回 | 推送共享远端仍需团队同意 |

优点是不依赖 VPN；缺点是在共享机器上多了一个常驻的、能执行命令的进程。除非 VPN 很不稳定，否则用推荐方案。

#### 3B.2 GPU 批次与申请模板

**规则**（硬性规则 1–4 的执行方式）

1. 每个批次开始前：`scripts/preflight.sh --groups A,B`（E0 用 `--gpus 0,3`）→ 把下面的申请发给 owner → **停下来等回复**。没有明确同意不执行任何会起 GPU 进程的命令。
   两组并行时一次申请覆盖 6 张卡（GPU 0–5）；干扰测试不通过退回单组后只申请 GPU 0–2。
2. 同意只覆盖申请里写明的批次范围（内容、卡、时长）。超时 25% 会被脚本在运行边界上停住（T3），需要重新申请延长。
3. owner 可以一次批准多个连续批次（例如"B4 和 B5 连着跑"），前提是申请里把它们写成一个批次、范围写清楚。一次同意不能沿用到申请范围以外。
4. 批准后、启动前脚本还会再查一次 `nvidia-smi`；目标卡上有别人的进程 → 停下来报告，不换卡。
   只有一组的卡被占时，另一组也先不启动，一并报告，由 owner 决定"只用空闲的那一组跑"还是等待（这改变了申请范围，需要新的同意）。
5. 同意后写 `logs/approvals/<batch>.json`（T3），并在 `docs/PROGRESS.md` 记下 owner 的回复与时间。

**申请模板**（每批照填）

```
【indus GPU 使用申请 · <批次名>】
要跑什么：<一句话>。共 <N> 次运行，清单：logs/matrix/<batch>/plan.txt（scripts/run_matrix.sh plan 的输出）
用哪几张卡：GPU 0–5，分两组（A：0–2，B：3–5）。刚查过（scripts/preflight.sh）：这 6 张卡上没有任何进程，显存 <x> MiB；
          其他卡（6、7）：<一行摘要>；机器负载 <loadavg>
大约多久：约 <h> 小时墙钟（两组并行，<N> 次 × 每次 <m> 分钟），预计 <时刻> 前结束；超过 <1.25h> 小时会自动在一次运行结束后停下
资源形态：tmux 会话 ee451_<batch>_A、ee451_<batch>_B，只有我们自己的进程；端口 8000–8003、8010–8013，只绑 127.0.0.1；CPU 约 12–16 核
怎么停：scripts/run_matrix.sh stop --batch <batch>（当前运行结束后停）；加 --now 立即停并清理；加 --group B 只停一组
请回复"同意 <批次名>"，或告诉我限制（只能用哪些卡、几点前结束）。
```

**批次清单**

| 批次 | 关口 | 内容 | 卡 | 两组墙钟 |
|---|---|---|---|---|
| B0 | G2 | 阶段 0 检查（内容见 `01`） | 以 `01` 为准 | 约 1 h |
| B1 | G3、G3b | 打通（两组各一个 SMOKE 配置 + 重复 + 中断测试）+ 干扰测试 | 0–5 | 约 1.25 h |
| B2 | G4 | E0：profile、扫描、`qcapfull` | 0、3（单组退路：0） | 约 1.6–2 h（单卡 3–3.5 h） |
| B3 | G5 | 试点 8 次运行 | 0–5 | 约 0.5 h |
| B4 | G6 | E1 seed 0 | 0–5 | 约 1.4–2 h |
| B5 | G6 | E2 seed 0 | 0–5 | 约 0.5 h |
| B6 | G7 | E3 seed 0（版本由 E2 分支决定）+ 对照组 | 0–5 | 约 1.3 h |
| B7a–d | G8 | 补 seed（可选）：a = E2 的 8K 与 512（8 次）；b = E1 的 0.75 档（14 次）；c = E2 其余与 E3 的 0.75/1.0 档；d = 其余 | 0–5 | 共约 7 h |
| B8 | G8 | 可选：分支追加、§5-Q1 的 reset 验证、trace 回放 | 视情况 | 视情况 |

单组退路下，卡改为 0–2，时长取 T9 表的"单组墙钟"列。

#### 3B.3 `docs/PROGRESS.md` 的记录格式

每个关口（通过或不通过）追加一节：

```
## 2026-11-20 14:05 G4 E0 标定 —— 通过（修复次数 0/2）
- 代码 commit：<sha>；批次：B2_E0；GPU：0（A 组）、3（B 组）；批准：owner 11-20 10:12 回复"同意 B2_E0"，范围 2 h
- 运行：计划 31（A 17 / B 14），有效 30，无效 1（http_5xx，已重跑），受干扰 0；墙钟 1.8 h；T_over 中位数 <x> s
- 关键数字：KV 容量 <C> token；q_cap = {512: …, 2048: …, 8192: …, 16384: …}（bound 均为 eq）；qcapfull(8K) = …；
  cost model：M(v0) = …%，带符号误差 …%，扫描口径 …% → 路径 <保持 v0 / 加并发项 / 全量重拟合>
- 数据：results/E0/…；分析：results/analysis/E0/、results/tables/E0.md；日志：indus:~/ee451/router/logs/runs/E0/…
- 标记 / 偏离：<无 / 列出>
- 下一步：<…>
```

"修复次数"按关口累计：同一关口第二次修复后仍不通过 → 停下来问（约定 §6.7）。

#### 3B.4 关口

每个关口的固定结构：**前置 → 命令 → 验收 → 记录 → 失败处理**。下文 `I$` 表示在 indus 上执行（笔记本方案下即 `ssh indus 'cd ~/ee451/router && …'`），`L$` 表示在笔记本上执行。

---

**G1 本地代码就绪（执行顺序表 1、2a、2b；不用 GPU）**

- 命令：
  ```
  L$ venv/bin/python -m pytest -q                                   # 02、03、04、06 的全部测试
  L$ python tools/check_kb.py configs/E2.yaml                       # 相对模式，E0 前即可跑（03 任务 F）
  L$ bash scripts/tests/run_local.sh                                # 本文 §4.1 的 L1–L15（fake 后端）
  ```
- 验收：三条全部退出码 0。
- 记录：新建 `docs/PROGRESS.md`，写入 G1 一节（commit、测试数量）。
- 失败：修代码重试；同一失败第二次修复后仍在 → 停下来问。

**G2 indus 环境验证（执行顺序表 3；批次 B0）**

- 前置：G1 通过；完成 3B.1 的代码传输设置。
- 命令：`01` 规定的步骤 0.2–0.5；外加两条只读检查：`I$ vllm serve --help | grep -c enable-prompt-tokens-details`、`I$ nvidia-smi topo -m > env/topology.txt`（若 `01` 未做）。
- 验收（来自 `01` 与原计划）：worker 的 `/health` 成功；`/metrics` 的 `cache_config_info` 显示 `gpu_memory_utilization = 0.92`、
  模型 snapshot 为 `b968826d…`；0.4 偏差 ≤ 5%（不通过不阻塞，记下来走 T7 的"0.4 不通过"路径）；0.5 偏差 ≤ 10%。
- 记录：0.4 的偏差数字、是否有 `--enable-prompt-tokens-details`、默认的 `max_num_batched_tokens` 实际值、`scripts/env.sh` 的最终取值（提交它）。
- 失败：按 `01` 处理；硬性规则 4 的情况（卡被占）→ 停下来报告。

**G3 单次运行打通（执行顺序表 4；批次 B1）**

- 前置：G2 通过；`scripts/env.sh` 已提交并同步到 indus。
- 命令：
  ```
  I$ scripts/preflight.sh --groups A,B                       # → 申请 B1（GPU 0–5，含 G3b 的干扰测试），等同意，写批准文件
  I$ scripts/run_matrix.sh start --batch B1_smoke --groups A,B --configs configs/smoke.yaml
                                                              # 6 次：2 配置 × 3 策略，两组各认领一个配置（matrix 对 SMOKE 放行未标定）
  I$ scripts/run_one.sh --config configs/smoke.yaml --name smoke_8k_rps2 --policy cache --seed 0 --group <认领它的组> --batch B1_smoke --force --allow-uncalibrated
                                                              # 重复一次：检验重启后不可能命中、序列哈希相同
  I$ timeout -s TERM 120 scripts/run_one.sh --config configs/smoke.yaml --name smoke_8k_rps2 --policy rr --seed 0 --group <同上> --batch B1_smoke --force --allow-uncalibrated
                                                              # 中断测试：负载阶段收到 SIGTERM
  L$ rsync 回 results/SMOKE 与 logs；python analysis/analyze.py experiment --config configs/smoke.yaml --rr-check warn
  ```
  （冒烟配置短，单次约 5 分钟；两组并行时这部分约 30 分钟。这一步两组并行只为打通 B 组，SMOKE 的数字不用于任何比较，所以不需要等干扰测试。）
- 验收（§4.2 的 I1–I8）：所有非中断运行 `valid = true`；`cached_all_zero` 为假；`n_token_mismatch = 0`；`impossible_hit = 0`（尤其是重复那次）；
  两次 `cache` 运行的 `workload_sha256` 相同；中断测试退出码 30 且之后 `nvidia-smi` 上没有我们的进程、该组三张卡显存回到基线；
  `smoke_8k_whale` 的 `cacheroute` 运行里有 `control` 行且出现 k = 2；6 张卡的 KV 容量相差 ≤ 1%；`max_num_batched_tokens` 在 6 张卡上相同；
  每个 `meta.json` 的 `group`、`gpus`、`ports` 与所在组一致；`monitor.csv` 每 5 s 一行，另一组的进程被计为 `sibling` 而不是外来。
- 记录：`T_over` 中位数（单组重启 / 两组同时重启，替换 T9 的 2 分钟，重算预算）、每卡 KV 容量（下一步回填 E0 与 `interference.yaml` 用）、
  `max_num_batched_tokens` 实际值、空闲时 `foreign_cores` 基线（校准 T4 阈值）、是否需要 `--enable-prompt-tokens-details`。
- 失败：
  - `cached_all_zero` → 给 `VLLM_ARGS` 加 `--enable-prompt-tokens-details`（若 0.31 已无此参数，查 0.31 的 usage 字段名），提交后只重跑 `cache` 一次。
  - `impossible_hit > 0` → 说明 worker 没有真正重启或有残留进程：查 `pids.tsv` 与 `stop_group`，修复后重跑；这是正确性问题，不能放行。
  - 中断后显存未释放 → 查 EngineCore 是否在我们的进程组里（`spawn` 的 setsid 检查），修复；在修好之前不进入 E0。
  - 只有 B 组出问题（例如 KV 容量与 A 组不同、启动失败）→ 先查原因；查不出且修复两次不成 → 停下来问是否只用 A 组。

**G3b 干扰测试：决定是否两组并行（新增；仍在批次 B1 内）**

- 前置：G3 通过。`run_interference.sh` 开始时自己在 indus 上执行
  `tools/calibrate.py writeback --kv-from 'results/SMOKE/**/*.meta.json' --targets configs/interference.yaml --apply`，
  把 B1 测得的 KV 容量和 `num_docs` 填进去（不用等笔记本提交；这个文件与 `configs/E0.yaml` 一样属于工作区检查的例外，见 T3），结束后随结果一起回传、提交。
- 命令：
  ```
  I$ tmux new-session -d -s ee451_B1_itf "scripts/run_interference.sh --batch B1_smoke"     # 7 次运行、5 个时段，约 45 分钟（T8b）
  L$ rsync 回 results/ITF；python tools/calibrate.py itf --results results/ITF > results/ITF/itf_verdict.json
  ```
- 验收：`itf_verdict.json` 给出 `parallel: true|false`、`s`、`tol`、`d_A`、`d_B`、`g` 与 7 个 P99（T8b 的判定规则）。
- 记录：上述全部数字；结论（两组并行 / 退回单组）；若 `g > tol`，记下"分配粒度改为扫描组"。
- 失败：`parallel: false` 不是关口失败，而是决定走单组：之后所有批次用 `--groups A`，申请只覆盖 GPU 0–2，T9 用单组列。
  测试本身无效（运行无效、受干扰、`s > 0.15` 两次）→ 修复/重跑一次；第二次仍无效 → 停下来问。

**G4 E0 标定（执行顺序表 5；批次 B2）**

- 前置：G3、G3b 通过；笔记本上 `calibrate.py writeback --kv <C> --targets configs/E0.yaml --apply` 并提交、同步。
- 命令：
  ```
  I$ scripts/preflight.sh --gpus 0,3                          # → 申请 B2（GPU 0 与 3；单组退路时只用 GPU 0），等同意
  I$ scripts/run_e0.sh --batch B2_E0 --layout parallel --steps profile,sweep,full      # 自己起 ee451_B2_E0_A / _B 两个会话
     （单组退路：--layout serial；run_e0.sh 自己检查批准文件、写 logs/matrix/B2_E0/<组>/status.json，与 run_matrix 同格式）
  L$ rsync 回 results/E0 与 configs/E0.yaml（追加了档位）
  L$ python tools/fit_cost_model.py eval --profile results/E0/profile_conc.csv --model configs/cost_model_v0.yaml --sweep results/E0 \
         --out results/E0/cm_eval_v0.json --concurrency-csv results/E0/concurrency.csv
  L$ 按 T7 的决策树执行 fit（如需要）并 eval 新模型
  L$ python tools/calibrate.py writeback --e0 configs/E0.yaml --qcap results/E0/qcap_summary.json --kv results/E0/kv_capacity.json --targets ... --apply
  L$ for f in configs/E{1,2,3}.yaml configs/E3_ctrl512.yaml configs/E2B.yaml; do python load_gen.py plan --config $f --all || break; done
  L$ python tools/check_kb.py configs/E2.yaml --replay --seeds 0,1,2
  L$ python tools/check_kb.py configs/E3.yaml --replay --seeds 0 --compare-p9 --allow '*_r0.25' '*_r0.5' --json results/E0/check_kb_E3.json
  L$ python analysis/analyze.py experiment --config configs/E0.yaml
  L$ 提交（见 3B.6）
  ```
- 验收：四个长度都有 `q_cap` 且 `bound = eq`（`ge`/`lt` 或 `non_monotonic` 要在 PROGRESS 里说明）；`plan --all` 全部通过且无 PLACEHOLDER；
  E2 的 `check_kb` 退出码 0；E3 的 `check_kb`（带 allow）退出码 0；E0 表五行齐全；cost model 路径已定，相应 YAML 已改并提交。
- 记录：G4 一节，外加 `check_kb --compare-p9` 报告的"P9 与 P7 不同的决策数"（`03` 验收要求）。
- **E0 的 if/then 规则**（来自原计划 E0 预案表）

  | 情况 | 判断 | 动作 |
  |---|---|---|
  | 容量在预期内 | 17–22 万 token（L40S 为 179648，indus 预期多约 10%），6 卡一致 | 按实测回填 `num_docs`（不用 L40S 的值） |
  | 容量偏离 | 超出范围但原因清楚 | 照样按实测回填，记原因；原因不清楚且 < 10 万 → 停下来问 |
  | q_cap 不唯一 | 必然（affinity 定义下热请求为主） | 主值用 affinity 定义（与 `04` 一致），`qcapfull` 作为第二定义一并报告；报告里写明定义 |
  | MAPE < 15% | T7 | 保持 v0 |
  | 15–40% | T7 | 加并发项，主矩阵 v0，追加 `_cmv1` 变体 |
  | > 40% 或系统性偏差 | T7 | 全量重拟合，主矩阵 v1，追加 `E1_cmv0` |
  | 两种口径落在不同档 | T7 | 停下来问 |
  | 某组的卡被占 / 只剩 2 张卡可用 | 预检退出码 11 | 停下来报告（硬性规则 4）。owner 决定：等待；只用空闲的那一组（单组墙钟）；换用其他空闲卡（需要新的同意和新的组定义）；或 R = 2（`04` 5.1-9：巨鲸份额要提到 0.9，实验性质改变，需团队同意） |
  | 完全拿不到 GPU | 长时间被占 | 停下来问。离散事件模拟器是原计划的退路，但数字必须明确标为模拟，且不能进入约定 §6.1 意义上的报告结论 |
  | 某长度扫描 `ask` | `qcap-next` 返回 ask | 停下来报告该长度的各档数据 |

- 失败：任何一步不通过 → 修复后只重做该步；第二次修复后仍不通过 → 停下来问。

**G5 试点关口（新增；批次 B3；结束后必须停下来交团队决定）**

目的：在花掉 E2/E3 的预算之前，用真实数据检查已知风险。试点运行全部使用回填后的正式配置，所以 8 次中有 7 次就是 E1/E2 的 seed 0 结果，后续批次会自动跳过它们。

- 命令：
  ```
  I$ scripts/preflight.sh --groups A,B                       # → 申请 B3（GPU 0–5），等同意
  I$ scripts/run_matrix.sh start --batch B3_pilot --groups A,B --configs configs/E1.yaml,configs/E2.yaml --seeds 0 \
         --only-configs 'len8k_s0.8_r0.75,len8k_s1.2_*,len512_s1.2_*' --policies rr,ll,cacheroute,cacheroute_affinity --require-check-kb
       （matrix 取"YAML 的策略列表"与 --policies 的交集，所以是三个单元：E1 0.75 档的 rr、ll；E2 8K s1.2 的 P7、P8；E2 512 s1.2 的 P7、P8。
        两组按配置认领：例如 A 拿 E1 0.75 和 E2 512，B 拿 E2 8K）
  I$ （上面结束后，同一批准内，在认领 E2 8K 配置的那一组 G）
     scripts/run_one.sh --config configs/E2.yaml --name len8k_s1.2_w0.6_r0.75 --policy ours_replicate --seed 0 --group G --batch B3_pilot
     scripts/run_one.sh --config configs/E2.yaml --name len8k_s1.2_w0.6_r0.75 --policy cacheroute --seed 0 --group G --batch B3_pilot --force
       （第二条是重复一次，得到同一组合的重跑差异；第一次的结果保留在 _attempts，试点分析两次都用）
  L$ rsync；python analysis/analyze.py experiment --config configs/E1.yaml --rr-check warn；同样分析 E2
  ```
  注：`ours_replicate` 不在 E2 的正式策略列表里（`04` T10），这次运行写到 `results/E2/` 下不会被 E2 的表使用，只供试点检查 R-a；
  它与 P7/P8 在同一组运行，符合分配规则。`ll`、`rr` 等 E1 0.75 档的其余 5 个策略随后在 B4 中由同一组补齐（认领是粘性的）。
- 检查项（全部写进试点报告，阈值是"需要提请团队注意"的线，不是硬失败）：

  | # | 风险（来源） | 怎么量 | 提请注意的条件 |
  |---|---|---|---|
  | R-a | P9 ≡ P7（`03` Q1） | `check_kb --compare-p9` 的不同决策数；真机 P9 运行 `control.decisions` 里 `accept = false` 的条数；E0 的 8K q_cap 与 λ*(8K) ≈ 5.65 req/s 比较 | 不同决策数为 0，或 q_cap(8K) > λ* |
  | R-b | bootstrap 预热副本（`03` Q7） | P7 运行中 `added` 里 `kind = replica` 的每一项，在 CSV 中找该 key 在该 worker 上的第一个请求，看 `cached_tokens` | ≥ 80% 的新副本第一次请求就已命中（`c ≥ 0.5 L`） |
  | R-c | 冷启动代价在指标里看不见（`04` 5.1-2） | warm-up 之后 P7 与 P8 的 `cold_count` 之差（`06` T3.4） | 差 ≤ 2 次 |
  | R-d | warm-up 盖不住第一个控制周期（`06` R1） | 第 `n_warm` 个请求的计划时刻 `t` 是否 ≥ 30 s；运行覆盖的受控周期数 | `t < 30 s` 或受控周期 < 8 |
  | R-e | 噪声（`06` R2，分支 C 风险） | 同一组合两次运行的 P99 相对差；单 seed 下 Δ(8K) 的配对 bootstrap 区间宽度 | 相对差 > 10%，或区间宽度 > 2 × |Δ| |
  | R-f | 首次触达混进长度对比（`04` 5.1-4） | 512 配置里 warm-up 之后首次访问的文档请求占比 | > 1% |
  | R-g | rr 理论命中率模型（`06` Q9） | rr 运行的 `H_meas / H_rr_sim / H_rr_theory` | 偏差 > 5 个百分点（此后 `--rr-check warn`） |
  | R-h | E1 档位是否合适（`04` 5.1-1） | rr、ll 在 0.75 档的 P99 | 超过 3 × SLO（说明四档里基线可能都过载） |

- 同时完成（不需要团队决定）：按 `02` Q5 的事先规则定 `sglang_tuned` 的阈值——取 `ll` 运行（0.75 档）中单 worker `in_flight` 的 P90，向下取整，至少为 1；
  写进 `configs/policy_params.yaml` 并提交。在此之前 B4 不能开始（T8 的保护）。
- **停下来**：把上表的数字、对应的数据路径，以及下列可选方案发给团队，等团队拍板。agent 可以给出推荐，但不替团队决定：
  1. 不改负载，按原计划继续（接受 E2 大概率落入 B/C、E3 大概率落入 B）；
  2. 热点漂移：每隔若干个控制周期换一个巨鲸（`04` 5.1-2；需要扩展 load_gen 与 YAML schema，约 0.5 天代码 + 重做试点）；
  3. 提高容量压力：把 `E2B` 的配置提为 E2 主配置（`04` T10，无需改代码）；
  4. P7–P9 的第 0 周期改为 `bootstrap = "hash"`（`03` Q7；偏离约定原文，需改约定）；
  5. E3 用两个长度不同的巨鲸（`03` Q3；需要 schema 支持多巨鲸）；
  6. 改用 `qcapfull` 作为 q_cap 定义（会让 P9 与 P7 的区间存在，但所有实验的负载档随之变化）。
- 等待期间：E1 不受上述任何方案影响，agent 可以同时申请 B4（E1 seed 0）。E2 的配置在团队决定之后才定稿，B5 必须等。
- 记录：试点报告全文进 `docs/PROGRESS.md`，团队的决定和日期也写进去。若团队选了 2/4/5，相应代码改动完成后**重新走 G5**（只重做受影响的检查）。

**G6 E1、E2 的 seed 0（执行顺序表 6；批次 B4、B5）**

- 命令：
  ```
  I$ scripts/run_matrix.sh plan --batch B4_E1s0 --groups A,B --configs configs/E1.yaml   # 贴进申请（--seeds 默认 0）
  I$ scripts/run_matrix.sh start --batch B4_E1s0 --groups A,B --configs configs/E1.yaml[,configs/E1_cmv1.yaml]
  L$ rsync；python analysis/analyze.py experiment --config configs/E1.yaml；python analysis/analyze.py e4 --config configs/E1.yaml；提交
  I$ （团队对 G5 作出决定、E2 配置定稿后）scripts/run_matrix.sh start --batch B5_E2s0 --groups A,B --configs configs/E2.yaml --require-check-kb
  L$ rsync；python analysis/analyze.py experiment --config configs/E2.yaml；提交
  ```
- 验收：`sanity.md` 没有硬检查失败（无效的运行已用完重试并在 PROGRESS 中说明）；E1、E2 的表和图生成；`branches.md` 生成。
- **E1 的 if/then 规则**（原计划 E1 预案表，判据由 `06` T8 的 E1 条目自动给出）

  | 情况 | 判断 | 动作 |
  |---|---|---|
  | 预期：P3–P6 明显优于 P1、P2 且彼此接近 | 最好的 cache-aware 与最好的基线 P99 之比 > 2，P3–P6 差距在 seed 方差内 | 作为 baseline 图，进入 E2 |
  | 所有策略几乎一样 | P99 极差 < 10% | 先看各运行 `meta.loadgen.resolved.working_set_x_single` 是否 ≈ 1.5；把工作集调到 1.5–2×（按实测容量），并把档位上移（例如加 1.25×）；只重跑 0.75 与 1.0 两档（修复 1）。仍一样 → 停下来问 |
  | P6 比 P3 或 P5 差 | P6 的 P99 显著更高 | 不调策略。查 E4（`analyze.py e4`）看是不是模型误差选错卡，如实报告并作为 E4 的主结论之一 |
  | P2 在高负载下最好 | 最高档 P2 的 P99 最低 | 正面发现，记为 E2/E3 的动机，继续 |
  | 高负载档全部过载 | 最高档所有策略都超过 3 × SLO | 保留数据，表里只用 SLO 附近的档；若试点 R-h 已提示且团队同意，改用较低档位（这会改变配置，需要团队确认） |

- **E2 的规则**
  - 强制前置：`--require-check-kb`（`check_kb.py configs/E2.yaml --replay --seeds 0`，每个配置至少一个 key 的 k_b ≥ 2，触发比例 ≥ 0.8）。
    不通过 → 按它给出的 `w_min`（含余量）提高 `whale_share`，提交，重查（修复 1）；仍不通过 → 停下来问。
  - seed 0 跑完后，`branches.md` 给出单 seed 的暂定分支（A/B/C/未归类，配对 bootstrap 判 pos/neg/noise）。任一格 `degenerate`（`max_k == 1`）→ 视为前置检查与实际不符，按上一条修复。
  - **停下来**（约定 §6.7）：向团队报告暂定分支、依据数字、对应的 E3 方案，并建议先补 E2 的 8K 与 512 两个配置的 seed 1–2（B7a，8 次，约 1 h）再定分支：

    | 分支 | 判据（`06` T8） | E3 方案（交团队确认） |
    |---|---|---|
    | A：H1 成立 | Δ 随长度下降，8K 时 ≤ 0 | 按原计划：`E3.yaml` + `E3_ctrl512.yaml` |
    | B：复制一直有用 | 各长度 Δ 都显著为正 | 先跑 `E2B.yaml`（容量压力 1.0×、1.5× 总容量，8 次/seed）；H1 改为"复制的主要代价是挤占容量"；E3 改为 `E3B.yaml`（高容量压力，P9 加 `cost_term = "displacement"` 变体，`03` 任务 E），由 `calibrate.py writeback` 按 `04` T10 的公式生成 |
    | C：噪声淹没 | seed 间方差大于 Δ | 只对 8K 与 512（s = 1.2）加到 5 个 seed 并把 `num_req` 加倍（新 YAML `E2_n2x.yaml`，因为请求数变了，序列也变了，不能与 E2 混在一个目录）；约 4.3 h。仍不显著 → 报告"小规模下无可测差异" |
    | 未归类 / 两个 s 结论不一致 | — | 把数字交团队判断 |

  - 申请 B6 时把 G4 记录的"P9 与 P7 不同的决策数"一并报告：为 0 时 E3 在结构上只能落入分支 B（`03` Q1），团队可能想直接调整 E3。

**G7 E3（执行顺序表 7；批次 B6）**

- 前置：团队已确认 E3 方案；对应 YAML 已定稿、回填、提交。
- 命令：
  ```
  L$ python tools/check_kb.py configs/E3.yaml --replay --seeds 0 --compare-p9 --allow '*_r0.25' '*_r0.5'
  I$ scripts/run_matrix.sh start --batch B6_E3s0 --groups A,B --configs configs/E3.yaml,configs/E3_ctrl512.yaml \
         --require-check-kb --check-kb-allow '*_r0.25,*_r0.5' [--configs ...,configs/E3_cmv1.yaml]
  L$ rsync；python analysis/analyze.py experiment --config configs/E3.yaml；同样分析 E3_ctrl512；提交
  ```
  （分支 B 时把 `E3.yaml` 换成 `E3B.yaml`，其余相同。）
- **E3 的 if/then 规则**

  | 分支 | 判据（`06` T8，参考档 0.75×） | 动作 |
  |---|---|---|
  | A：P9 优于 P7 | `δ` 为 pos，或最大 QPS 全票更高 | 主要贡献成立；进入补 seed |
  | B：相同 | 差距在方差内 | 报告 `decision_diff_frac`、`declined_frac`、`p9_reject_frac`；几乎相同时报告"代价项在什么参数下才改变决策"（`03` C5 的边界表 + 实测 q_cap） |
  | C：P9 更差 | `δ` 为 neg 且最大 QPS 不占优 | 对照 E4 的误差；加保守版本：`configs/E3_theta05.yaml`（`policies: [ours_replicate]`，0.75 与 1.0 两档）配 `--policy-params '{"theta":0.5}'`，seed 0 两次运行（需要新的批准或包含在 B6 的申请里） |
  | 对照组 | 预期 `δ` 为 noise | 不符合时在报告里提示 |
  | E2 走了分支 B | — | 代价项改为挤占容量，在高容量压力配置下比较 P9 与 P7（见 G6 的 B 行） |

- 失败：结果无效的处理同 G6；同一关口第二次修复后仍不通过 → 停下来问。

**G8 补齐 seed 与可选项（执行顺序表 8；批次 B7、B8）**

- 顺序（按 `04` 的建议与最低可交付版本排优先级；每个子批次单独申请，或 owner 一次批准一夜的连续范围）：
  1. B7a：E2 的 8K 与 512 配置，seed 1、2（若 G6 时已经补过则跳过）；
  2. B7b：E1 的 0.75 档，seed 1、2（14 次）；
  3. B7c：E2 其余配置、E3 的 0.75 与 1.0 档及对照组，seed 1、2；
  4. B7d：E1 其余档、E3 的 0.25 与 0.5 档，seed 1、2。
  ```
  I$ scripts/run_matrix.sh start --batch B7a --groups A,B --configs configs/E2.yaml --seeds 1,2 --only-configs 'len8k_*,len512_*'
       （补跑的 seed 自动落在 seed 0 时认领该配置的那一组）
  ```
  `run_matrix` 的"先 seed 1 全部、再 seed 2"顺序保证中途停止时手里是完整的 seed 1。
- 验收：`06` C11（同一配置 seed 间 P99 差 ≤ 10%）作为原计划的"重跑 P99 差异 ≤ 10%"。超出时不重跑，按 `06` T6 的说明解读并在表注中写明。
- 可选（B8，按此顺序做，时间不够从后往前砍）：分支追加（G6/G7 已列）；§5-Q1 的 reset 验证；trace 回放（`04` T12，最先砍）。

**G9 最终分析（执行顺序表 9；不用 GPU）**

```
L$ python analysis/analyze.py all --configs configs/E0.yaml configs/E1.yaml configs/E2.yaml configs/E3.yaml configs/E3_ctrl512.yaml [变体 YAML…]
```

- 验收：五张表填满（缺的格子在表注里说明原因）；`results/figures/` 下的图齐全；`branches.md` 的结论与团队已确认的分支一致；
  所有数字能追溯到 `meta.json` 里的 commit 与原始文件。
- 记录：最终一节 PROGRESS，列出每个实验的有效运行数、seed 数、commit 列表；提交。

#### 3B.5 最低可交付版本与砍的顺序

**最低可交付版本**（原计划"最低可交付版本"）：E0 的容量与 q_cap（至少 8K、512）；E1 的单 seed RATE 扫描（28 次）；E2 的 8K 与 512 两个点（至少 s = 1.2，P7 与 P8，4 次；最好两个 s，8 次）；E4 的误差曲线（来自 E1 的 P6，不用额外运行）。
两组并行时墙钟约 B1 + B2 + B4 + 部分 B5 ≈ 4.5–5.5 h（单组约 7–8 h）。为保证它，`run_e0.sh` 的 A 组先扫 8K 和 512，B5 若要拆分则先跑 8K 和 512。

**砍的顺序**（落后时从第 1 条开始砍）

1. trace 回放；
2. P10；
3. §5-Q1 的 reset 验证（以及因此带来的提速）；
4. E1 非 0.75 档的 seed 1–2（B7d 的一半）；
5. E3 的 0.25 与 0.5 档的 seed 1–2（这两档不触发复制，P7 = P8 = P9 已知，`03` Q11）；
6. E3 对照组的 seed 1–2；
7. E2 的 2K 配置的 seed 1–2；
8. E3 的 0.75 与 1.0 档的 seed 1–2（E3 只保留 seed 0 的"初步结果"，原计划允许）；
9. E3 的 0.25 与 0.5 档的 seed 0（只影响 E3 的最大 QPS 与曲线）。

**永不砍**：E0；E1 seed 0；E2 的 8K 与 512 的 seed 0；E4。

#### 3B.6 结果提交约定

- 时机：每个实验（或每个批次）分析完成后，在笔记本上提交到本地分支 `exp/indus-runs`。**推送到共享远端（`origin`）需要团队同意**；推到 indus 上的裸仓库不算。
- 提交哪些文件：
  - `results/<EXP>/**/*.csv`、`*.jsonl`、`*.meta.json`（结果路径上的最新一次尝试，包括最终仍无效的，分析会把它们列出来）；
  - `results/analysis/<EXP>/`、`results/tables/<EXP>.{md,csv}`、`results/figures/<EXP>_*.png`；
  - 本次改过的 `configs/*.yaml`（E0 追加的档位、回填的 calibration、cost model 文件）；`docs/PROGRESS.md`。
- 不提交：`logs/`、`results/_attempts/`、`results_fake/`（建议团队把这三项加进 `.gitignore`；本文不改现有文件）。日志打包保存在 indus 和笔记本的 `~/ee451_archive/`。
- 大小：按 `04` 的请求数估算，决策日志每行约 250 字节，E1–E3 全部 seed 的 JSONL 合计约 150 MB（q_cap ≈ 6 req/s）到 400 MB（q_cap ≈ 15 req/s）。
  规则：提交前 `du -sh results/<EXP>`；单个文件 > 50 MB 时停下来问（GitHub 单文件上限 100 MB）；单个实验 > 150 MB 时提请团队在 gzip 与 Git LFS 之间选择（§5-Q7）。
- 提交信息格式：
  ```
  results(E1): seed 0, 28/28 valid
  
  batch: B4_E1s0 (groups A+B, GPU 0-5, 1.5 h; A: r0.25,r0.75 / B: r0.5,r1.0)   code: <result_code_hash 前 8 位> @ <git sha>
  invalid/retried: none
  key: P99@0.75x  rr … / ll … / cache … / sglang … / sglang_tuned … / dynamo … / ours … ms
  analysis: analyze.py experiment exit 0; sanity: 0 hard failures
  ```
  末尾按执行 agent 所在环境的要求附加 attribution 行。

---

## 4. 验收

### 4.1 本地可验（fake 后端，笔记本或 indus 均可，不用 GPU）

`scripts/tests/run_local.sh` 依次执行下表；`tests/bin/nvidia-smi` 是一个按环境变量输出预设内容的桩，测试时放在 `PATH` 最前面。

| # | 对应 | 做法 | 通过标准 |
|---|---|---|---|
| L1 | T2 | `run_one.sh --backend fake --config tests/data/tiny.yaml --name t --policy rr --seed 0` | 退出码 0；`results_fake/T1/t/rr_seed0.{csv,jsonl,meta.json}` 存在；`meta.backend == "fake"`、`valid == true`；`decision_lines == num_req` |
| L2 | T2 | 先 `python -m http.server 8002 --bind 127.0.0.1 &` 占住端口，再跑 L1 | 退出码 10；`pids.tsv` 为空（没有起任何 worker）；占端口的进程仍在 |
| L3 | T2 | L1 负载阶段对 `run_one.sh` 发 SIGTERM | 退出码 30；20 s 内 `pids.tsv` 里所有进程组都已消失；结果路径上没有文件，中间产物在 `results_fake/_attempts/` |
| L4 | T2 | L1 之前手工起 `sleep 1000` 和一个 8011 端口的 fake_worker | L1、L3 之后这两个进程都还在（证明清理不按名字、不按端口） |
| L5 | T2 | 用 `FAKE_WORKER_CMD` 覆盖为一个立即退出的命令 | 退出码 12；`run_one.log` 里有该 worker 日志的尾部 |
| L6 | T3 | `run_matrix.sh plan` 对一个 2 配置 × 3 策略 × 2 seed 的测试 YAML | 前 6 项全是 seed 0；每个 `(配置, seed)` 内的策略顺序与 sha256 洗牌的期望一致；两次输出相同 |
| L7 | T3 | 跑到一半 `stop --now`，再 `start` | 不重复已完成的组合；被中断的组合重新跑；`progress.log` 行数 = 组合数 + 被中断次数 |
| L8 | T3 | 运行中 `stop`（不带 `--now`） | 当前组合完成后退出，`status.json` 的 `state == "stopped"` |
| L9 | T3 | 完成后改 `router.py` 一个注释再 `start` | 拒绝启动（工作区不干净）；提交后再 `start` → 列出过期组合并以退出码 3 停止；`--redo-stale` 时重跑 |
| L10 | T3 | 批准文件缺失 / GPU 不在范围 / 过了 `start_by` | 均为退出码 3（`matrix.py`）或 15（`run_one.sh`），没有起任何进程（fake 后端下用 `--require-approval` 强制检查） |
| L11 | T4 | 桩 `nvidia-smi` 在负载阶段报告目标卡上出现一个外来 PID | 该运行 `disturbed == true`、`valid == false`；`matrix.py` 走"受干扰"分支；下一次预检桩仍报告该 PID → 退出码 11、批次停止 |
| L12 | T3 | `run_matrix.sh start --groups A,B` 两次 | 第一次建立 `ee451_<batch>_A`、`ee451_<batch>_B` 两个会话后立即返回；第二次拒绝；`status` 能读出合并进度 |
| L13 | T6 | `pytest tests/test_calibrate.py`：用手写的扫描结果夹具驱动 `qcap-next` | 覆盖：正常拐点 + 两步二分；最低档就不达标（向下减半）；全部达标（向上外推后 `bound = ge`）；某档两次无效（`ask`）；非单调 |
| L14 | T7 | `pytest tests/test_fit_cost_model.py`：用 v0 公式生成的合成 profile | `eval` 的 MAPE < 0.1%；人为注入 `1 + 0.1 · conc` 的放大后，`fit --form piecewise_max_conc_v1 --free conc` 恢复 `a` 在 0.1 ± 0.005；`fit --form piecewise_max_v1` 在注入 10% 基线偏移后恢复系数 |
| L15 | T6 | `calibrate.py writeback` 作用于 `configs/` 的临时副本 | 生成的值与 `04` T10 表中 `C = 170000` 的示例一致；注释保留；随后 `load_gen.py plan --all` 退出码 0 |
| L16 | T3 | fake 后端，`run_matrix.sh start --groups A,B`，测试 YAML 有 5 个配置 × 3 策略 × 2 seed | 每个配置的全部 `meta.json`（含两个 seed）的 `group` 相同；两组都分到了配置；端口 8000–8003 与 8010–8013 都被用过且没有冲突；`logs/claims/` 下每个配置恰好一个文件 |
| L17 | T3 | 手工把某配置的认领改成另一组后对原组调用 `run_one.sh` | 退出码 2（防止跨组）；`run_matrix.sh reassign --from B --to A` 把 B 未完成配置的结果移入 `_attempts` 并改认领，B 已完成的配置不动 |
| L18 | T8b | `pytest tests/test_calibrate.py -k itf`：7 个 P99 的手写夹具 | 覆盖：通过；`d_A > tol` 不通过；`s > 0.15` 要求追加；`g > tol` 时输出 `claim_unit = sweep` |
| L19 | T8b | fake 后端跑 `run_interference.sh` 的时段 4 | 两边 `meta.json` 记录的负载阶段起点相差 < 2 s（barrier 生效） |

### 4.2 必须在 indus 真机上验（都在 B1 或 B2 内完成）

| # | 做法 | 通过标准 |
|---|---|---|
| I1 | B1 的 SMOKE 运行 | 全部 `valid`；`check-run` 退出码 0；`cached_all_zero` 为假；`n_token_mismatch = 0` |
| I2 | 每次运行后的显存释放检查 | 该组的卡在 `GPU_RELEASE_TIMEOUT_S` 内回到运行前的水平；`--query-compute-apps` 没有我们的 PID |
| I3 | B1 的中断测试 | 退出码 30；没有孤儿 EngineCore（`nvidia-smi` 与 `pgrep -g` 均为空） |
| I4 | 6 张卡的 KV 容量 | 相差 ≤ 1%（参照：L40S 为 179648，indus 预期约 19–20 万），写进 `results/E0/kv_capacity.json` |
| I5 | `monitor.csv` | 每 5 s 一行；空闲时 `foreign_cores` 的基线写进 PROGRESS，用来校准 T4 的阈值 |
| I6 | B1 的重复运行 | 两次 `workload_sha256` 相同；第二次 `impossible_hit = 0`（重启确实清空了 cache） |
| I7 | `T_over` | 实测中位数写进 PROGRESS，T9 的预算按它重算 |
| I8 | P7 冒烟 | `smoke_8k_whale` 的 `cacheroute` 运行有 `control` 行，出现 k = 2 |
| I9 | B2 的 profile | `hot` 行 `cached_tokens ≥ n − 16` 的比例 ≥ 95%（`04` B5） |
| I10 | B2 的扫描 | 每个长度 `qcap-next` 正常结束（`done`），运行数 ≤ 10 |
| I11 | B1 的干扰测试（G3b） | 7 次运行全部有效、`workload_sha256` 相同、时段 4/5 负载阶段重叠 ≥ 95%；`itf_verdict.json` 给出明确结论 |
| I12 | 启动条件 | 每个 `meta.json` 的 `vllm_effective` 显示 `gpu_memory_utilization = 0.92`、snapshot `b968826d…`、6 卡相同的 `max_num_batched_tokens` |

---

## 5. 风险与未决问题

**Q1　用 `POST /reset_prefix_cache` 代替完整重启。** 每次可省约 1.5–2 分钟，180 次约 4.5–6 小时（`04` 5.2-6 的同一建议）。但这与约定规则 3 冲突，必须先验证：
1. vLLM 0.31 是否暴露该端点。新版本里它属于开发端点，需要 `VLLM_SERVER_DEV_MODE=1`；现有 `run_router.sl` 在返回码不是 200 时回退为重启，所以它过去可能一直在重启。
2. 调用时 worker 必须没有在途请求（有被占用的 block 时 reset 可能失败或只部分生效），返回 200 不等于清空了。
3. 验证实验（约 45 分钟、3 张卡、需单独申请）：E1 的 0.5 档、`cache`、seed 0，"重启"与"reset"各跑 2 次；要求 reset 那两次 `impossible_hit = 0`，
   reset 后对每个 worker 重发一个已见过的前缀得到 `cached_tokens = 0`，命中率与重启版相差 ≤ 1 个百分点，P50 相差 ≤ 3%、P99 相差 ≤ 10%（同时对比重启版两次之间的差异作为噪声尺度）。
4. 即使采用，router 仍然每次重启（它的状态在进程内），并且 `run_one.sh` 在每次 reset 后用一个冷探针确认 `cached_tokens = 0`，不通过就退回完整重启。
需要团队修改约定规则 3 后才能启用；本文默认不用。

**Q2　两组并行的剩余问题**（并行本身已由 owner 决定为默认，干扰测试见 T8b/G3b）。
1. **干扰测试用的是 E0 之前的配置**（`interference.yaml`，6 rps，利用率估计约 0.4），目的是让 E0 也能并行。它测的是 CPU/PCIe 争用对服务时间的影响；
   接近 SLO 拐点时排队会放大很小的变慢，这个配置测不到放大后的效果。如果团队想更稳妥，可以在试点（B3）里加一组同样设计的复测，
   配置换成回填后的 E1 `len8k_s0.8_r0.75`（约 30 分钟），不通过就从那时起退回单组。我的建议是先不加，看 G3b 的 `d_A`、`d_B` 离 `tol` 有多远再定。
2. **NUMA 绑定**：`env/topology.txt` 显示 GPU 0–2 与 3–5 分属不同 NUMA 节点时，建议每组用 `numactl --cpunodebind=<节点> --membind=<节点>` 绑定自己的 vLLM、router、load_gen，
   减少跨节点争用；若两组落在同一节点上则不绑。绑定会改变进程的 CPU 环境，必须在干扰测试之前决定并写进 `env.sh`，否则测试结论不适用。默认：不绑，等 G2 看到拓扑后再定。
3. **两组的卡不完全相同**（`g > tol`）时改用扫描组粒度（T8b），两组负载会不均衡，单 seed 一轮的墙钟可能从约 4 h 增加到约 5 h。
4. 另一位用户如果在我们跑的时候需要 GPU 3–5，按硬性规则 3 我们不能干扰他：B 组的预检会失败（退出码 11）并停下来报告，owner 决定是否只用 A 组继续。

**Q3　"受干扰"的阈值是猜的。** T4 的 16 核 / +12 核 / loadavg 56 没有数据支撑。B1 记录空闲基线后应收紧或放宽；干扰测试时两组同时运行的 `foreign_cores`/`sibling_cores` 也是参考。另一位用户平时的负载形态也请 owner 告诉我们。

**Q4　试点关口之后的负载设计**（G5 列出的 6 个方案）需要团队决定。其中方案 2（热点漂移）和 5（多巨鲸）需要扩展 YAML schema 和 load_gen（`03` 修改建议 2、`04` 5.1-2），方案 4 需要修改约定 §3 中 P7 的"第一个周期全部走 power-of-two"。

**Q5　变体运行的命名。** 约定的结果路径是 `<策略>_seed<k>`，而 `06` C4 要求 JSONL 里的 `policy` 与文件名一致。所以本文不在文件名里区分变体（θ = 0.5、cost model v1 等），而是给每个变体一个单独的 YAML 和实验目录（`E3_theta05`、`E1_cmv1`）。缺点是配置项要在多个 YAML 里同步（由 `calibrate.py writeback` 负责）。
替代方案：约定 §4 的 YAML 增加可选的顶层 `policy_params: {<策略>: {...}}` 与 `label` 字段。请团队选一个。

**Q6　`configs/policy_params.yaml` 是新增的配置文件。** 约定只有 `POLICY_PARAMS` 环境变量，没有地方存放"所有实验共用的、事先定死的策略参数"（`sglang_tuned` 的阈值）。建议写进约定 §2/§4。

**Q7　结果体积。** 见 3B.6。若单个实验超过 150 MB，建议提交 `.jsonl.gz`，并让 `06` 的 `load_jsonl` 透明地读 `.gz`（一行改动）；或者用 Git LFS。需要团队选择。

**Q8　owner 在批次边界是否在线。** 每批都要等同意，夜里没人回复时 GPU 会空着。建议 owner 在白天一次批准"当晚的连续范围"（例如 B7a + B7b，GPU 0–5，5 h 内），申请里写清全部内容。这不违反"一次同意不能沿用到下一次"，因为范围是事先写明并被明确同意的；但是否接受由 owner 决定。

**Q9　E2 分支 C 的代价。** 原计划写"每个点加到 5 个 seed、请求数加倍"，对 E2 全部 6 个配置要约 13 小时。本文缩减为只做 8K 与 512（s = 1.2），约 4.3 小时。请团队确认。

**Q10　warm-up 与控制周期。** E2/E3 的负载阶段是 330 s，10% warm-up 约 33 s，正好盖住第一个 30 s 周期；q_cap 很小导致 `num_req` 被 1000 下限拉长时也只会更长。试点 R-d 会在真实数据上确认。
支持 `03`、`06` 的约定修改建议（P7–P9 的 warm-up 取"前 10% 请求"与"第一个控制周期"中较长者），它对本文的脚本没有影响。

**Q11　q_cap 的定义**直接决定 P9 是否可能与 P7 不同（`03` Q1、`04` 5.1-1）。本文按 `04` 的 affinity 定义回填，同时多花约 30 分钟跑 `qcapfull` 作为第二定义，供试点关口讨论。

**Q12　2 卡回退与换卡。** 原计划"拿不到 3 卡就退回 2 卡"在 indus 上变成"目标卡被占"。硬性规则 4 要求停下来报告、不换卡，所以本文没有自动回退。owner 可以批准"只用空闲的那一组"或重新定义一组卡（例如用 6、7 替换被占的卡），后者需要新的申请并在 `env.sh` 里改组定义。组定义不进 `result_code_hash`，但每次运行的 `meta.json` 记录了实际的 GPU 编号；换卡后应重做一次干扰测试。

**Q13　`tie_seed` 与 P7–P9 的 `seed` 都取运行 seed**（T2）。`02` 的默认值是固定的 0。如果团队希望不同 seed 之间只有负载不同、路由随机性固定，改成常数即可。

**Q14　是否用 `--num-gpu-blocks-override 11228` 把 indus 的 KV 容量压到与 L40S 完全相同**（约定 §1 的可选做法）。
好处：文档数、容量压力与已有 profile 完全可比，`04` 的示例数字可以直接用。代价：浪费约 10% 的 KV；而且 E0 本来就要实测容量并按实测值回填 `num_docs`，
可比性已经由"工作集 = 1.5 × 单卡容量"这个相对定义保证。我的建议是**不用**；如果采用，要在 B1 之前写进 `VLLM_ARGS`（它进入 `result_code_hash`），
并在 G3 验证 `cache_config_info` 的 `num_gpu_blocks = 11228`、`kv_cache_size_tokens = 179648`。

**Q15　`max_num_batched_tokens` 用默认值**（约定 §1：profile 日志里没有它）。默认值决定 chunked prefill 的分块大小，从而影响 16K 冷请求与其他请求的交错方式和 TTFT。
B1 记录实际值后，若团队想与 CARC 的 profile 条件完全一致，需要有人回忆当时的设置；否则就以 indus 上的默认值为准，并在报告里写明。

**对约定（`00_contracts.md`）的修改建议**

1. §2 目录结构补充：`scripts/env.sh`、`scripts/lib.sh`、`scripts/preflight.sh`、`scripts/run_e0.sh`、`scripts/run_interference.sh`、`scripts/matrix.py`、`tools/run_monitor.py`、`tools/calibrate.py`、`configs/smoke.yaml`、`configs/interference.yaml`、`configs/policy_params.yaml`、`logs/`（不进 git）、`results/_attempts/`（不进 git）、`results_fake/`（不进 git）。
2. §4 `meta.json`：写明分工（`load_gen.py` 只写 `loadgen` 键，其余顶层键由 `run_one.sh` 写，双方都"读入—改自己的键—原子写回"，与 `04` 5.2-2 一致），
   并把本文 T2 的顶层键表（含 `group`、`gpus`、`valid`、`invalid_reasons`、`disturbed`、`backend`、`rate_rps`、`workload_sha256`、`result_code_hash`、`vllm_effective`）列为约定；"有效"的定义扩展为 T2 的五条。
3. §4 E0 的输出文件名与格式（本文 T6 的表），回答 `06` Q5；E0 表第 5 行的 MAPE 来源定为"并发 profile 为主、扫描口径为辅"。
4. §6 规则 3：若 Q1 的验证通过，改为"每次运行前清空 prefix cache：先 `reset_prefix_cache` 并用冷探针验证，验证不过就完整重启；router 每次都重启"。
5. §6a：把"批准文件"（`logs/approvals/<batch>.json`）写进流程，作为硬性规则 1 的执行记录方式（它不代替 owner 在聊天里的同意）。
   另外写明：并行的分配单位是"配置"，认领后该配置的全部策略、重试和以后的 seed 都留在同一组（比 §6a 现在的措辞多了"seed"与"重试"）；
   两组本身有系统差异时（干扰测试的 `g > tol`）分配单位放大为"扫描组"。
6. 请 `06` 增加一条硬检查：同一 `(实验, 配置)` 下所有运行的 `meta.group` 必须相同，否则该配置无效（防止手工操作破坏分配规则）。
7. Q5（变体命名）、Q6（`policy_params.yaml`）、Q7（`.jsonl.gz`）三项任选其一采纳后写入 §4。
8. §1 的启动条件表：建议把"不显式设置 `max_num_batched_tokens`，以 indus 默认值为准并记录"和"`--revision` 固定 snapshot"写成规则，而不只是事实记录。

---

## 6. 预计工作量与可并行性

| 任务 | 工作量（code agent） | 前置 | 可并行 |
|---|---|---|---|
| T1 `env.sh`、`lib.sh` | 2 h | 无（`env.sh` 的数值等 `01`） | 与阶段 1、2、4 完全并行 |
| T2 `run_one.sh` | 4 h | T1；`02` 的 `/health`、`/router/info`；`04` 的 `plan/run` | 用 fake 后端开发；`02`/`04` 未完成前可先对接现有 `router.py` 与桩 |
| T3 `run_matrix.sh` + `matrix.py`（含两组认领、合并状态、reassign） | 6 h | T2 的退出码 | 与 T4–T7 并行 |
| T4 `run_monitor.py` | 2 h | T1 的 `pids.tsv` 格式 | 并行 |
| T5 `preflight.sh` | 1 h | T1 | 并行 |
| T6 `run_e0.sh` + `calibrate.py`（kv、qcap-next、writeback） | 4 h | T2；`04` 的 YAML 格式 | 并行 |
| T7 `fit_cost_model.py` | 3 h | `04` T9 的 profile 格式；`02` T3 的 `FORMS` 注册点 | 并行 |
| T8 两个配置文件 | 0.5 h | 无 | 并行 |
| T8b 干扰测试（配置、`run_interference.sh`、barrier、`calibrate.py itf`） | 2.5 h | T2 | 并行；必须在 B1 之前完成 |
| §4.1 本地验收脚本与桩 | 3 h | 随各任务同步写 | — |
| 合计 | 约 27 h（约 3.5 个工作日，两个 agent 并行约 2 天） | | |

**关键路径**：T1 → T2 → T3 的两组认领 + T8b → G3/G3b（B1）。`run_monitor.py` 必须在 B1 之前可用（干扰测试要用它判定受干扰）；`fit_cost_model.py` 可以在 B1、B2 期间补完。
GPU 侧默认两组并行（6 张卡），单 seed 一轮约 7.5–8.5 h 墙钟（§3A.T9），总时长主要由批次之间等待批准和关口讨论的时间决定。
