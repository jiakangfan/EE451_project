# 01 阶段 0：indus 上的环境搭建（0.1–0.6）

原计划的阶段 0 是为 CARC + Slurm + L40S 写的。按 `00_contracts.md` §6a，本文把 0.1–0.6 全部改写到实验室服务器
`indus`（8× RTX 6000 Ada，没有 Slurm，共享机器）。凡是与 §6a 硬性规则相关的地方，本文都写成**显式关口**（G 协议，见 3.0.3），
执行的 agent 不得跳过或合并。

---

## 1. 目标与范围

**交付**

| 交付物 | 对应原计划 | 说明 |
|---|---|---|
| `~/ee451/EE451_project`（indus 上的 repo clone）和 `~/ee451/venv`（项目 venv） | 0.1 | 路径约定见 3.0.2；venv 方案见 T3 |
| `env/versions.txt` | 0.1 | pip freeze、驱动、CUDA、`nvidia-smi -q` 摘要、模型 revision、固定的 vLLM 启动参数 |
| `env/requirements.lock.txt`、`env/reference_freeze_ee451_serving.txt` | 0.1 | 新 venv 的锁定清单，以及作为参照的 `~/ee451_serving/venv` 的 freeze |
| `env/vllm_flags.env` | 0.3 | 所有 worker 共用的启动参数（唯一来源），`scripts/workers.sh` 和以后的 `scripts/run_one.sh` 都读它 |
| `env/topology.txt` | 0.2 | `nvidia-smi topo -m`、GPU UUID/PCI/NUMA、选定的卡 |
| Qwen/Qwen3-8B 权重（HF cache） | 0.1 | 约 16.4 GB，revision 固定并记录 |
| `scripts/gpu_gate.sh`、`scripts/workers.sh` | 0.2、0.3 | 关口检查与 worker 启停（只按自己记录的进程组清理）。3.1 的 `scripts/run_one.sh` 直接复用 |
| `tools/collect_env.sh`、`tools/collect_topology.sh`、`tools/stage0/*.py` | 0.1–0.5 | 采集与比对小工具，见 T5、T6、T7 |
| `results/stage0/{G1,G2}/...` | 0.3–0.5 | 每个 GPU 批次的关口记录、启动日志、KV 容量、profile、benchmark 结果、比对表 |
| `docs/RUNBOOK.md` | 0.6 | 本文 T12 给出大纲 |
| `docs/PROGRESS.md` 的阶段 0 条目 | — | 关键数字和文件路径 |

**不包含**

- 不改 `router.py`、`load_gen.py`、`real_ttft.py`、`fake_worker.py` 的逻辑（`real_ttft.py` 的并发扩展属于 `04` 的 T9）。
- 不做 E0 的任何测量（q_cap 扫描、并发 profile、重新拟合系数）。0.4 只决定"系数能不能沿用"，真正的重新拟合在 E0（3.3/3.4）。
- 不改 `configs/`。0.3 读出的 KV 容量写在 `results/stage0/`，由 E0 回填进 `calibration.kv_capacity_tokens`。
- 不决定"两组实验并行占 6 张卡"（§6a 未决问题），只在 `env/topology.txt` 里记录做这个决定需要的信息。
- 不往共享远端推送任何东西，除非团队明确同意（见 T2）。

---

## 2. 依赖

| 依赖 | 来自 | 本步怎么用 |
|---|---|---|
| `00_contracts.md` §6a 硬性规则 | repo 所有者 | 全部 GPU 步骤的关口（3.0.3）。优先级高于本文其他内容 |
| §6 规则 1、3、5 | 约定 | 可追溯（commit hash）、重启清 cache、系数不改只新增 |
| `ttft_8b_13955170.txt` | 现有 | 0.4 的参照（L40S，`configs/cost_model_v0.yaml` 的拟合来源） |
| `real_ttft.py` | 现有 / `04` T9 | 0.4、0.5。`04` T9 保证"不带参数时行为和输出与现在一致"，所以 T9 合入前后都能用 |
| `~/ee451_serving/`（venv、serve.sh、serve3.sh、exp_*.py、server.log） | indus 上已有，所有者以前的实验 | **只读**参考：vLLM 0.31.0 在这台机器上可用的参数、日志格式、`CUDA_HOME` |
| USC VPN、`ssh indus` | 团队 | 所有 indus 操作 |
| 所有者对每个 GPU 批次的明确同意 | §6a | G1、G2（以及可选的 G3）各要一次，不能沿用 |
| `02` 的 `cost_model.py` / YAML 布局 | `02` T3 | 0.4 失败分支里新系数文件的格式（本步只规定文件名和来源，不写拟合代码） |
| `04` T9 的 `real_ttft.py --out` | `04` | 可选：0.4/0.5 有它就多存一份长表 CSV；没有不影响 |

本步是其他所有真机步骤的前置：3.1（单次运行打通）依赖 `scripts/workers.sh`、`env/vllm_flags.env`；E0 依赖 0.3 的 KV 容量和 0.4 的分支结论。
阶段 1、2 的本地开发（fake_worker、pytest）不依赖本步，可并行。

---

## 3. 任务分解

### 3.0 总览

#### 3.0.1 哪些步骤要 GPU

| 任务 | 原计划 | 要 GPU？ | 在哪做 | 关口 |
|---|---|---|---|---|
| T1 只读勘察 indus | 0.1 | 否 | indus（只读） | 无，但遵守"只读"清单 |
| T2 repo clone 与代码同步 | 0.1 | 否 | indus | 推送远端需团队同意 |
| T3 venv | 0.1 | 否 | indus | 全程 `CUDA_VISIBLE_DEVICES=""` |
| T4 模型下载 | 0.1 | 否 | indus | 磁盘余量检查 |
| T5 `env/versions.txt` | 0.1 | 否 | indus | 全程 `CUDA_VISIBLE_DEVICES=""` |
| T6 GPU 选择、`env/topology.txt` | 0.2 | 否（只读查询） | indus | 无 |
| T7 支撑脚本（含 dry-run） | 0.2/0.3 | 否 | 笔记本写，indus 上 `--dry-run` | 无 |
| T8 单 worker 启动、参数与 `cached_tokens` 验证 | 0.3a | **是** | indus GPU 0 | **批次 G1** |
| T9 profile 复现 | 0.4 | **是** | indus GPU 0 | **批次 G1** |
| T10 官方 benchmark 对照 | 0.5 | **是** | indus GPU 0 | **批次 G1** |
| T11 三 worker 启动、KV 容量、重启耗时 | 0.3b | **是** | indus GPU 0,1,2 | **批次 G2** |
| T12 `docs/RUNBOOK.md` | 0.6 | 写作不需要；30 分钟演练需要 | 笔记本 / indus | 演练是**批次 G3**（可选） |
| T13 结果回传与 PROGRESS | — | 否 | 笔记本 | 推送需团队同意 |

顺序：T1 → T2 → (T3 ‖ T4) → T5 → T6 → T7 → **G1**（T8 → T9 → T10）→ **G2**（T11）→ T12 → T13。
把单卡批次 G1 放在三卡批次 G2 前面：第一次启动要编译（torch.compile、CUDA graph、可能的 FlashInfer JIT），先在一张卡上
把参数和日志格式验证清楚，再占三张卡，三卡批次也能用上已经暖好的编译缓存，时间更短、更可预测。

#### 3.0.2 路径与命名约定（indus 上）

| 路径 | 内容 |
|---|---|
| `~/ee451/` | 本项目在 indus 上的根目录。**T1 先确认它不存在**；已存在就停下来问，不覆盖 |
| `~/ee451/EE451_project/` | repo clone（下文的相对路径都相对这里） |
| `~/ee451/venv/` | 项目 venv，与 clone 并列（不放进 repo，避免 `git status` 脏、避免重新 clone 时被删）。顺带与 `run_router.sl` 里的 `source ~/ee451/venv/bin/activate` 一致 |
| `~/ee451_serving/` | 所有者以前的实验，**只读**，不写入、不 `pip install`、不删 |
| HF cache | 沿用现有位置（默认 `~/.cache/huggingface/hub`；若设置了 `HF_HOME` / `HF_HUB_CACHE` 以环境变量为准），与已有的 Qwen2.5-1.5B 同处 |
| `results/stage0/G1/`、`results/stage0/G2/` | 每个 GPU 批次一个目录；下设 `gate/`（关口记录）、`logs/`（vLLM 日志）、各任务的输出 |
| tmux 会话名 | `ee451_s0`（批次运行）、`ee451_dl`（下载）。创建前 `tmux ls` 查重名；只操作这两个名字 |
| 端口 | worker 8001–8003，router 8000（阶段 0 不起 router），全部只监听 `127.0.0.1` |

所有在 indus 上执行的非 GPU 命令前先 `export CUDA_VISIBLE_DEVICES=""`，保证即使误调到 CUDA 也不会在任何卡上建上下文。
另外统一设：`export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1`（不向外发使用统计），`export PYTHONDONTWRITEBYTECODE=1`
（对 `~/ee451_serving/venv` 做 import 检查时不往里面写 `.pyc`）。

#### 3.0.3 G 协议：每个 GPU 批次必须走的关口

适用于 G1、G2、G3 以及以后任何需要重跑的 GPU 批次。**每一项都是硬性要求，不通过就停。**

1. **准备完毕再申请**。批次脚本已在 indus 上 `--dry-run` 通过（只打印将要执行的命令，不启动任何进程），模型已下载、venv 已验收。
2. **申请**：在聊天里把 3.0.4 中对应的申请原文发给所有者（由与 agent 对话的用户转达或本人回答），等待**明确同意**（"可以 / 同意 / go"
   且指向本批次）。沉默、"稍后"、对别的批次的同意都不算。同意的原文和时间写进 `results/stage0/<批次>/gate/approval.txt`。
3. **一次同意只管一次尝试**。批次因任何原因中止（卡被占、超时、崩溃）后再次尝试，要重新申请。同意不跨批次、不跨天沿用。
4. **启动前立即复查**（距启动不超过 2 分钟），由 `scripts/gpu_gate.sh pre` 完成，全部满足才继续：
   - 目标卡（按 UUID）上 `nvidia-smi --query-compute-apps` 没有任何进程；
   - 目标卡 `memory.used ≤ 1024 MiB` 且 `utilization.gpu == 0`，间隔 5 秒连查 3 次都满足；
   - 端口 8001–8003（G1 只查 8001）没有被监听；
   - `uptime` 的 1 分钟负载 < 16（64 核的 25%）；
   - 根分区剩余 ≥ 100 GB。
   任何一项不满足：**不启动、不换卡、不换端口**，把 `pre_*` 记录原样贴给用户，等指示。
5. **记录前后状态**：`gate/pre_nvidia_smi.txt`（完整 `nvidia-smi` 输出 + compute-apps 查询）、`gate/pre_uptime.txt`；
   结束后同样的 `gate/post_*`。批次运行期间后台每 10 秒采样一次（只读查询）写 `gate/monitor.csv`：
   `ts, gpu_uuid, memory.used, utilization.gpu, foreign_pids, load1`。
6. **时间上限**：申请里写的上限一到，无论是否完成，立即进入清理，然后报告。剩余工作另行申请。
7. **只清理自己启动的进程**（见 T7 `workers.sh stop`）：按启动时记录的进程组号发信号，发之前核对该进程组的属主、启动时间、命令行与记录一致。
   **禁止**：`pkill` / `killall` 按名字杀、按 GPU 上的 PID 列表杀、`fuser -k`、`nvidia-smi --gpu-reset`、`tmux kill-server`、
   操作任何不是本项目创建的 tmux 会话、`sudo` 任何命令。
8. **干扰判定**：运行期间目标卡上出现不属于本批次的 compute 进程，或 1 分钟负载 > max(16, 2 × 启动前值)，该批次的测量数据标为
   `disturbed`（写进 `gate/gate.json`），不能作为 0.4/0.5 的结论；是否重跑要重新申请。
9. **结束报告**：`gate/gate.json` 记录 `{batch, approved_at, approval_text, gpus:[uuid], ports, started_at, ended_at, our_pids, disturbed, disturb_reasons, aborted, abort_reason}`，
   并在聊天里用 3–5 行报告结果和 post 状态（目标卡显存已回到启动前水平）。

#### 3.0.4 申请原文（发给所有者，按实际 UUID 和时间填写）

**G1（单卡：0.3a + 0.4 + 0.5）**

> 申请使用 indus GPU，批次 S0-G1（阶段 0 单卡验证）。
> 要跑什么：在 GPU 0 上启动 1 个 vLLM 0.31.0 worker（Qwen/Qwen3-8B，端口 8001，只监听 127.0.0.1，`--gpu-memory-utilization 0.90`，约占 44 GB 显存）。依次做：确认启动参数和 `cached_tokens` 返回（期间可能在同一张卡上重启该 worker 最多 3 次以切换参数）；用 `real_ttft.py` 跑 2 轮串行 TTFT profile（每轮约 51 个请求）；用 vLLM 自带的 benchmark CLI 跑 6 组串行请求（每组约 21 个）。
> 用哪几张卡：只用 GPU 0（UUID <GPU0-UUID>）。启动前我会重新查 `nvidia-smi`，如果 GPU 0 上有任何进程就停下来报告，不会换卡。
> 大约多久：预计 45 分钟，上限 75 分钟；到上限无论做完没有都停止并清理。
> 结束时只结束我自己启动并记录了进程组号的进程，不碰其他进程和任何别人的 tmux 会话；结束前后的 `nvidia-smi` 和 `uptime` 都会记录。
> 可以开始吗？

**G2（三卡：0.3b）**

> 申请使用 indus GPU，批次 S0-G2（阶段 0 三卡启动验证）。
> 要跑什么：在 GPU 0、1、2 上各启动 1 个 vLLM 0.31.0 worker（Qwen/Qwen3-8B，端口 8001–8003，只监听 127.0.0.1，每张约占 44 GB 显存），检查健康状态、读取每张卡的 KV cache 容量、每个 worker 发 2 个测试请求；然后全部停止再启动一次，测重启耗时；最后全部停止。
> 用哪几张卡：GPU 0、1、2（UUID <...>、<...>、<...>）。启动前重新查 `nvidia-smi`，三张卡中任何一张有进程就停下来报告，不会换卡。
> 大约多久：预计 25 分钟，上限 45 分钟。
> 清理方式与记录同 G1。可以开始吗？

**G3（可选：RUNBOOK 30 分钟演练）**

> 申请使用 indus GPU，批次 S0-G3（RUNBOOK 演练）。由 <队员> 按 `docs/RUNBOOK.md` 在 GPU 0、1、2 上启动 3 个 vLLM worker 并停止，用来验证文档。卡、端口、清理方式同 G2。预计 30 分钟，上限 45 分钟。可以开始吗？

如果 0.4 或 0.5 需要重跑（例如被判定 `disturbed`），用 G1 的原文另起一次申请，批次名写 `S0-G1-retry<k>`。

---

### T1（0.1）只读勘察 indus（无 GPU）

目的：在动手之前搞清楚已有环境、可复用的参数和日志格式。**只允许下列只读命令**；不写入 `~/ee451_serving/`。

```
ssh indus
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
ls -d ~/ee451 2>/dev/null && echo "EXISTS: stop and ask"        # 必须不存在
tmux ls 2>/dev/null                                               # 只看，不 attach、不 kill
nvidia-smi; nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
ps -u "$USER" -o pid,etime,cmd | grep -i -E 'vllm|python' | grep -v grep   # 自己账号下是否有残留进程（只看）
ss -ltn | grep -E ':(8000|8001|8002|8003)\b'                      # 端口是否被占
df -h ~ ; du -sh ~/.cache/huggingface ~/.cache/uv ~/.cache/pip ~/.cache/vllm ~/.cache/flashinfer 2>/dev/null
env | grep -E '^(HF_|HUGGINGFACE|TRANSFORMERS_|CUDA_HOME|VLLM_)'
which nvcc; nvcc --version | tail -2; ls -d /usr/local/cuda*
uv --version; python3 --version
ssh -T git@github.com 2>&1 | head -1                              # 是否有可用的 GitHub SSH key（只读）
```

读 `~/ee451_serving/` 的脚本和日志，提取已在这台机器上验证过的东西（`cat`/`grep`，不执行）：

```
ls -la ~/ee451_serving/
cat ~/ee451_serving/serve.sh ~/ee451_serving/serve3.sh
grep -n -E 'vllm serve|--[a-z-]+|CUDA_HOME|CUDA_VISIBLE|VLLM_|HF_' ~/ee451_serving/exp_*.py | head -80
grep -n -i -E 'non-default args|KV cache|GPU blocks|max_num_batched_tokens|max_num_seqs|chunked|prefix|prompt_tokens_details|Maximum concurrency|version' ~/ee451_serving/server.log | head -60
grep -n -E 'cached_tokens|prompt_tokens_details|include_usage' ~/ee451_serving/exp_*.py
~/ee451_serving/venv/bin/python -V
uv pip freeze --python ~/ee451_serving/venv/bin/python | grep -i -E '^(vllm|torch|flashinfer|triton|transformers)'   # 只读
CUDA_VISIBLE_DEVICES="" ~/ee451_serving/venv/bin/python -B -c "import vllm, torch; print(vllm.__version__, torch.__version__, torch.version.cuda)"
```

产出：`results/stage0/T1_survey.txt`（原始命令输出的摘录，属于结果记录）。T1 时还没有 clone，所以先在笔记本一侧保存终端输出，
T2 完成后再写进 clone 里的这个文件。内容固定为以下几项，每项给出原始输出片段：

| 项 | 用途 |
|---|---|
| `server.log` 里 KV 容量那一行的**原文格式**（Qwen2.5-1.5B 的数值不重要，格式重要） | 确认 T7 `kv_capacity.py` 的解析正则；这是在不用 GPU 的前提下验证日志格式的唯一办法 |
| `server.log` 里 `non-default args` / engine config 行 | 当时用了哪些参数；`max_num_batched_tokens`、`max_num_seqs`、`enable_prefix_caching` 的生效值 |
| serve.sh / serve3.sh 的完整 `vllm serve` 命令和环境变量 | 是否用了 `--enable-prompt-tokens-details`、`CUDA_HOME` 指向哪、是否设了 `CUDA_DEVICE_ORDER` |
| exp_*.py 里是否读了 `cached_tokens`、读到的是否非零（如果脚本有输出文件，看输出） | 旁证 0.31.0 是否需要该参数 |
| `~/ee451_serving/venv` 的 Python 版本、vLLM/torch/CUDA 版本 | T3 |
| nvcc 版本与 CUDA toolkit 目录 | 设 `CUDA_HOME`（FlashInfer JIT 需要 nvcc；`run_router.sl` 在 CARC 上专门设了它） |
| GitHub SSH 是否可用 | T2 选哪条 clone 路径 |
| 磁盘余量、HF cache 位置 | T4 |

边界：
- `~/ee451` 已存在 → 停，问用户（可能是所有者别的东西）。
- 自己账号下发现正在运行的 vLLM（所有者以前起的）→ 只记录，不碰；若它占着 GPU 0–2 或端口 8001–8003，G1/G2 的关口会拦住，届时报告。
- `server.log` 里找不到 KV 容量行 → 在 T7 里保留全部三种解析回退（见 T7.4），并在 G1 第一次启动后以实际日志为准。

### T2（0.1）repo clone 与代码同步

**clone**（三选一，按 T1 的结果）：

1. 首选：indus 上有可用的 GitHub SSH key → `git clone git@github.com:jiakangfan/EE451_project.git ~/ee451/EE451_project`。
2. 仓库是公开的 → `git clone https://github.com/jiakangfan/EE451_project.git ~/ee451/EE451_project`（只读，够用）。
3. 都不行 → 从笔记本把**含 `.git` 的整个工作目录** rsync 过去（`rsync -a --exclude venv/ --exclude __pycache__/ <本地 repo>/ indus:~/ee451/EE451_project/`）。
   保留 `.git` 才能让 `git rev-parse HEAD` 和 `git status --porcelain` 有意义，满足规则 1 的可追溯。
   **不要**为此在 indus 上生成新的 SSH key 或给仓库加 deploy key——那属于"创建访问凭据"，要先得到用户明确同意。

**之后怎么把新代码送到 indus**

| 方式 | 何时用 | 规则 |
|---|---|---|
| `git pull`（共享远端） | 默认 | 代码在笔记本提交、推送到远端，indus 上 `git pull --ff-only`。**推送到共享远端需要团队同意**；建议用功能分支（例如 `stage0-indus`）而不是直接推 `main` |
| rsync（笔记本 → indus 的 clone） | 团队尚未同意推送时的临时办法 | 同步含 `.git` 的整个目录，使 indus 上的 HEAD 与笔记本一致；未提交的改动会让 `git status --porcelain` 非空 |

**可追溯规则**（本文所有 GPU 批次都适用，也建议 3.1 沿用）：批次开始时记录 `git rev-parse HEAD` 和 `git status --porcelain` 到
`gate/git.txt`。工作区不干净时，数据可用于排错，但**不能**作为 0.4/0.5 的结论或报告数字，必须在干净的提交上重跑。
阶段 0 需要的唯一实验代码是 `real_ttft.py`，开始 G1 前核对 indus 上它的 `sha256sum` 与笔记本一致。

**结果怎么回到 repo**：`env/*`、`results/stage0/*` 在 indus 上生成。推荐 `rsync -a indus:~/ee451/EE451_project/{env,results/stage0} <本地 repo>/`
拉回笔记本，在笔记本上提交（推送仍需团队同意）。不在 indus 上直接推送，避免两边各自提交产生分叉。

### T3（0.1）项目 venv

**推荐：新建 `~/ee451/venv`，但按 `~/ee451_serving/venv` 的 freeze 精确复刻 vLLM 依赖闭包；`~/ee451_serving/venv` 保持只读，作为参照和回退。**

理由：

1. 本项目还要装 `pyyaml`、`pytest`、`pandas`、`scipy`、`matplotlib`（以及可选的 `datasets`），往所有者自己实验用的 venv 里装包可能升级/降级
   它的依赖，等于"干扰已有的东西"（§6a 规则 3 的精神）。
2. 复刻 freeze 能保证 vLLM 0.31.0、torch、FlashInfer、triton、transformers 与这台机器上已经跑通过的组合逐版本一致；
   直接 `uv pip install vllm==0.31.0` 让解析器自己选，torch/FlashInfer 的小版本可能不同，0.4 出偏差时就多了一个解释不清的变量。
3. venv 与 clone 并列、由我们完全控制，`env/requirements.lock.txt` 能在别的机器上重建；所有者以后改动他的 venv 也不影响我们。
4. uv 有缓存，下载量约 3–5 GB（torch + CUDA 运行库），venv 落盘约 10–12 GB，773 GB 余量足够。

**步骤**（全程 `CUDA_VISIBLE_DEVICES=""`）：

```
cd ~/ee451/EE451_project && mkdir -p env
uv pip freeze --python ~/ee451_serving/venv/bin/python > env/reference_freeze_ee451_serving.txt
PYVER=$(~/ee451_serving/venv/bin/python -c 'import sys;print("%d.%d.%d"%sys.version_info[:3])')
uv venv --python "$PYVER" ~/ee451/venv
```

检查 `env/reference_freeze_ee451_serving.txt`：

- `vllm==0.31.0` 必须在里面。若是 `vllm @ file://...` 或 `git+...`（本地 wheel / 源码装的），停下来记录，改走回退方案 B。
- torch 行若带本地版本号（如 `torch==2.x.y+cu130`），安装时加 PyTorch 对应的 index：
  `--extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match`（cu 号以 freeze 里的为准）。
- 删掉 `-e` 行和指向 `~/ee451_serving` 的本地路径行（如有），记录删了哪些。

```
uv pip install --python ~/ee451/venv/bin/python -r env/reference_freeze_ee451_serving.txt [上面的 index 参数]
uv pip install --python ~/ee451/venv/bin/python --constraint env/reference_freeze_ee451_serving.txt \
    pyyaml pytest pandas scipy matplotlib
uv pip freeze --python ~/ee451/venv/bin/python > env/requirements.lock.txt
```

第二条用 `--constraint`，保证追加的包不能改动参照闭包里任何包的版本；解析不出来就报错，不允许放宽约束。

**验收**（T3 通过的条件）：

1. `comm -12` 两份 freeze 的包名交集上，版本逐个相同（脚本：按 `name==version` 解析，大小写和 `-`/`_` 归一化后比较），差异为空。
2. `CUDA_VISIBLE_DEVICES="" ~/ee451/venv/bin/python -c "import vllm, torch, fastapi, uvicorn, httpx, yaml, numpy, scipy, pandas, matplotlib, pytest; print(vllm.__version__)"` 输出 `0.31.0`。
3. `~/ee451/venv/bin/vllm --version` 输出 `0.31.0`。
4. `~/ee451/venv/bin/vllm bench serve --help=all >/dev/null 2>&1 || ~/ee451/venv/bin/vllm bench serve --help >/dev/null` 成功（0.5 要用）。
   若 0.31.0 的 `vllm bench` 需要额外依赖（报缺 `pandas`/`datasets` 之类），在 `--constraint` 下补装并更新 lock。

**回退方案 B**（复刻失败且一小时内解决不了时）：vLLM worker 和 `vllm bench` 直接用 `~/ee451_serving/venv/bin/vllm`（只读使用，绝不往里装包）；
router、load_gen、analysis、pytest 用一个不含 vLLM 的小 venv `~/ee451/venv-tools`（它们都不 import vllm）。`env/versions.txt` 同时记录
两份 freeze 并注明哪个进程用哪个。这时每次批次开始都要重新算 `~/ee451_serving/venv` freeze 的 sha256 写进 `gate/`，以便发现所有者改过它。
走 B 方案要在"未决问题"里报给团队。

**关于 CUDA**：vLLM 0.31.0 的 wheel 按 CUDA 13.0 构建（README 记录的要求），indus 驱动 595.99.02 支持到 CUDA 13.2，向前兼容，无需安装 toolkit。
FlashInfer 的 JIT 需要 `nvcc`：`CUDA_HOME` 取 T1 中 serve.sh 用的值；serve.sh 没设时，优先选 `/usr/local/cuda-13.0`（若存在），否则 T1 找到的
13.x 目录。`nvcc` 主版本必须是 13，否则记录并在 G1 首次启动时重点看 JIT 报错。`CUDA_HOME` 写进 `env/vllm_flags.env`。

### T4（0.1）下载 Qwen/Qwen3-8B（无 GPU）

- 大小：BF16 safetensors 约 16.4 GB（5 个分片）加 tokenizer/config。模型是公开的，不需要 token。
- 位置：现有 HF cache（T1 确认的路径）。
- 磁盘：下载前 `df` 剩余必须 ≥ 100 GB（当前 773 GB）。本阶段总新增约 35–40 GB（模型 16.4 + venv 10–12 + uv 缓存 5–10 + vLLM/FlashInfer 编译缓存 < 2），
  完成后根分区约 90% 使用率。超过 95% 是红线：这是共享盘，会影响别人，届时停下来报告。
- 在自己的 tmux 会话里下载（断线不中断）：

```
tmux new-session -d -s ee451_dl
tmux send-keys -t ee451_dl 'export CUDA_VISIBLE_DEVICES=""; ~/ee451/venv/bin/hf download Qwen/Qwen3-8B 2>&1 | tee ~/ee451/dl_qwen3_8b.log' Enter
```

  `hf` 不存在时用 `~/ee451/venv/bin/huggingface-cli download Qwen/Qwen3-8B`（先 `--help` 确认哪个可用）。
- 下载后验证（CPU 即可）：

```
SNAP=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/* | head -1); echo "$SNAP"
ls -la "$SNAP"; du -shL "$SNAP"                                  # 5 个 model-0000X-of-00005.safetensors，总计约 16.4 GB
CUDA_VISIBLE_DEVICES="" ~/ee451/venv/bin/python -c "
import json,sys; c=json.load(open(sys.argv[1]+'/config.json'))
print({k:c.get(k) for k in ['num_hidden_layers','num_attention_heads','num_key_value_heads','head_dim','torch_dtype','max_position_embeddings']})
from transformers import AutoTokenizer; t=AutoTokenizer.from_pretrained('Qwen/Qwen3-8B')
print(len(t('0123456789'*100)['input_ids']))" "$SNAP"
```

  通过标准：`num_hidden_layers=36, num_key_value_heads=8, head_dim=128, torch_dtype=bfloat16`；数字串 1000 位 → 1000 个 token
  （1 位数字 = 1 token 是整个负载设计的前提）。由此每 token KV = 36 × 8 × 128 × 2 (K,V) × 2 B = 147 456 B = 144 KiB，T11 用它做 KV 容量的合理性检查。
- 记录 snapshot 目录名（即 revision commit sha）到 `env/versions.txt`；`env/vllm_flags.env` 里设 `MODEL_REVISION=<sha>` 并在启动参数加 `--revision`，
  运行时设 `HF_HUB_OFFLINE=1`，避免启动时联网、避免远端更新改变权重。
- 下载完成后 `tmux kill-session -t ee451_dl`（只杀自己创建的这个）。

### T5（0.1）`env/versions.txt`（无 GPU）

新建 `tools/collect_env.sh`（bash，`set -euo pipefail`，开头 `export CUDA_VISIBLE_DEVICES=""`），输出到 `env/versions.txt`，分节如下
（每节以 `## <名字>` 开头，便于 `meta.json` 只摘录其中几行，并对整个文件算 sha256）：

```
## meta
date_utc, hostname, user, git_commit (git rev-parse HEAD), git_dirty (git status --porcelain | wc -l)
## os
/etc/os-release 的 PRETTY_NAME, uname -r, ldd --version | head -1, nproc, lscpu 的 Model name/Socket(s)/NUMA node(s), free -g 的 Mem 行
## python
venv 路径, python -V, uv --version
## key_packages
vllm, torch, torch.version.cuda, torch.backends.cudnn.version()（CPU 上可读）, triton, flashinfer-python, transformers, tokenizers,
xformers(若有), fastapi, uvicorn, httpx, numpy, scipy, pandas, pyyaml, pytest, matplotlib   —— 每行 name==version
## cuda_toolkit
CUDA_HOME, nvcc --version 的 release 行
## driver
nvidia-smi 头部的 Driver Version / CUDA Version
## gpus
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,vbios_version,memory.total,persistence_mode,compute_mode,ecc.mode.current,power.limit,power.default_limit,power.max_limit,clocks.max.sm,clocks.max.memory,pcie.link.gen.max,pcie.link.width.max --format=csv
## gpu_q_summary
nvidia-smi -q 中以下字段（每张卡）：Product Name, Product Architecture, VBIOS Version, Persistence Mode, Compute Mode, MIG Mode,
ECC Mode (Current), Power Limit 各项, Max Clocks, Applications Clocks, Clocks Event Reasons。**剔除 Serial Number 和 Board Part Number**
## model
repo Qwen/Qwen3-8B, revision <snapshot sha>, 路径, 总大小
## vllm_flags
cat env/vllm_flags.env（T7/T8 定稿后重跑本脚本更新这一节）
## pip_freeze
uv pip freeze --python ~/ee451/venv/bin/python 全文
```

- `--query-gpu` 字段名以 `nvidia-smi --help-query-gpu` 为准；不认识的字段删掉并在文件里注明，不要让整个脚本失败。
- 只读：`nvidia-smi` 查询不算用 GPU（§6a 规则 2）。
- `env/versions.txt` 在 T8 定下 `env/vllm_flags.env` 之后**重跑一次**定稿；此后任何包或参数变化都要重跑并提交，`meta.json` 里记它的 sha256。
- RTX 6000 Ada 在 ECC 打开时显存显示约 46 GB，关闭时 49140 MiB；查询结果是 49140 MiB，说明 ECC 关闭。这是系统设置，**只记录不改**。
  L40S 通常 ECC 打开（约 46 GB 可用）。这意味着 indus 每卡可给 KV 的显存比 L40S 多约 2.7 GB（0.90 × 3 GB），KV 容量会比原计划的
  "16–18 万 token"高约 2 万（T11 的合理区间据此放宽）。

### T6（0.2）GPU 选择与 `env/topology.txt`（无 GPU，只读查询）

"申请节点"改为"确认卡空闲并固定卡号"。新建 `tools/collect_topology.sh`，输出 `env/topology.txt`：

```
## when
date -u, uptime
## gpus
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,memory.used,memory.total,utilization.gpu --format=csv
## compute_apps
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
## topo
nvidia-smi topo -m
## numa
lscpu | grep -E 'NUMA|Socket|Core|Thread'; numactl -H 2>/dev/null || echo "numactl not installed"
## pcie
nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max --format=csv
## selection
target_gpus: 0,1,2
target_uuids: <uuid0>,<uuid1>,<uuid2>
numa_node_of_targets: <从 topo 的 NUMA Affinity 列读>
cpu_affinity_of_targets: <从 topo 的 CPU Affinity 列读>
idle_at_selection: yes/no（每张目标卡：无 compute 进程、memory.used ≤ 1024 MiB、utilization 0）
```

规则：

- **默认 GPU 0、1、2**（§6a）。任何一张不空闲 → 停下来报告，不换卡；由用户决定等还是换（换卡要改 `env/topology.txt` 的 selection 并在申请原文里写明）。
- **用 UUID 固定卡**：CUDA 默认的设备编号顺序是 `FASTEST_FIRST`，不保证与 `nvidia-smi` 的编号一致。所有启动命令设 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，
  并且 `CUDA_VISIBLE_DEVICES=<UUID>`（而不是 `0/1/2`），启动后再用 compute-apps 核对 PID 落在哪个 UUID 上（T8/T11）。
- 每个 worker 是 TP = 1、互相独立，卡间拓扑（PIX/PXB/NODE/SYS）不影响单个 worker 的 TTFT，阶段 0 不据此选卡。记录它是为了：
  (1) "两组并行占 6 卡"的未决问题——两组若分在两个 NUMA 节点，CPU 和内存带宽的争用会小一些；
  (2) 以后若要把 router/load_gen 绑到目标卡所在 NUMA 节点（`numactl --cpunodebind`），这里有依据。阶段 0 不绑核，列为未决问题。
- G1/G2 开始前由 `gpu_gate.sh pre` 再查一次（3.0.3 第 4 条），`env/topology.txt` 只代表选卡那一刻。

### T7 支撑脚本（笔记本上写，indus 上 `--dry-run` 验证；无 GPU）

#### T7.1 `env/vllm_flags.env`（worker 参数的唯一来源）

```
MODEL=Qwen/Qwen3-8B
MODEL_REVISION=<T4 的 snapshot sha>
GPU_MEM_UTIL=0.90                 # 与 run_router.sl 一致
MAX_NUM_BATCHED_TOKENS=<T8 定>    # 见 T8.2：取 0.31.0 在本卡上的默认生效值并显式写死
ENABLE_PROMPT_TOKENS_DETAILS=<0|1，T8.3 定>
EXTRA_FLAGS=""                    # T8 发现需要的其他参数，逐条注释原因
CUDA_HOME=<T3 定>
HOST=127.0.0.1
BASE_PORT=8001
VLLM_BIN=/home/<user>/ee451/venv/bin/vllm     # 方案 B 时指向 ~/ee451_serving/venv/bin/vllm
```

拼出的启动命令（`workers.sh` 内部）：

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 \
PATH=$CUDA_HOME/bin:$PATH CUDA_HOME=$CUDA_HOME \
$VLLM_BIN serve $MODEL --revision $MODEL_REVISION --host 127.0.0.1 --port <port> \
    --gpu-memory-utilization $GPU_MEM_UTIL --enable-prefix-caching \
    --max-num-batched-tokens $MAX_NUM_BATCHED_TOKENS \
    [--enable-prompt-tokens-details 若为 1] --seed 0 $EXTRA_FLAGS
```

- `--host 127.0.0.1`：vLLM 默认监听 0.0.0.0 且不带鉴权，共享机器上别人能往我们的 worker 发请求，污染 cache 和计时；只监听本机。
  `real_ttft.py` 写的是 `localhost`，T8 里检查 `getent hosts localhost` 先解析到 127.0.0.1（若先到 `::1`，记录首个连接的额外耗时，必要时让脚本用 `127.0.0.1`）。
- `--disable-log-requests` 在 0.31.0 已移除（`run_router.sl` 注释），不要加。
- 其余参数（`max_model_len`、`max_num_seqs`、block size 等）用默认值，但 T8 要把启动日志里的生效值抄进 `results/stage0/G1/effective_config.txt`。

#### T7.2 `scripts/gpu_gate.sh`

```
gpu_gate.sh pre  --uuids U1[,U2,...] --ports 8001[,...] --out DIR    # 3.0.3 第 4、5 条；不满足退出码 1，并打印原因
gpu_gate.sh post --uuids ...           --out DIR                    # 记录 post_*；检查目标卡上已无本批次 PID，显存回到 ≤ pre 值 + 512 MiB
gpu_gate.sh monitor --uuids ... --ours PIDFILE_GLOB --out DIR/monitor.csv --interval 10   # 后台采样，只读
```

- `foreign_pids` = 目标 UUID 上的 compute-apps PID 中，不在本批次 PID 集合里的那些（本批次 PID 集合 = 每个 worker 进程组内全部 PID，见 T7.3）。
- 注意 `nvidia-smi` 显示的 GPU 进程是 vLLM 的 EngineCore 子进程，不是 `vllm serve` 主进程，所以必须用整个进程组的 PID 集合来比对。
- 非 root 用户的 `nvidia-smi` 可能看不到别人进程的 PID，所以同时用 `memory.used` 和 `utilization.gpu` 做第二道判断。

#### T7.3 `scripts/workers.sh`

```
workers.sh start  --gpus U1,U2,U3 --run-dir DIR [--timeout 900]   # 端口 = BASE_PORT + 序号
workers.sh stop   --run-dir DIR                                     # 只停 DIR/pids/ 里记录的进程组
workers.sh status --run-dir DIR
--dry-run                                                           # 只打印命令和将写的文件，不启动/不发信号
```

start 的算法：

```
for i, uuid in enumerate(gpus):
    port = BASE_PORT + i
    setsid bash -c 'echo $$ > DIR/pids/worker<port>.pid; exec <启动命令>' \
        > DIR/logs/vllm<port>.log 2>&1 < /dev/null &
    # 用 bash -c 写 $$ 再 exec：无论 setsid 是否 fork，pid 文件里都是新会话首进程（= 进程组号 PGID）的 PID
    记录 DIR/pids/worker<port>.meta: pgid, uuid, port, user, lstart (ps -o lstart= -p), cmdline (/proc/<pid>/cmdline 的 sha256), t_launch
for each worker: wait_up(port, pgid, timeout)
    每 5 s：进程组已无进程 → FATAL，打印日志尾 30 行，对其他已启动的 worker 执行 stop，退出 1
            curl -sf http://127.0.0.1:<port>/health 成功 → 记录 t_healthy - t_launch，返回
    超时 → 同 FATAL
健康后：记录进程组内全部 PID（ps -o pid= -g <pgid>）到 DIR/pids/worker<port>.members
        核对：nvidia-smi compute-apps 中属于该进程组的 PID 都在 uuid 上，且不在其他 UUID 上；否则 FATAL（说明卡号映射错了）
```

stop 的算法：

```
for each DIR/pids/worker*.meta:
    核对 pgid 仍存在，且 ps -o user=,lstart=,cmd= -p <pgid> 与 meta 一致（防 PID 复用）；不一致 → 不发信号，报告
    kill -TERM -- -<pgid>
    最多等 60 s（每 2 s 查 kill -0 -- -<pgid>）
    仍在 → kill -KILL -- -<pgid>，再等 10 s
    再核对 .members 里的每个 PID 都已不存在；有残留只报告，不扩大范围去杀
记录 t_stop_s；之后由 gpu_gate.sh post 检查显存释放
```

- 进程组是我们用 `setsid` 亲手建的，组内全部是我们启动的进程及其子进程，按组发信号符合"只杀自己启动的 PID"。
  vLLM 的子进程默认留在父进程的进程组里；T8 第一次启动后用 `ps -o pid,pgid,ppid,cmd -g <pgid>` 和 compute-apps 核对这一点，
  若 EngineCore 不在组内（vLLM 自己调用了 setsid/setpgrp），把子进程 PID 逐个记进 `.members` 并在 stop 中对它们逐个 TERM/KILL（仍然只限记录在案的 PID）。
- 先 TERM 后 KILL：直接 KILL 主进程会让 EngineCore 成为孤儿继续占显存。
- `workers.sh` 设计成 3.1 的 `scripts/run_one.sh` 可以直接 `source` 或调用（同一套启停、同一个 flags 文件），避免两套逻辑。

#### T7.4 `tools/stage0/kv_capacity.py`

```
python tools/stage0/kv_capacity.py --log DIR/logs/vllm8001.log [--metrics-url http://127.0.0.1:8001/metrics] --out JSON
```

按顺序尝试，记录用了哪一种（`source` 字段）：

1. 日志正则 `GPU KV cache size:\s*([\d,]+)\s*tokens`（vLLM V1 引擎的格式；以 T1 在 `server.log` 中看到的原文为准修正）。
2. 日志里的 block 数：`num_gpu_blocks[=:\s]+(\d+)` 或 `# GPU blocks:\s*(\d+)`，乘以 block size（日志/配置里的 `block_size`，默认 16）。
3. `/metrics` 中 `vllm:cache_config_info{...}` 这一行的标签 `num_gpu_blocks` × `block_size`（假设 0.31.0 仍导出这个 gauge；`curl -s .../metrics | grep cache_config` 验证）。
4. 以上都没有：日志里的 `Maximum concurrency for <L> tokens per request: <x>x`，容量 ≈ L × x（只作估计，`source=concurrency_estimate`，必须报告）。

输出 `{"port":8001,"kv_capacity_tokens":int,"source":str,"raw_line":str,"block_size":int|null,"num_gpu_blocks":int|null}`。
1 和 3 同时可用时两者都算，不一致（差 > 1 个 block）时记 warning。

#### T7.5 `tools/stage0/check_cached_tokens.py`（也可以用 T8.3 的 curl 原样做）

```
python tools/stage0/check_cached_tokens.py --url http://127.0.0.1:8001/v1/completions --n 8192 --seed 0 --out JSON
```

生成固定 seed 的 n 位数字串，同一 prompt 串行发两次（流式、`max_tokens=1`、`stream_options.include_usage=true`），
原样保存每次的**最后一个带 usage 的 SSE data 行**，并给出判定（标准见 T8.3）。关键：区分 `prompt_tokens_details` 为 `null`/缺失 与 `cached_tokens == 0`——
现有 `real_ttft.py` 把两者都记成 0，这正是要排除的情况。

#### T7.6 dry-run 验收

在 indus 上（不申请 GPU）：`scripts/workers.sh start --gpus <uuid0> --run-dir /tmp/x --dry-run` 打印完整命令，人工核对参数、UUID、端口、`--host`；
`scripts/gpu_gate.sh pre --uuids <uuid0> --ports 8001 --out results/stage0/dryrun` 能跑（它只读），产出 `pre_*` 文件。
`bash -n` 检查所有脚本语法；`shellcheck`（若可用）无 error。

### T8（0.3a，批次 G1）单 worker 启动、参数定稿、`cached_tokens` 验证

前置：T1–T7 完成；**G 协议第 1–4 步**（申请原文见 3.0.4 G1，得到明确同意，pre 检查通过）。
整个 G1 在 tmux 会话 `ee451_s0` 中执行，批次目录 `results/stage0/G1/`。批次开始先写 `gate/git.txt`，并启动 `gpu_gate.sh monitor`。

**T8.1 卡号映射确认**（G1 内第一个动作，约 10 秒）

```
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid0> ~/ee451/venv/bin/python -c \
  "import torch; print(torch.cuda.device_count(), torch.cuda.get_device_name(0))"
```

通过：输出 `1 NVIDIA RTX 6000 Ada Generation`。

**T8.2 首次启动，确定 `MAX_NUM_BATCHED_TOKENS`**

原因：`ttft_8b_13955170.txt` 的启动命令没有存档（README 提到的 `smoke.sl` 不在 repo 里），`run_router.sl` 没有设 `--max-num-batched-tokens`，
所以 profile 最可能是在 vLLM 0.31.0 的**默认值**下测的。chunked prefill 的块大小会影响长 prompt 的 TTFT 和并发下的行为，
所以按"复现 profile 当时的条件"来固定：先用默认值启动一次读出生效值，再把它显式写死。

1. 临时令 `MAX_NUM_BATCHED_TOKENS` 为空（`workers.sh` 支持空值时不传该参数），`ENABLE_PROMPT_TOKENS_DETAILS=0`，`workers.sh start --gpus <uuid0> --run-dir results/stage0/G1/run1 --timeout 900`。
   首次启动含编译，允许最长 15 分钟。
2. 从日志读生效值：`grep -n -E 'non-default args|max_num_batched_tokens|max_num_seqs|max_model_len|enable_prefix_caching|chunked|block_size' logs/vllm8001.log`，
   全部抄进 `results/stage0/G1/effective_config.txt`。
3. `MAX_NUM_BATCHED_TOKENS = 日志中的 max_num_batched_tokens 生效值`，写进 `env/vllm_flags.env`（注释："0.31.0 在 RTX 6000 Ada 上的默认值，为与 L40S profile 条件一致而固定"）。
   - 日志里找不到 → 用 `vllm serve --help=all | grep -i -A3 max-num-batched-tokens` 看默认说明；仍无法确定就用 T1 里 `server.log` 的值并标注假设，报告给用户。
   - 若生效值明显异常（例如等于 `max_model_len`，意味着关掉了 chunked prefill），照样固定，但写进未决问题。
4. 同时用 T7.4 读出 KV 容量（单卡第一次读数）。

**T8.3 `cached_tokens` 是否需要 `--enable-prompt-tokens-details`**

先在不用 GPU 的阶段（T3 之后）做两件事，结果写进 `results/stage0/T8_flag_check.txt`：

```
CUDA_VISIBLE_DEVICES="" ~/ee451/venv/bin/vllm serve --help=all 2>/dev/null | grep -n -i -A3 'prompt-tokens' \
  || CUDA_VISIBLE_DEVICES="" ~/ee451/venv/bin/vllm serve --help 2>/dev/null | grep -n -i -A3 'prompt-tokens'
grep -rn "enable_prompt_tokens_details" $(~/ee451/venv/bin/python -c "import vllm,os;print(os.path.dirname(vllm.__file__))")/entrypoints | head -20
```

第一条看参数是否存在、默认值是什么（假设名字仍是 `--enable-prompt-tokens-details`，默认关闭）；第二条看流式 completions 路径里是否用它决定
是否填 `prompt_tokens_details`。参数不存在 → 在源码里 `grep -rn "cached_tokens" .../entrypoints` 找替代条件，写进文件。

G1 里的实测（worker 刚启动、cache 为空，不带该参数）。准备请求体（在 indus 上生成，不经过网络传输 prompt）：

```
~/ee451/venv/bin/python -c "
import json, random; random.seed(0)
p = ''.join(random.choices('0123456789', k=8192))
json.dump({'model':'Qwen/Qwen3-8B','prompt':p,'max_tokens':1,'stream':True,
           'stream_options':{'include_usage':True}}, open('results/stage0/G1/req8k.json','w'))"
for k in cold hot; do
  curl -sN http://127.0.0.1:8001/v1/completions -H 'Content-Type: application/json' \
       -d @results/stage0/G1/req8k.json | grep '"usage"' | tail -1 | tee results/stage0/G1/usage_$k.txt
done
```

**通过标准**（两条都满足）：

- `usage_cold.txt`：`"prompt_tokens":8192`，且 `"prompt_tokens_details":{"cached_tokens":0}`（字段存在且为整数 0；`null` 或缺失算不通过）。
- `usage_hot.txt`：`"prompt_tokens":8192`，`"cached_tokens":8176`（= 8192 − 16，与 L40S profile 中 `hot_cached = n − 16` 一致；若 block size 不是 16，
  按 `n − block_size` 判定并记录）。

分支：

- 不带参数就通过 → `ENABLE_PROMPT_TOKENS_DETAILS=0`，但在 `env/vllm_flags.env` 注释里写明"0.31.0 默认已返回，见 results/stage0/G1/usage_*.txt"。
  **建议仍设为 1**（若参数存在），作为防御：以后有人换版本时不会静默变 0。由执行 agent 选择并记录理由；默认取"设为 1"。
- `prompt_tokens_details` 为 `null`/缺失 → `ENABLE_PROMPT_TOKENS_DETAILS=1`，`workers.sh stop`，用定稿参数重启（这次 `MAX_NUM_BATCHED_TOKENS` 已显式传入），
  换一个新 prompt（`random.seed(1)`，避免"冷"请求其实命中）重复上面两次请求，必须通过。
- 带参数仍不通过 → 停止 G1 剩余步骤里依赖 `cached_tokens` 的判定（0.4 的 `hot_cached` 列），继续做 TTFT 部分，并作为阻塞问题报告
  （约定 §4 的 CSV 和 E2/E3 的命中率全依赖这个字段）。

**T8.4 用定稿参数重启**

无论 T8.3 走哪个分支，0.4/0.5 都必须在**定稿后的 `env/vllm_flags.env`** 启动的 worker 上测：`stop` → `start --run-dir results/stage0/G1/final`。
记录这次（编译缓存已暖）的启动耗时 `t_healthy_s`，再读一次 KV 容量，应与 T8.2 的读数相同（参数里只有 `--enable-prompt-tokens-details` 可能不同，不影响容量）。
`getent hosts localhost` 的结果也记在这里。

### T9（0.4，批次 G1）在 indus 上复现 `ttft_8b_13955170.txt`

前置：T8.4 的 worker 在 GPU 0 上健康，cache 为空。用 HEAD 上的 `real_ttft.py`（不带参数，它固定打 `http://localhost:8001`）。

```
for r in 1 2; do
  ~/ee451/venv/bin/python real_ttft.py | tee results/stage0/G1/ttft_8b_indus_run$r.txt
done
```

每轮 1 个预热 + 5 个长度 × 5 次 × (冷 + 热) = 51 个请求，冷请求总计约 14 s，整轮 < 1 分钟。两轮之间不重启（每次都用新随机 prompt，冷请求仍是冷的）。
若 `04` T9 已合入，不带参数的输出格式完全相同；可另跑一次 `--out` 存长表，非必须。

同时采集时钟/功率状态（只读），用于排查偏差来源：在两轮期间后台跑
`nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active --format=csv -l 1 -i <uuid0> > results/stage0/G1/clocks.csv`（G1 结束前停掉这个采样进程，它也记入本批次 PID）。

**比对**：新建 `tools/stage0/compare_profile.py`：

```
python tools/stage0/compare_profile.py --ref ttft_8b_13955170.txt \
    --new results/stage0/G1/ttft_8b_indus_run1.txt results/stage0/G1/ttft_8b_indus_run2.txt \
    --cost-model configs/cost_model_v0.yaml --out results/stage0/G1/profile_compare.md
```

（`configs/cost_model_v0.yaml` 若此时还没合入，就用约定 §1 的系数内联计算，结果相同。）

算法：

```
对每个 n ∈ {1024, 2048, 4096, 8192, 16384}，对 cold、hot 各自：
    ref  = median(参照文件中该 n 的 5 个值)
    newk = median(第 k 轮中该 n 的 5 个值)，k = 1, 2
    new  = mean(new1, new2)
    dev  = (new - ref) / ref
    noise = |new1 - new2| / new
    v0   = prefill_ms(n, 0)（cold）或 prefill_ms(n, hot_cached)（hot）；记录 (new - v0)/v0
另检查：每行 tokens == n；cold_cached == 0；hot_cached == n - 16（T8.3 不通过时跳过并注明）
```

参照值（从 `ttft_8b_13955170.txt` 算出的中位数，供人工核对；±5% 区间）：

| n | cold 中位 (ms) | cold ±5% | hot 中位 (ms) | hot ±5% | v0 预测 cold / hot |
|---|---|---|---|---|---|
| 1024 | 77.3 | 73.4–81.2 | 29.7 | 28.2–31.2 | 75.5 / 29.8 |
| 2048 | 148.1 | 140.7–155.5 | 31.6 | 30.0–33.2 | 149.8 / 31.7 |
| 4096 | 311.1 | 295.5–326.7 | 35.5 | 33.7–37.3 | 309.6 / 35.4 |
| 8192 | 679.1 | 645.1–713.1 | 42.8 | 40.7–44.9 | 674.7 / 42.7 |
| 16384 | 1594.4 | 1514.7–1674.1 | 57.2 | 54.3–60.1 | 1585.9 / 57.5 |

**判定**

- 有效性前提：G1 未被判 `disturbed`；两轮的 `noise` 在所有 10 个格子里 ≤ 2%（L40S 文件里同一格 5 次的离散度：冷 < 1%，热约 3%（1024 热 29.4–30.4），
  所以热格子的 noise 门槛放宽到 4%）。不满足 → 不下结论，记录，另行申请 `S0-G1-retry`。
- **PASS（系数沿用）**：10 个格子的 `|dev| ≤ 5%` 全部满足。
- **FAIL（换成 indus profile）**：任何一个格子 `|dev| > 5%`。

在宣布 FAIL 之前先排查三个与 GPU 型号无关的原因（排查本身不需要额外 GPU 时间，都在已采集的数据里）：

1. `clocks.csv` 里 `clocks_event_reasons` 是否出现功率/温度降频（RTX 6000 Ada 的功耗上限 300 W，L40S 是 350 W——据公开规格，未在本机核实；`env/versions.txt` 里有实测的 `power.limit`）。
   出现了也照样判 FAIL（这就是这台机器的真实情况），但要在 PROGRESS 里写明原因。
2. `effective_config.txt` 里的 `max_num_batched_tokens` 是否可能与 CARC 那次不同。CARC 作业 13955170 的 vLLM 日志如果还能找到（CARC home 里的
   `*_13955170.out/err`），请队员取回，比对 `non-default args`——这是区分"参数不同"和"GPU 不同"的唯一办法（见未决问题）。
3. 是否只是固定开销不同（所有格子的偏差约为同一个毫秒数，而不是同一个比例）：例如 hot 全部偏高约 2–3 ms、cold 在 5% 内。
   这仍然是 FAIL，但要在报告里写明"偏差来自固定开销"，因为它对重新拟合的影响只在 `floor_base`。

**两个分支各做什么**

| | PASS：沿用 L40S 系数 | FAIL：indus profile 取代 L40S profile |
|---|---|---|
| 系数文件 | `configs/cost_model_v0.yaml` 保持为实验默认 | v0 原样保留（规则 5）；E0（3.3/3.4）用 `tools/fit_cost_model.py` 对 indus 数据重新拟合，新增系数文件（建议名 `configs/cost_model_indus_v1.yaml`，命名见未决问题），`fit.source` 指向 `results/stage0/G1/ttft_8b_indus_run{1,2}.txt` 和 E0 的并发数据，`fit.gpu: RTX 6000 Ada` |
| profile 文件 | indus 的两轮结果存档在 `results/stage0/G1/`，作为"已复核"的证据 | 同左；**今后拟合与 E4 对照用的 serial profile 改为 indus 的这两份**，`ttft_8b_13955170.txt` 保留在 repo 根目录不动，作为 L40S 参照 |
| E0 | 照常做并发复核；约定规则 5 的 15% 门槛作用于 v0 | E0 的并发 profile（`04` T9 的命令）必做；3.4 的拟合输入 = indus serial profile + 并发数据；规则 5 的 15% 门槛作用于新系数 |
| E1 及以后的实验 YAML | `cost_model: configs/cost_model_v0.yaml` | `cost_model:` 指向新文件；router 的 `COST_MODEL` 默认值仍是 v0（约定 §4 不变），由 YAML/`run_one.sh` 覆盖 |
| E4 / 报告 | 报告 v0 的误差 | 两套系数都报告：v0（L40S 拟合，在 indus 上的误差，本身就是一个结果）和新系数；`06` 的"不均衡度"仍用 v0 作统一尺子（`06` R7 已说明 v0 空载偏差 > 5% 时绝对值会偏、比值影响小） |
| 之前已产生的东西 | 无变化 | E0 完成新系数之前，P6/P9 的任何真机运行都标注"v0 系数（未在 indus 校准）"，不进报告 |
| 记录 | PROGRESS：PASS、10 格偏差表、noise | PROGRESS：FAIL、偏差表、排查结论、"E0 必须重新拟合"的待办 |

两个分支都**不改** `configs/cost_model_v0.yaml` 的任何系数，也不改 `fake_worker.py` 里那份拷贝。

### T10（0.5，批次 G1）用 vLLM 官方 benchmark CLI 校验计时

目的：证明我们的计时方式（httpx 流式、首个 `data:` 行）测到的 TTFT 与官方工具一致（偏差 ≤ 10%），使 load_gen 的数字可信。
同一个 worker（T8.4 的），紧接着 T9 做。

**先确认命令形态（不用 GPU，T3 之后做）**：

```
CUDA_VISIBLE_DEVICES="" ~/ee451/venv/bin/vllm bench serve --help=all 2>/dev/null | \
  grep -n -E -- '--(backend|base-url|endpoint|dataset-name|random-input-len|random-output-len|random-range-ratio|random-prefix-len|num-prompts|max-concurrency|request-rate|ignore-eos|seed|save-result|save-detailed|result-dir|result-filename|percentile-metrics|metric-percentiles|num-warmups|tokenizer)'
```

假设（以 help 为准修正）：子命令是 `vllm bench serve`（旧版是 `benchmarks/benchmark_serving.py`）；`--backend vllm` 走 `/v1/completions` 流式；
random 数据集的 `--random-prefix-len` 是所有请求共享的前缀，`--random-input-len` 是每个请求各自随机的部分；`--random-range-ratio 0` 表示定长。

**让两边可比的设计**

| 维度 | 我们（`real_ttft.py`） | 官方（`vllm bench serve`） | 处理 |
|---|---|---|---|
| 并发 | 严格串行 | `--max-concurrency 1 --request-rate inf` | 都是一个接一个，排除排队 |
| 输入长度 | n 位数字 = n token | 随机 token id 解码成文本 | 计算量只取决于 token 数；用 `--save-detailed` 里的 `input_lens` 核对实际长度，均值偏离目标 > 1% 就调 `--random-input-len` 重跑 |
| 输出 | `max_tokens=1` | `--random-output-len 1 --ignore-eos` | 相同 |
| 冷 | 每次新随机 prompt | `--random-prefix-len 0`，每个请求随机 | 都不命中 |
| 热 | 同一 prompt 第二次，命中 n − 16 | `--random-prefix-len n−16 --random-input-len 16`，丢掉第一个请求 | 都是"命中 n−16、算 16 个"；用 `/metrics` 的 prefix cache 计数器在 bench 前后的差值核对命中（期望命中 token ≈ 20 × (n − 16)） |
| 计时 | 发请求 → 首个 `data:` 行 | 官方 TTFT（发请求 → 首个非空 chunk） | 定义一致；`max_tokens=1` 时首个 chunk 就是那个 token |
| 预热 | 第一个请求丢弃 | `--num-warmups 1`（若有），否则丢掉第一个 | 相同 |

**命令**（n ∈ {2048, 8192, 16384}；冷热各一组，共 6 组）：

```
B=results/stage0/G1/bench
# 冷
vllm bench serve --backend vllm --base-url http://127.0.0.1:8001 --endpoint /v1/completions \
  --model Qwen/Qwen3-8B --tokenizer Qwen/Qwen3-8B \
  --dataset-name random --random-input-len $n --random-prefix-len 0 --random-output-len 1 --random-range-ratio 0 \
  --ignore-eos --num-prompts 21 --max-concurrency 1 --request-rate inf --seed 0 \
  --percentile-metrics ttft --metric-percentiles 50,90,99 \
  --save-result --save-detailed --result-dir $B --result-filename cold_$n.json
# 热
...同上，但 --random-input-len 16 --random-prefix-len $((n-16)) --result-filename hot_$n.json
```

每次 bench 前后各 `curl -s http://127.0.0.1:8001/metrics | grep -E '^vllm:(gpu_)?prefix_cache_(queries|hits)_total'` 存到 `$B/metrics_{before,after}_<name>.txt`。

**顺序**：T9 第 1 轮 → 6 组 bench → T9 第 2 轮。用前后两轮 `real_ttft` 夹住 bench，排除这段时间内的漂移（T9 的两轮正好复用）。

**比对**：`tools/stage0/compare_bench.py --ours results/stage0/G1/ttft_8b_indus_run{1,2}.txt --bench $B/*.json --out results/stage0/G1/bench_compare.md`：

```
对每个 (mode, n)：ours = T9 中该格的 new（两轮中位数的均值）
                 bench = median(detailed ttfts 去掉第 1 个) × 1000（若单位是秒）
                 dev = (ours − bench) / bench
通过：6 个格子 |dev| ≤ 10%
```

不通过时的排查（按顺序）：`input_lens` 是否偏离；hot 组的 `/metrics` 命中差值是否接近期望（random token 在前缀与随机部分边界处重新分词，
命中可能少一个 block，这时 hot 的 bench 值会偏高几毫秒）；bench 的 TTFT 是否包含了连接建立（它用 aiohttp，连接复用策略可能不同）。
排查后仍不通过，按约定规则 7"同一关口连续两次修复仍不通过"报告给人。

**可选 0.5b**（不在 G1 内，3.1 打通后做）：新 `load_gen.py` 直连单个 worker（`--url http://127.0.0.1:8001/v1/completions`）跑一个 Poisson 负载，
与 `vllm bench serve --request-rate R --burstiness 1.0` 同速率、同长度比较 P50/P90（两边序列不同，只比分布，门槛同为 10%）。
这才是原计划字面上的"与 load_gen 一致"；阶段 0 时 load_gen 还没重写，所以先用计时代码相同的 `real_ttft.py` 验证。建议写进 3.1 的验收。

G1 结束：`workers.sh stop`，停掉 `clocks.csv` 采样和 monitor，`gpu_gate.sh post`，写 `gate/gate.json`，在聊天里报告（G 协议第 7–9 步）。

### T11（0.3b，批次 G2）三个 worker：健康、KV 容量、重启耗时

前置：G1 通过（参数已定稿、`env/versions.txt` 已重跑）；**G 协议第 1–4 步**（申请原文 3.0.4 G2）。批次目录 `results/stage0/G2/`。

步骤：

1. `workers.sh start --gpus <uuid0>,<uuid1>,<uuid2> --run-dir results/stage0/G2/cycle1 --timeout 600`（三个同时启动，编译缓存已由 G1 暖好）。
2. 健康：三个 `/health` 都 200；`workers.sh` 已核对每个进程组的 GPU 进程分别落在 uuid0/1/2。
3. 每卡 KV 容量：`kv_capacity.py` × 3 → `results/stage0/G2/kv_capacity.json`（三条记录 + 汇总）。
4. 每个 worker 跑一次 `check_cached_tokens.py --n 8192`（各用不同 seed），三个都要满足 T8.3 的通过标准——确认三卡参数一致。
5. 记录 `/metrics` 中 prefix cache 计数器的名字（0.31.0 的确切名字，`run_router.sl` 的正则同时匹配有无 `gpu_` 前缀）到 `results/stage0/G2/metrics_names.txt`，供 3.1 和 load_gen 使用。
6. 顺带探测 `POST /reset_prefix_cache` 的返回码（只记录，不依赖）：较新的 vLLM 只在设置 `VLLM_SERVER_DEV_MODE=1` 时注册这个接口，预期 404。
   `04` 提议用它代替重启以省时间，这个返回码是团队讨论规则 3 时的事实依据。
7. `workers.sh stop`，记录 `t_stop_s`；`gpu_gate.sh post` 式的中间检查：三卡显存回到启动前水平。
8. 第二个周期 `--run-dir results/stage0/G2/cycle2`：再 start，记录 `t_healthy_s`，再 stop。两个周期的 `max(t_healthy_s) + t_stop_s` 就是每次运行
   "重启全部 worker"的开销 `T_over`，写进 `results/stage0/G2/restart_timing.json`，供 `04` T11 的运行预算替换掉"按 2 分钟估算"。
9. G 协议第 7–9 步。

通过标准：

- 三个 worker 都健康，卡号映射正确，没有 FATAL。
- 三卡 KV 容量**相同**（同型号、同参数，差异 ≤ 1%；不同就记录并检查三卡 `memory.total` 和启动时 `memory.used`——有别人的残留显存会挤掉 KV）。
- 容量在合理区间：按每 token 144 KiB 估算，0.90 × 48 GiB − 权重约 15.3 GiB − 激活/CUDA graph 约 2–4 GiB ≈ 24–26 GiB → 约 17.5–19 万 token；
  考虑到 ECC 关闭多出的显存，接受区间设为 **15–22 万**。落在区间外不算失败，但要在 PROGRESS 里解释（例如日志口径不同），并提醒 E0 的
  `num_docs` 公式会随之变化。原计划"每卡约 20 篇 8K 文档"的说法在 indus 上可能变成约 21–22 篇。
- `T_over` 有两个周期的实测值。

KV 容量**不写进 `configs/`**：E0 第一步以本结果为准回填 `calibration.kv_capacity_tokens`（E0 自己的启动日志若给出不同值，以 E0 为准并说明原因）。

### T12（0.6）`docs/RUNBOOK.md` 大纲

目标读者：有 indus 登录权限、第一次接触本项目的队员。完成标准：在"一次性准备"已完成的前提下，从登录到 3 个 worker 健康 ≤ 30 分钟。
每节给命令、预期输出、预计耗时。

```
# RUNBOOK：在 indus 上运行 EE451 实验

0. 一页速览
   - 30 分钟路线图：登录(2) → 复查(3) → 申请 GPU(等待) → 启动(5–10) → 自检(5) → 停止(2)
   - 最重要的四条规则（原文引用约定 §6a 硬性规则，一字不改）

1. 前提
   1.1 USC VPN；~/.ssh/config 里 `Host indus` 的写法（HostName 由团队私下提供，不写进 repo）
   1.2 账号：用谁的账号登录、能否多人同时用（见未决问题；文档按实际决定写）
   1.3 机器概况：8× RTX 6000 Ada 48 GB、驱动/CUDA、没有 Slurm、共享机器
   1.4 路径表（3.0.2 的表）

2. 共享机器守则（每次都要做）
   2.1 只读查询哪些可以随时做（nvidia-smi、ls、tmux ls、ss -ltn）
   2.2 申请 GPU：模板（3.0.4 G1/G2 的原文），必须写清要跑什么、哪几张卡、多久；一次同意只管一次
   2.3 启动前复查：scripts/gpu_gate.sh pre 的用法与输出解读；卡被占时怎么做（停、报告、不换卡）
   2.4 只清理自己的进程：workers.sh stop；明确列出禁止的命令（pkill、killall、fuser -k、nvidia-smi --gpu-reset、tmux kill-server、sudo）
   2.5 tmux：只用 ee451_* 会话；创建、detach（Ctrl-b d）、重新 attach；不碰别人的会话
   2.6 干扰判定与重跑规则

3. 一次性准备（已做过就跳过；首次约 40–60 分钟，主要是下载）
   3.1 clone repo（三种方式）与之后的更新方式（git pull --ff-only；推送需团队同意）
   3.2 venv：用现成的 ~/ee451/venv；从 env/requirements.lock.txt 重建的命令
   3.3 模型：检查 HF cache 是否已有 Qwen3-8B 的固定 revision；没有时的下载命令
   3.4 自检：import vllm、vllm --version == 0.31.0（CUDA_VISIBLE_DEVICES=""）

4. 每次运行前的检查（约 3 分钟）
   4.1 git pull；git status 必须干净；记录 commit
   4.2 env/vllm_flags.env 是否与 env/versions.txt 中记录的一致
   4.3 磁盘余量、端口、tmux 会话名
   4.4 gpu_gate.sh pre

5. 启动 3 个 worker（5–10 分钟）
   5.1 tmux new -s ee451_run；scripts/workers.sh start --gpus <三个 UUID> --run-dir results/<...>
   5.2 预期日志关键行（加载权重、KV cache size、CUDA graph、Uvicorn running）与各阶段典型耗时（取 G2 的 restart_timing.json）
   5.3 失败时看哪里：logs/vllm800X.log 尾部

6. 自检（约 5 分钟）
   6.1 三个 /health
   6.2 check_cached_tokens.py：冷 0 / 热 n−16 的预期输出样例
   6.3 KV 容量读数应等于 results/stage0/G2/kv_capacity.json
   6.4 nvidia-smi：三个 EngineCore 进程分别在三张目标卡上，各约 44 GB

7. 跑实验（指向 scripts/run_one.sh / run_matrix.sh 的用法；3.1 完成后补全）

8. 停止与清理（约 2 分钟）
   8.1 workers.sh stop；gpu_gate.sh post；确认显存释放
   8.2 退出前：tmux 会话里没有我们的进程再 kill-session（只杀自己的）

9. 故障排查
   9.1 启动时 OOM / "free memory less than desired"：卡上有别人的显存 → 停，报告，不要调低 gpu-memory-utilization 硬上
   9.2 端口被占：查是谁（ss -ltnp 只能看到自己的进程），报告
   9.3 FlashInfer / nvcc JIT 报错：CUDA_HOME 设置
   9.4 卡号对不上：CUDA_DEVICE_ORDER 与 UUID
   9.5 cached_tokens 全为 0：--enable-prompt-tokens-details
   9.6 worker 停不掉 / 显存不释放：只按 pids/ 里记录的进程组处理；仍不释放就报告，不 reset GPU
   9.7 ssh 断线：tmux attach -t ee451_run
   9.8 HF 联网卡住：HF_HUB_OFFLINE=1

10. 附录
   10.1 env/vllm_flags.env 每个参数的含义与来源（指向 results/stage0/G1/effective_config.txt）
   10.2 阶段 0 的关键数字：KV 容量、T_over、0.4 结论（PASS/FAIL）与当前生效的 cost model 文件
   10.3 变更记录
```

RUNBOOK 的验收：一名没参与阶段 0 的队员（或执行 agent 在一个新 shell 里严格照抄）按第 4–8 节操作并计时，≤ 30 分钟且无需问人。
这一步要 GPU，属于批次 G3，需单独申请；在 G3 获批之前，RUNBOOK 先以"已由 G2 的命令验证"的状态提交。

### T13 结果回传与 PROGRESS

- 按 T2 把 `env/`、`results/stage0/` 拉回笔记本；`docs/RUNBOOK.md`、`docs/PROGRESS.md` 在笔记本上写。
- `docs/PROGRESS.md` 阶段 0 条目：日期；commit；venv 方案（复刻 / 方案 B）；`MAX_NUM_BATCHED_TOKENS` 值；`--enable-prompt-tokens-details` 结论；
  每卡 KV 容量及来源；`T_over`；0.4 的 PASS/FAIL 与 10 格偏差表的路径；0.5 的 6 格偏差；G1/G2 是否 `disturbed`；所有原始文件路径。
- 提交和推送需要团队同意（T2）。

---

## 4. 验收

### 4.1 不需要 GPU（笔记本或 indus 只读/CPU）

| # | 任务 | 检查 | 通过标准 |
|---|---|---|---|
| A1 | T1 | `results/stage0/T1_survey.txt` | 表中 8 项都有原始输出片段；`~/ee451` 原本不存在；未向 `~/ee451_serving` 写入任何文件（对比 T1 前后 `find ~/ee451_serving -newer <时间戳文件>` 为空） |
| A2 | T2 | indus 上 `git -C ~/ee451/EE451_project rev-parse HEAD`、`git status --porcelain`；`sha256sum real_ttft.py` 两边比 | HEAD 与笔记本一致，工作区干净，`real_ttft.py` 哈希相同 |
| A3 | T3 | 3 节 T3"验收"的 4 条 | 全部通过；`env/requirements.lock.txt` 与参照 freeze 的交集零差异 |
| A4 | T4 | T4 的验证命令 | 5 个分片、约 16.4 GB；config 字段如表；1000 位数字 → 1000 token；`df` 剩余 ≥ 100 GB 且使用率 < 95% |
| A5 | T5 | `bash tools/collect_env.sh && grep -c '^## ' env/versions.txt` | 11 个小节齐全；`vllm==0.31.0`；不含 GPU 序列号；全程未出现在 `nvidia-smi` 进程列表中 |
| A6 | T6 | `bash tools/collect_topology.sh` | 文件含 topo 矩阵、三张目标卡 UUID 和 NUMA 节点、`idle_at_selection` |
| A7 | T7 | dry-run（T7.6） | 打印的启动命令含 `--host 127.0.0.1`、`--enable-prefix-caching`、`--gpu-memory-utilization 0.90`、UUID 形式的 `CUDA_VISIBLE_DEVICES`、`CUDA_DEVICE_ORDER=PCI_BUS_ID`；`bash -n` 通过 |
| A8 | T7.4 | 用 T1 拿到的 `server.log` 片段和一段手写的模拟日志（三种格式各一）跑 `kv_capacity.py` | 三种格式都解析正确，`source` 字段对应；无匹配时退出码非 0 并说明 |
| A9 | T9/T10 | 用 `ttft_8b_13955170.txt` 同时作 `--ref` 和 `--new` 跑 `compare_profile.py`；用一份手写的 bench JSON 跑 `compare_bench.py` | 前者 10 格 dev = 0、判 PASS；把某格改大 6% 后判 FAIL 且指出该格；后者解析出 6 格 |
| A10 | T8.3 前半 | `results/stage0/T8_flag_check.txt` | 写明参数是否存在、默认值、源码中填 `prompt_tokens_details` 的条件 |
| A11 | T12 | 人工审读 `docs/RUNBOOK.md` | 第 0–10 节齐全；所有命令与 `scripts/`、`env/` 中实际文件名一致；未写入主机名/IP |

### 4.2 必须上 indus 真机验（每一批都要按 G 协议先申请）

| # | 批次 | 检查 | 通过标准 |
|---|---|---|---|
| B1 | G1 | `gate/approval.txt`、`gate/pre_*`、`gate/post_*`、`gate/gate.json`、`gate/monitor.csv` | 齐全；pre 全部满足；post 时目标卡上无本批次 PID、显存回到 pre ± 512 MiB；`disturbed=false` |
| B2 | G1/T8.1 | torch 设备检查 | `1 NVIDIA RTX 6000 Ada Generation` |
| B3 | G1/T8.2 | `effective_config.txt`、`env/vllm_flags.env` | `MAX_NUM_BATCHED_TOKENS` 已写死且有来源注释 |
| B4 | G1/T8.3 | `usage_cold.txt`、`usage_hot.txt`（定稿参数下） | cold：`prompt_tokens 8192, cached_tokens 0`（字段存在）；hot：`cached_tokens 8176` |
| B5 | G1/T9 | `profile_compare.md` | 产出 10 格表和 PASS/FAIL；两轮 noise 在门槛内；每行 tokens == n、hot_cached == n − 16 |
| B6 | G1/T10 | `bench_compare.md` | 6 格 `|dev| ≤ 10%`；`input_lens` 偏离 ≤ 1%；hot 组 `/metrics` 命中差值 ≥ 期望的 95% |
| B7 | G2/T11 | `kv_capacity.json`、`restart_timing.json`、`metrics_names.txt` | 三卡健康且映射正确；三卡容量相同（≤ 1%）且在 15–22 万；两个周期的 `T_over` 已记录；三卡的 cached_tokens 检查均通过 |
| B8 | G2 | 同 B1 | 同 B1（三张卡） |
| B9 | G3（可选） | 队员计时记录 | 照 RUNBOOK 第 4–8 节 ≤ 30 分钟，无需提问 |
| B10 | 全部 | `env/versions.txt` 在 G1 后重跑 | `## vllm_flags` 一节与最终 `env/vllm_flags.env` 一致；sha256 记入 PROGRESS |

---

## 5. 风险与未决问题

### 5.1 风险

| # | 风险 | 影响 | 应对 |
|---|---|---|---|
| R1 | L40S profile 的启动参数（尤其 `max_num_batched_tokens`）没有存档 | 0.4 FAIL 时分不清是参数不同还是 GPU 不同 | T8.2 按"0.31.0 默认值"固定；请队员从 CARC 取回作业 13955170 的 vLLM 日志比对（Q2） |
| R2 | RTX 6000 Ada 功耗上限（公开规格 300 W）低于 L40S（350 W），长 prefill 可能降频 | 冷 TTFT 系统性偏高，0.4 FAIL | 这是真实情况，走 FAIL 分支；`clocks.csv` 记录降频原因写进 PROGRESS |
| R3 | 共享机器：别人随时可能占用 GPU 0–2 或拉高 CPU 负载 | 批次无法开始或数据 `disturbed` | G 协议拦截；不换卡；重跑需新申请。T6 的 NUMA 信息为将来换卡/并行组提供依据 |
| R4 | 复刻 freeze 失败（wheel 下架、本地 wheel、torch 本地版本号） | T3 延误 | 方案 B（只读使用 `~/ee451_serving/venv`）；时间盒 1 小时 |
| R5 | `vllm bench serve` 在 0.31.0 的参数名/数据集语义与假设不同 | T10 命令需改 | 先在无 GPU 阶段用 `--help=all` 确认；hot 用法不支持时只比冷的 3 格并在报告里注明（10% 门槛照旧） |
| R6 | vLLM 子进程不在 `setsid` 建的进程组里 | stop 后 EngineCore 残留占显存 | T7.3：第一次启动后核对组成员，必要时逐个记录子进程 PID；残留只报告，不扩大清理范围 |
| R7 | 磁盘 89% 已用，共享 | 写满会影响所有人 | 下载/建 venv 前检查 ≥ 100 GB；95% 红线；结果文件都很小 |
| R8 | `real_ttft.py` 写死 `localhost`，若解析到 `::1` 而 worker 只听 127.0.0.1 | 首个请求多一次连接失败重试 | T8.4 记录 `getent hosts localhost`；第一个请求本来就丢弃，且 httpx 连接池复用连接，影响应只在首个连接。不要在 indus 上临时改 `real_ttft.py`（会弄脏工作区）；`04` T9 的 `--url` 合入后改用 `--url http://127.0.0.1:8001/v1/completions` |
| R9 | 0.4 的 hot 格子 5% ≈ 1.5–3 ms，接近测量抖动 | 可能因噪声误判 FAIL | 两轮 noise 前提 + 固定开销排查；Q1 建议给 hot 加绝对容差 |

### 5.2 未决问题（需要团队拍板）

- **Q1 0.4 的 hot 容差**：约定只写"偏差 ≤ 5%"。hot TTFT 只有 30–57 ms，5% 是 1.5–3 ms，量级上与 HTTP/分词的固定开销抖动相当。
  建议：cold 维持 5%；hot 用"5% 或 3 ms 取宽者"。本计划在团队拍板前**按严格 5% 判定**，同时在 `profile_compare.md` 里给出按建议口径的结果，供决定。
- **Q2 CARC 作业 13955170 的 vLLM 启动日志**：有人能从 CARC 取回吗？`non-default args` 一行就能确认当时的 `max_num_batched_tokens`、是否开了 `--enable-prompt-tokens-details`
  （profile 里热请求 `cached_tokens` 非零，而 `run_router.sl` 没有这个参数，说明要么 0.31.0 默认就返回，要么那次用了别的命令）。
- **Q3 `MAX_NUM_BATCHED_TOKENS` 取默认值还是另选**：本计划取 0.31.0 在本卡上的默认生效值以贴近 L40S profile。若团队想用更大的值（例如 ≥ 16640，让 16K 前缀不分块），
  0.4 就失去可比性，必须走 FAIL 分支重新拟合。
- **Q4 队员如何登录 indus**：都用 `jiakang` 账号，还是各自有账号？影响 RUNBOOK 的路径（`~/ee451` 是否共享）、同时操作时的冲突，以及 G3 由谁做。
- **Q5 推送共享远端**：阶段 0 产物（`env/`、`results/stage0/`、`scripts/`、`tools/`、RUNBOOK）走哪个分支、谁来推。未同意前只能 rsync，且 rsync 的工作区若不干净，数据不能作为结论。
- **Q6 router/load_gen 是否绑核**：worker 与客户端同机，load_gen 的事件循环受 CPU 调度影响。是否用 `numactl --cpunodebind=<目标卡的 NUMA 节点>` 绑 router 和 load_gen，留给 3.1 决定；阶段 0 只记录拓扑。
- **Q7 两组并行（6 卡）**：本步不测。若要测，建议在 E0 里加一个专门批次（同一单 worker profile 在"另一组 3 卡空闲"和"另一组 3 卡满载"两种情况下各跑一次，比较 0.4 的 10 格），需单独申请。

### 5.3 对约定（`00_contracts.md`）的修改建议

1. **§1"已固定的事实"**仍写着 GPU L40S、集群 CARC、CUDA 13.0。建议改为：平台 indus，GPU RTX 6000 Ada（49140 MiB，ECC 关闭），驱动 595.99.02（CUDA 13.2），
   vLLM wheel 的 CUDA 运行时 13.0；L40S 只作为 `ttft_8b_13955170.txt` 和 v0 系数的来源说明。
2. **§7 第 4 条**"必须上 CARC 真机验"改为"必须上 indus 真机验（需按 §6a 申请）"。各分步计划的 4.2 小节标题随之统一。
3. **§2 目录结构**增加：`env/vllm_flags.env`（worker 参数唯一来源）、`env/requirements.lock.txt`、`env/reference_freeze_ee451_serving.txt`、
   `scripts/workers.sh`、`scripts/gpu_gate.sh`、`results/stage0/`。并规定 3.1 的 `run_one.sh` 通过 `workers.sh` 启停 worker，不另写一套。
4. **§6a 补充三条操作细则**：worker 一律 `--host 127.0.0.1`；`CUDA_VISIBLE_DEVICES` 用 GPU UUID 并设 `CUDA_DEVICE_ORDER=PCI_BUS_ID`；
   "受干扰"的量化定义（本文 3.0.3 第 8 条：目标卡出现外部 compute 进程，或 1 分钟负载 > max(16, 2 × 启动前)），以及启动前复查的量化条件（3.0.3 第 4 条）。
5. **系数文件命名**：`02` 用 `configs/cost_model_v1.yaml` 指"加并发项的新模型"。若 0.4 FAIL，会先出现"indus 上重新拟合、形式不变"的一套。
   建议统一为：`cost_model_v0.yaml`（L40S，不变）、`cost_model_indus_v1.yaml`（indus serial profile 重新拟合，同一 `form`）、
   `cost_model_indus_v2.yaml`（E0 加并发项后，如需要）。请在约定 §2 或规则 5 里写定，避免 `02`、`04`、`06` 和 3.4 各叫各的。
6. **规则 5 与 §6a 的关系**写清：§6a 的"0.4 偏差 > 5% → E0 重新拟合"先于规则 5 生效；重新拟合后，规则 5 的"E0 并发误差 > 15% 再新增一套"作用于新系数。
7. **规则 3 的事实依据**：G2 会记录 `/reset_prefix_cache` 在 0.31.0 默认是否可用（预计需要 `VLLM_SERVER_DEV_MODE=1`）和实测 `T_over`。`04` 提出的"用 reset 代替重启"
   应等这两个数字出来再讨论；本计划不改变规则 3。

---

## 6. 预计工作量与可并行性

| 任务 | 人/agent 时间 | GPU 时间 | 依赖 | 并行性 |
|---|---|---|---|---|
| T1 勘察 | 0.5 小时 | 0 | VPN | — |
| T2 clone | 0.25 小时 | 0 | T1 | — |
| T3 venv | 0.5–1 小时（方案 B 再加 0.5） | 0 | T1、T2 | 与 T4 并行 |
| T4 下载 | 0.25 小时操作 + 下载时间（16.4 GB，带宽决定，通常 10–30 分钟） | 0 | T1 | 与 T3 并行 |
| T5、T6 | 0.5 小时 | 0 | T3、T4 | 互相并行 |
| T7 脚本 + dry-run | 3–4 小时 | 0 | T1 的日志格式 | 可在 T3/T4 等待期间在笔记本上写；比对工具（A8、A9）可完全本地完成 |
| G1（T8–T10） | 1 小时 | 45 分钟（上限 75） | T1–T7、所有者同意 | — |
| G2（T11） | 0.5 小时 | 25 分钟（上限 45） | G1、所有者同意 | — |
| T12 RUNBOOK | 1.5 小时 | G3 可选 30 分钟 | G2 | 大纲可在 G1 之前先写 |
| T13 | 0.5 小时 | 0 | 全部 | — |

合计约 1.5 个工作日的人/agent 时间，GPU 约 1.2 小时（不含可选 G3 和可能的 retry）。主要的等待是所有者对 G1、G2 的同意。
G1 申请要等 T7 dry-run 通过、可以马上开始时再发，不要提前预约：同意针对的是即将开始的这一次。

与其他步骤的并行：阶段 1（`02`、`03`）和阶段 2（`04`）的本地开发完全不依赖本步，可同时进行；`04` 的 T9（`real_ttft.py` 扩展）若在 G1 之前合入，
0.4 可顺便保存长表 CSV，但不是前提。3.1（单次运行打通）依赖本步的 `scripts/workers.sh`、`env/vllm_flags.env` 和 G2 的 `T_over`；E0 依赖 0.3 的 KV 容量和 0.4 的分支结论。
