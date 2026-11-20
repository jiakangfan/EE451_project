# EE451 实验进度记录

每过一个关口追加一节：时间、批次、用了哪些卡、owner 批准原文、运行数（有效 / 无效）、关键数字、数据路径、下一步。

---

## 阶段 2：indus 环境准备（不用 GPU）· 2026-11-19 21:13–21:40 PST

- **GPU**：未使用。所有命令都带 `CUDA_VISIBLE_DEVICES=""`；勘察时 8 张卡全部空闲（2 MiB，无进程），无别人的 tmux 会话。
- **勘察**：`~/ee451` 原本不存在；`~/ee451_serving/` 只读查看（没有写入、没有装包）。
- **代码同步**：indus 上建裸仓库 `~/ee451/router.git`，笔记本加远端 `indus`，`git push indus HEAD:refs/heads/run`，
  工作副本 `~/ee451/router`（分支 `run`）。两边 `git rev-parse HEAD` 一致。没有推送 GitHub `origin`。
- **venv**：`~/ee451/venv`（Python 3.10.12），按 `~/ee451_serving/venv` 的 freeze（`env/reference_freeze_ee451_serving.txt`，202 个包）
  用 `uv pip install --offline` 从本地 uv 缓存装好，没有联网。vLLM 0.31.0、torch 2.13.0+cu130、flashinfer 0.7.0.post1、triton 3.7.1、
  transformers 5.17.0。`import vllm` 通过。pytest / pandas / scipy / matplotlib 不在缓存里，未装（分析在笔记本上做）。
- **新发现**
  1. indus 没有 `python3-dev`（`/usr/include/python3.10/Python.h` 不存在）。owner 以前的 `serve.sh` 用 `~/python310_headers` 设
     `CPATH`；`scripts/env.sh` 现在同样设置（只读使用该目录），否则 Triton/inductor 编译可能失败。
  2. CUDA toolkit：`/usr/local/cuda` → 12.6（`/usr/bin/nvcc` 是 11.5）。torch 是 cu130。FlashInfer 若需要 JIT 可能遇到版本问题，G1 首次启动时重点看。
  3. **vLLM 0.31.0 的 completions 只有加 `--enable-prompt-tokens-details` 才返回 `cached_tokens`**（源码
     `vllm/entrypoints/openai/completion/serving.py`，默认 False）。已写进 `env/vllm_flags.env`，G1 实测确认。
  4. 启动日志里 KV 容量的格式是 `GPU KV cache size: 1,379,696 tokens`（来自 owner 的 Qwen2.5 日志），与 `tools/calibrate.py` 的正则一致。
     `max_num_batched_tokens` 在 0.31.0 的启动日志里不出现，G1 从 `/metrics` 或 `--help` 确认。
  5. 拓扑：GPU 0–3 在 NUMA 0（CPU 0-15,32-47），GPU 4–7 在 NUMA 1。B 组（3,4,5）跨两个 NUMA 节点，GPU 3 与 A 组同节点。
     每个 worker 是 TP=1 独立进程，影响应很小；B1 的干扰测试会看到。是否改 B 组为 4,5,6 由 owner 决定。
- **脚本空跑**：`preflight.sh`（A、B 都 exit 0）、`workers.sh start --dry-run`、`run_one.sh --dry-run`（smoke_8k_whale / cacheroute）、
  `run_e0.sh profile --legacy --dry-run`、`run_matrix.sh plan`（E1 28 次，脚本估计 2.8 h）都只打印命令。
  tmux 路径用**假 worker**真跑了一次（`run_matrix.sh start --backend fake`，smoke_512_fake / rr）：会话 `ee451_mx_A` 自动开、跑完自动退出，
  `valid=true backend=fake`，端口释放，GPU 显存始终 2 MiB。结果只在 `results_fake/`。
- **文件**：`tools/collect_env.sh`（新）、`env/versions.txt`、`env/topology.txt`、`env/reference_freeze_ee451_serving.txt`。
- **MASTER_PLAN 改正**：B0/B1/B2/B4 的命令改成实际脚本用法（`--group`、smoke 配置名 `smoke_8k_rps2` 等）。
- **模型下载**（owner 在聊天里回复"同意下载"，2026-11-19 22:30）：`Qwen/Qwen3-8B` revision `b968826d…`，`hf download` 在 tmux `ee451_dl` 里，
  用时 20 分 37 秒，5 个 safetensors 共 16 GB，存在 `~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/`。下载后根分区剩 757 GB（89%）。
  校验：num_hidden_layers=36, num_key_value_heads=8, head_dim=128, bfloat16；1000 位数字 → 1000 token，8192 位随机数字 → 8192 token。
  下载全程没有 GPU 进程（owner 中途问过，查 `nvidia-smi` 8 卡都是 2 MiB / 0%）。下载完关掉了 `ee451_dl`。
- **批准规则更新**（owner 原话，经原会话转达）："不用 GPU 的话都不用问我，然后就是用之前先问我一下，然后确认一下有没有人在跑，然后还要给 [实验室管理员] 发邮件。"
  → 第一批 B0 之前需要 owner 确认已给实验室管理员发邮件。
- **G1 脚本**（不用 GPU 时写好、测好）：`scripts/b0_g1_checks.sh` 对一个已启动的 worker 依次做 cached_tokens 冷/热检查、`/metrics` 快照、
  `real_ttft.py` 第 1 轮、`vllm bench serve` 6 组、`real_ttft.py` 第 2 轮、和 L40S profile 及 bench 对比。用假 worker 在笔记本和 indus 上
  （只用 CPU）各跑通一次，修了两个问题：
  1. `real_ttft.py` 种子固定，第 2 轮会重发第 1 轮的 prompt，"冷"请求全部命中 → 第 2 轮改用 `--seed 1`。
  2. 离线 + 固定 revision 时 HF 缓存里没有 `refs/main`，bench 按仓库名加载 tokenizer 会失败 → 改用 snapshot 目录。
     （vLLM worker 本身用 `--revision`/`--tokenizer-revision`，不受影响。）
- **下一步**：owner 说邮件还没发（2026-11-19 23:05）。等 owner 确认邮件已发 + "同意 B0-G1"。

---

## B0-G1：单卡检查（GPU 0）· 2026-11-19 23:21–23:38 PST

- **批准原文**：owner："邮件发了，来跑吧，如果中途有人进来跑就把我们的停了"；随后"对了我们可以用6个小时"，
  问清楚后选的是"6 小时内连续跑，不用每批问"（只在 B3 结束等必须停的地方停）。6 小时窗口从 23:21 算起，到 05:21。
- **卡**：只用 GPU 0。开始前 preflight OK，全机 0 个 GPU 进程（另一位用户 ludwika 在线，但没用 GPU）。
  看守 `tools/gpu_watch.py` 全程看 8 张卡，没有触发。结束后 GPU 0 回到 2 MiB。
- **第 1 次启动失败**：FlashInfer 采样器第一次使用要现场编译，需要 `ninja`，indus 没有（nvcc 也只有 12.6，torch 是 cu130）。
  修法：worker 环境变量 `VLLM_USE_FLASHINFER_SAMPLER=0`（`env/vllm_flags.env` 的 `VLLM_WORKER_ENV`），改用 vLLM 的 PyTorch 采样器。
  每个请求只生成 1 个 token，对 TTFT 没有实质影响。失败那次的记录在 `results/_attempts/stage0_G1_try1`（不进 git）。
- **结果**（commit `a63d636`，数据 `results/stage0/G1/`；补测 commit `299bad4`，数据 `results/stage0/G1_recheck/`）

  | 项 | 结果 |
  |---|---|
  | `cached_tokens`（需 `--enable-prompt-tokens-details`） | **PASS**：冷 0，热 8176（= 8192 − 16） |
  | 每卡 KV 容量 | 首次冷编译启动 192,400 token（KV 内存 26.42 GiB）；之后的暖启动 199,664 token（27.42 GiB），两次暖启动相同。实验每次运行都是暖启动，以 **199,664** 为准（L40S 179,648，+11%） |
  | `max_num_batched_tokens` | 启动日志和 `/metrics` 都不显示。vLLM 0.31 源码（`engine/arg_utils.py`）：显存 < 70 GB 的卡，API 服务默认 **2048**，`max_num_seqs` 256。L40S 也是 48 GB，两边相同 |
  | 重启耗时 | 冷启动（编译缓存空）86 s；暖启动 42 s；停止 1–2 s |
  | 对比 CARC L40S profile | **FAIL（不阻塞）**：冷请求慢 76–95%（8K：1238–1301 ms 对 679 ms），热请求慢 13–66%（8K：60–64 ms 对 43 ms）。原因：RTX 6000 Ada 功耗上限 300 W，prefill 时一直撞上限（降频原因 0x4 SW Power Cap），SM 频率从 2.5 GHz 掉到约 1.0 GHz。这是这台机器的真实情况，功耗上限是系统设置，不改。→ E0 用 indus 数据重新拟合延迟公式（`cost_model_indus_v1.yaml`），v0 保留 |
  | 对比 `vllm bench serve`（≤ 10%） | 第 1 次：8K 冷差 27%，原因是 benchmark 各组共用种子 0，"冷" 8K 请求命中了 51,136 个缓存 token（每个请求约 2.3K）。修法：每组用不同种子。补测：**冷 2K / 8K / 16K 差 −4.8% / −2.9% / −2.0%，热 2K −3.0%，热 8K −19.7%，热 16K −15.8%**。热请求两边命中数相同（21 × 8176），差距是固定的 15–17 ms。CPU 上量的分词时间：benchmark 那种随机 token 文本 16K 时比数字串多 18 ms、8K 时多 4.5 ms，能解释大部分。我们的负载全用数字 prompt，所以计时方式本身没问题 |
- **关口状态**：bench 关口修了两次，热请求两格仍超过 10% → 按规则停下来问 owner。
- **下一步**：owner 决定是否接受（建议接受，理由见上），然后 B0-G2。

---

## B0-G2：三卡检查（GPU 0–2）· 2026-11-19 23:48–23:50 PST

- **批准**：owner 对 G1 结果回复"接受，继续"；属于 23:21 起的 6 小时连续运行授权。
- **卡**：GPU 0–2。开始前 preflight OK，全机 0 个 GPU 进程；看守没有触发；结束后 3 张卡回到 2 MiB。
- **结果**（commit `a783ad8`，数据 `results/stage0/G2/`）：
  - 3 个 worker `/health` 都是 200；每张卡 `cached_tokens` 冷 0 / 热 8176，都 PASS。
  - KV 容量 3 张卡、两轮都是 **199,664 token**，相差 0.00%。
  - 3 个 worker 一起重启：启动 52 s / 40 s，停止 2 s / 2 s → 每次运行的重启开销约 45 s（计划按 2 min 估）。
  - `POST /reset_prefix_cache` → 404（和预期一样，不能用它代替重启）。
  - `/metrics` 计数器名：`vllm:prefix_cache_queries_total`、`vllm:prefix_cache_hits_total`（没有 `gpu_` 前缀），完整列表见 `metrics_names.txt`。
- `configs/interference.yaml`：num_docs = round(1.5 × 199,664 / 8448) = 35（原值不变，去掉占位标记）。
- **下一步**：B1。

---

## B1：打通 + 干扰测试（GPU 0–5）· 2026-11-19 23:51 – 2026-11-20 00:35 PST

- **批准**：23:21 起的 6 小时连续运行授权（见 B0-G1）。
- **卡**：GPU 0–5。开始前两组 preflight OK，全机 0 个 GPU 进程；看守全程没有触发。
- **运行数**：smoke 9/9 有效（A 组：smoke_8k_rps2、smoke_8k_whale；B 组：smoke_8k_drift；各跑 rr / cache / cacheroute），
  重复运行 1/1 有效，干扰测试 3/3 有效。中断测试按设计不产生结果。
- **检查项**（数据：`results/SMOKE/`、`results/repeat/`、`results/ITF/`、`results/stage0/B1/`；表：`results/tables/SMOKE.md`、`ITF.md`）

  | 检查 | 结果 |
  |---|---|
  | 所有运行 valid | 通过：失败请求 0 |
  | `cached_tokens` 不全为 0 | 通过（KV 命中率 68–92%） |
  | 重启后不可能出现的命中 = 0 | 通过：所有运行都是 0 |
  | 同一种子两次运行请求序列相同 | 通过：smoke_8k_rps2 / cache 两次 workload_sha256 相同；P99 1383 对 1399 ms（差 1.1%） |
  | 超热门配置里 P7 复制到 2 张卡 | 通过：smoke_8k_whale max_k = 2（计划 2 次），smoke_8k_drift max_k = 2（计划 4 次）；无超热门的 smoke_8k_rps2 不复制（预期） |
  | 6 张卡 KV 容量相同 | 通过：GPU 0–5 都是 199,664 |
  | 中断测试后显存回到空闲 | **第 1 次不通过，修复后通过**（见下） |
  | 干扰测试 | **通过**：itf_A_alone P99 4470.5 ms，itf_A_par 4481.1 ms（+0.2%）；itf_B_par 4173.8 ms（比 A 低 6.6%，组间差异，按"同配置所有策略同组"规则处理）→ **两组并行** |

- **修复的 bug（关口第 1 次修复）**：`scripts/lib.sh` 的 `is_ours` 末尾是裸 `return`。在 bash 5（indus）的 EXIT trap 里，
  裸 `return` 返回的是进入 trap 之前那条命令的状态（`exit 30` → 30），所以收到 SIGTERM 后 `run_one.sh` 认为没有一个进程是自己的，
  worker 和 router 一直没停，显存没释放；紧接着的干扰测试被 preflight 拦下（exit 11，没有换卡）。Mac 上的 bash 3.2 行为不同，所以本地测试没发现。
  处理：在 trap 之外用 `stop_groups` 按 `pids.tsv` 停掉这 4 个遗留进程组（只针对这次记录的进程）；改为 `return $?`；
  在 indus 上用假 worker 验证 SIGTERM 清理（4 个组都停了），再用真机重跑中断测试：exit 30，显存 2 MiB，0 个进程，0 个端口。
  这个 bug 也会让看守的 `run_matrix.sh stop --now` 路径失效，现在已经修好。commit `025cb0c`。
- **偏离计划**：`interference.yaml` 规定"itf_A_alone 的 P99 > 2 × SLO 就把速率减半重跑一次"。这次 P99 是 4.47 s（> 4 s），但单独跑和并行跑只差 0.2%，
  结论不受影响，为节省约 17 分钟 GPU 没有重跑。
- **其他观察**：smoke 的 MAPE 是 40–57%，说明 v0 延迟公式（L40S 拟合）在 indus 上偏差很大，和 G1 的结论一致，E0 要重新拟合。
  每次运行约 2.7 分钟（负载约 110–170 s + 重启约 45 s）。
- **下一步**：B2（E0 标定）已在 00:35 开始。

---

## B2：E0 标定（GPU 0、3）· 2026-11-20 00:35–00:48 PST · **中途停止：不能再用 indus**

- **停止原因**：owner 00:48 左右转告："他说不要用indus rakshith说"。立即给两个 B2 驱动发 SIGTERM（只针对看守日志里记录的我们自己的 `watch_batch.sh` 进程），
  按记录清理。之后 indus 8 张卡都是 2 MiB / 0%，0 个 GPU 进程，我们的端口、tmux 会话、锁全部清掉。之后不再在 indus 上启动任何东西。
- **过程中的问题**
  1. 第一次启动 26 秒后被看守误停：`run_e0.sh profile` 的进程号记在 `logs/e0/`，看守没读这个目录，把我们自己的 worker 当成了别人的。
     停止流程本身正常（都清理干净了）。修法：看守把祖先链能追到本批驱动的进程都算作我们的，并读 `logs/e0/`（commit `a1f3c33`）。
  2. 立刻重启时 B 组锁还被上一次正在收尾的 `run_one.sh` 占着，B 链退出码 2；单独补起 B 链后正常。
- **已拿到的有效数据**（`results/E0/`，都 valid）
  - 并发 profile `profile_conc.csv`（GPU 0；512/2K/8K/16K × 并发 1/2/4/8 × 冷/热/混合；热请求 cached_tokens 正确率 100%）。
  - q_cap 扫描 2K（GPU 3）：8 rps → P99 317 ms，16 rps → P99 1708 ms（都 ≤ 2000 ms SLO）；23 rps 那一档被中途停止，没有结果。
  - 8K / 512 / 16K 的扫描和第二种 q_cap 定义都没开始。
- **其他**：已用 G1 的 4 轮串行 profile 拟合 indus 版延迟公式 `configs/cost_model_indus_v1.yaml`（新工具 `tools/fit_cost_model.py`），
  5 个长度冷/热中位数误差 ≤ 2.1%。只适用于 indus 这张卡。
- **下一步**：等 owner 决定换到哪个平台。

---

## B2：E0 标定续跑（GPU 0、3）· 2026-11-20 00:51–01:27 PST

- **批准**：owner 查过 indus 空闲后说"空的话就先接着跑吧"；我问"Rakshith 那边现在同意我们继续用 indus 了吗？"，owner 回"同意了，接着跑"。
- **卡**：GPU 0（A 链）、GPU 3（B 链）。开始前 preflight OK，0 个 GPU 进程；看守没有触发。
- **结果**（`results/E0/qcap_summary.json`，已写回 `configs/E0.yaml`；P99 ≤ 2000 ms 的最高速率，每卡）

  | 长度 | q_cap (rps/卡) | 通过的档位 → 不通过的档位 |
  |---|---|---|
  | 512 | **20.6** | 8 (185 ms)、17 (664)、20.6 (1440) → 22.7 (2920) |
  | 2K | **16** | 8 (317)、16 (1708) → 17.5 (3692) |
  | 8K | **10.1** | 6 (152)、8.5 (199)、10.1 (1492) → 12 (2931) |
  | 16K | **7.3** | 4 (190)、6 (216)、7.3 (396) → 9 (3437) |

  q_cap 的测法是文档数 = 半张卡容量（几乎全命中）。计划里按 v0 公式估的是 8K 约 23、16K 约 17；实际低很多，因为 indus 受功耗上限影响。
- **并发下延迟公式的误差**（`profile_conc.csv`，indus_v1 + "按发送顺序排队 + 自己的 prefill"）：冷请求并发 1/2/4/8 时 MAPE 为 1.7 / 10.8 / 14.4 / 34.2%，
  热请求 9.5 / 17.9 / 29.4 / 38.3%，混合 5.3 / 10.6 / 18.5%。→ 落在"15–40%"那一档：之后加并发项重新拟合，新旧两版都报告（还没做）。
- **跳过**：第二种 q_cap 定义（可选项），为节省约 16 分钟没跑；刚开始的那次运行由我停掉（只对它自己的 `run_one.sh` 发了 SIGTERM，清理正常）。
- **配置更新**：E1/E2/E2B/E3 的 num_docs 按 C = 199,664 重算（E1 8K：35；E2 512/2K/8K：390/130/35；E3 lenmix：44）；
  E1–E3 的 `cost_model` 改为 `cost_model_indus_v1.yaml`。
- **check_kb**：E2 的 6 个配置都会复制超热门文档（k = 2）。E3 `--compare-p9`：**P9 与 P7 不同的决策数 = 0**（6 个配置）。

## B3 试点进行中 + 夜间安排 · 2026-11-20 01:28 起

- **批准**：owner 01:3x "B3跑完还要跑啥，我先去睡觉了，如果没有其他人跑就跑到早上8点吧"。
- **R-h（E1 档位）**：rr 在 E1 0.75 档（22.7 rps）严重过载，中位 TTFT 41 s，超时失败超过 5%，load_gen 中止；两次尝试都无效。
  原因：q_cap 是在文档全放得下的条件下测的；E1 工作集 1.5 倍，rr 让每张卡都放不下，频繁 8K 冷启动（1.27 s/次）。
  → 计划说改档位需团队确认，所以**原有 4 档不改**，只**额外加了 0.1 档**（3.03 rps），让 rr/ll 有有效的数据点。
- **sglang_tuned 阈值**：预先登记的规则是"ll 在 0.75 档运行中单卡 in_flight 的 P90"，但 ll 在该档过载，算出来没有意义。
  **保持合约示例值 2**，在 E1 开始前定死，请团队确认。
- **夜间队列**（`scripts/night_run.sh`，B3 一结束由 `results/stage0/night/launch.sh` 预检后启动；07:55 后不再开始新运行，08:05 硬上限；
  看守开着，出现别人的 GPU 进程就停）：先跑 E1 seed 0（原 4 档 + 0.1 档），再按 MASTER_PLAN B7 的优先级补 E2 8K/512 的 seed 1–2、
  E2 其余配置（原设计，团队若改设计这些要重跑）、E1 的 seed 1–2。rr/ll 在 0.75、1.0 档的 seed 1–2 不再跑。**不跑 E3**。

## B3 试点结果（GPU 0–5）· 2026-11-20 01:28–01:56 PST · → 团队讨论①

- **运行数**：8 次，有效 6 次，无效 2 次（E1 0.75 档的 rr、ll 都因过载被 load_gen 中止，各试了 2 次）。看守没有触发。
  数据：`results/E1/len8k_s0.8_r0.75/`、`results/E2/len8k_s1.2_w0.6_r0.75/`、`results/E2/len512_s1.2_w0.6_r0.75/`、`results/repeat/E2/`；
  表：`results/tables/E2.md`。
- **E2 两个点**（Zipf 1.2，超热门文档占 60%，0.75 × 总 q_cap）

  | 配置 | P8 (每篇 1 张卡) P99 | P7 (CacheRoute) P99 | P9 P99 | Δ = P7 相对 P8 的改善 | P50 P8 / P7 | 冷启动 P8 / P7 |
  |---|---|---|---|---|---|---|
  | 512 | 18,660 ms | 313 ms | — | **+98%** | 3046 / 62 ms | 714 / 836 |
  | 8K | 8,038 ms | 7,548 ms（重复一次：6,249 ms） | 8,425 ms | **+6%**（用重复那次算是 +22%） | 88 / 75 ms | 48 / 63 |

- **试点检查项**

  | 检查 | 结果 | 提醒团队？ |
  |---|---|---|
  | R-a P9 是否等于 P7 | 真机 P9 每个周期都同意复制（`benefit_gt_cost`），拒绝 0 次；check_kb：E3 中 P9 与 P7 不同的决策数 = 0；8K q_cap = 10.1 > 5.7 | **是**（和预测一致） |
  | R-b 副本被提前热好 | 8K P7：新副本 2 个，第一次运行 100% 已服务过、重复那次 0%（取决于第一个周期的随机分流）；512：45% | 部分 |
  | R-c 冷启动看不见 | warm-up 之后 P7 比 P8 多的冷启动：8K +15 次，512 +122 次（> 2） | 否（冷启动看得见） |
  | R-d warm-up 盖不住第一个周期 | warm-up 750 个请求 ≈ 33 s ≥ 30 s；11 个控制周期 | 否 |
  | R-e 噪声 | 同一组合（8K P7）两次 P99：7,548 对 6,249 ms，差 **17%** | **是**：8K 的 Δ（6%）在噪声以内，需要 seed 1–2（已排进夜间队列） |
  | R-f 512 首次访问 | warm-up 后才首次访问的冷启动 221 次 / 13,770 个请求 = 1.6% | **是**（> 1%） |
  | R-h E1 档位 | rr、ll 在 0.75 档过载、无效（P99 远超 6 s） | **是** |

- **初步读法**（单 seed，仅供讨论）：复制在 512 时帮助巨大，在 8K 时几乎看不出来（在噪声以内）。方向上像 H1 的分支 A，
  但 8K 的噪声很大，要看 seed 1–2。P9 和 P7 在当前负载下做出完全相同的决定（R-a），所以 E3 按原设计大概率得到"P9 = P7"。
- **团队要选的方案**（MASTER_PLAN B3 的 1–6）：执行 agent 的建议是 **5（E3 用两个长度不同的超热门文档）+ 2（热点漂移）**，
  因为只有冷启动反复发生、并且不同长度的代价差很多时，P9 才可能和 P7 不同。E2 本身可以按原设计继续（512 和 8K 已经显出差异）。

## 夜间队列（GPU 0–5）· 2026-11-20 01:56–08:01 PST · → 团队讨论①②

- **批准**：owner "B3跑完还要跑啥，我先去睡觉了，如果没有其他人跑就跑到早上8点吧"。
- **过程**：
  - `scripts/night_run.sh` 在看守下运行（tmux `ee451_night`，commit `b53ccf2`）。
  - 看守从头到尾没有触发，期间没有别人用卡。
  - 07:55 截止后两组都只把当前运行跑完；08:01 A 组结束，`EXIT=0`。
  - 只有 E1 r0.25 的 seed 1–2 因为截止没跑。
  - 结束时 8 张卡都是 2 MiB、没有计算进程，也没有我们的进程或 tmux。
- **运行数**：
  - E2：36 / 36 有效（6 个配置 × P7/P8 × 3 seed）。
  - E1：66 有效、17 无效、22 缺失。
    - 缺失 = r0.25 的 seed 1–2（14 个，截止没跑），加上按计划不跑的 rr/ll 在 0.75、1.0 档的 seed 1–2（8 个）。
    - 无效 = rr/ll 在 ≥ 0.5 档过载（load_gen 中止），sglang_tuned 在 0.75、1.0 档过载，还有 1 个 `impossible_hit`（见下）。
- **E1 P99 TTFT**（ms，均值 ± 跨 seed 标准差；r0.25 只有 seed 0；"×" = 过载无效）

  | 策略 | 0.1 | 0.25 | 0.5 | 0.75 | 1.0 |
  |---|---|---|---|---|---|
  | P1 rr | 2191 ± 343 | 10463 | × | × | × |
  | P2 ll | 1683 ± 299 | 4473 | × | × | × |
  | P3 cache | 894 ± 647 | 119 | 157 ± 4 | 1245 ± 1620 | 4838 ± 300 |
  | P4 sglang | 985 ± 277 | 116 | 614 ± 784 | 10003 ± 6304 | 15246 ± 2325 |
  | P4 sglang_tuned | 1214 ± 109 | 105 | 21567 ± 10838 | × | × |
  | P5 dynamo | 1312 ± 15 | 2146 | 5362 ± 336 | 7027 ± 232 | 7344 ± 378 |
  | P6 ours | 1297 ± 22 | 102 | 3469 ± 1264（2 seed） | 6563 ± 133 | 10909 ± 1466 |

  - 读法：低负载时带缓存感知的策略都远好于 rr/ll（命中率 96% 对 78%）。
  - 高负载（≥ 0.5）时 P3 cache 最好。P6 ours 的 P50 和 P3 一样，但 P99 更高。
  - P5 dynamo 的 P50 一直很高（命中率较低，86–93%）。
  - 0.1 档的 P99 只有 9 个尾部样本，噪声大。
- **`impossible_hit`**：`E1/len8k_s0.8_r0.5/ours_seed1` 里有 1 个请求（d0027，发到 worker 1）完全命中 8192 token，
  但这篇文档之前只发到过 worker 0 和 2。路由日志里没有预热之类的事件，原因不明。保守起见保持无效，请团队看一下。
- **E2（H1）Δ = P7 相对 P8 的 P99 改善**（3 seed 配对）

  | 前缀 | s = 0.8 | s = 1.2 |
  |---|---|---|
  | 512 | +97.8 ± 0.3% | +98.2 ± 0.3% |
  | 2K | −28.5 ± 47.9%（噪声） | +18.3 ± 5.2% |
  | 8K | +5.4 ± 14.2%（噪声） | −22.3 ± 25.5%（噪声） |

  - 机械归类：**分支 A**（Δ 随前缀变长而下降，8K 时在 0 附近），需团队确认。
  - 注意：8K 两个配置的 P8、P7 的 P99 都在 10–26 s，说明 0.75 档对 8K 来说已经过载。
- **E4（cost model 准确度，E1 中 ours 的日志）**：
  - 各档 MAPE = 14.7 / 14.1 / 19.9 / 25.1 / 29.9%，机械归类**分支 B**（低负载 < 15%，负载上去后变差）。
  - 和 E0 的结论一致：需要加并发项（还没做）。
- **数据和表**：
  - 原始数据：`results/E1/`、`results/E2/`
  - 表：`results/tables/{E1,E2,E4,E4_supp}.md`
  - 明细：`results/analysis/{E1,E2}/`（sanity、branches）
  - 夜间日志：`results/stage0/night/`
- **还要团队决定**：
  1. 工作负载设计（B3 的方案 1–6，执行 agent 建议 5 + 2）
  2. E1 报哪些档位（rr/ll 只在 0.1、0.25 有效）
  3. sglang_tuned 阈值（现在是 2）
  4. E2 分支（看起来是 A）和 E3 怎么做（**E3 还没跑**）
  5. E4 下一步（加并发项再拟合）
  6. 上面那个 `impossible_hit`
- **提醒**：
  - P5（Dynamo 风格）的实现细节没有对照官方文档核实；P4（SGLang 风格）只对照了 v0.4.10。见 `policies/dynamo.py`、`policies/sglang.py`。下 E1 结论前要先核实。
  - 我们实际一直用到 08:01，超过了最初向 Rakshith 申请的 2–3 小时，需要告诉他。

## E3 方案 5+2 的准备（不用 GPU）· 2026-11-20 · **停下来问：P9 和 P7 分不开**

- **背景**：
  - 团队选了方案 5 + 2：两个长度不同的超热门文档，加热点漂移。
  - 要求先用 `tools/check_kb.py --compare-p9` 确认 P9 和 P7 的决策确实不同（> 0），然后再上卡。
- **结果**：只调长度、占比、档位，**P9 和 P7 的决策始终相同**（0 处不同）。
  - 扫描文件和输出在 `results/E3_design/`。
  - 两个超热门文档（512 + 16K，各 30–45%），0.25–0.75 档：0 / 16。
  - 原 lenmix 设计（单个 16K 超热门文档），文档数 44–112、档位 0.4–0.75：0 / 40。
  - 为什么：P9 只在"一个周期（30 s）里省下的排队时间 > 一次冷启动"时才复制。
    - 16K 冷启动约 2.9 s；只要 16K 超热门文档超过一张卡的容量（u > 1，P7 就会复制），它每 30 s 就有 220 个以上请求。
    - 省下的排队时间是冷启动的 **10 倍以上**（u ≈ 1.01 时约 18.5 s 对 2.9 s），所以 P9 总是同意。
    - 两个超热门文档时，512 那个在这些档位从来不需要复制（u < 0.5）。
  - 漂移不改变这个算法（check_kb 按周期分析；P9 的规则本身也不看漂移）。
- **唯一能分开的条件**（但需要改 P9 的参数）：
  - 把 P9 的成本项从 `cold` 改成 `cold+displacement`（多算"复制把别的文档挤出缓存"的代价）；
  - 文档数 68（工作集约 2.3 倍缓存）；
  - 档位 0.46–0.48（超热门文档 u = 1.01–1.06）。
  - 这样 P9 拒绝、P7 复制（3 处不同），但收益和成本只差 2–20%，真机上每个周期测到的请求率波动约 ±7%，决策很可能来回翻。
- **给团队的选项**：
  - **A**：P9 改用 `cold+displacement`，在上面这个窄区间跑。差别很脆弱，而且就算决策不同，延迟差也会很小（收益约等于成本）。
  - **B**：调大 θ（例如 8–10）让 P9 更保守。数值是硬凑的，不好解释。
  - **C（执行 agent 建议）**：把"P9 = P7"作为结论。在 indus 的成本结构下，长前缀超热门文档一旦超出单卡容量，复制总是划算的，所以 H2 想要的"P9 拒绝复制"在这个范围不会出现。
    E3 只跑一个小确认：seed 0，2 个档位 × P7/P9 = 4 次，约 25 分钟；可以再加 P3/P6 作参照，8 次约 50 分钟（两组并行约 25 分钟）。
  - **D**：缩短控制周期（30 s → 5–10 s）。但这会同时改变 P7。
- **还没做**：`configs/E3.yaml` 没改（等团队选），没用 GPU。
