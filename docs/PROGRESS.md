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
- **下一步**：问 owner 后下载 Qwen3-8B（约 16 GB）；然后申请 B0 G1。
