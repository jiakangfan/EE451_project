# 04 阶段 2：负载生成（2.1–2.4、2.6）、`real_ttft.py` 并发扩展、`configs/` 具体内容

本文遵守 `docs/plans/00_contracts.md`（下称"约定"）。凡是我认为约定需要改的地方，都只写在第 5 节，正文按现约定设计。
本文只写计划，不含实现代码；伪代码、函数签名、命令行、YAML 内容是规格的一部分。

先给结论，细节在后面：

- 合成负载只依赖 `(配置, seed)`，不读策略名、不读时钟。请求体字节由固定模板拼接，整条序列算一个 SHA-256 写进 `meta.json`，同一 `(实验, 配置, seed)` 下各策略的哈希必须相同。
- "最热 key 份额偏差 ≤ 2 个百分点"这条规则在团队原定的请求数下会**随机失败**：巨鲸份额 0.6、1200 个请求时，纯随机抽样有 15.7% 的概率超出 2 个百分点。本计划用"确定性重抽"解决（3.T2），不需要换 seed。
- 运行次数：E1 = 84，E2 = 36，与团队估计一致；E3 主矩阵 48，加对照组后是 60（团队估 50，差异见 3.T11）。E0 的 q_cap 扫描约 24 次，不在团队的 11–12 小时预算内。
- **每次 4 分钟的预算与统计要求冲突**。P7–P9 要看到多个 30 s 控制周期、P99 要有足够的尾部样本，负载阶段需要 240–330 s；加上重启，单次约 6–7.5 分钟，3 个 seed 的全矩阵约 20 小时，而不是 11–12 小时。先跑 1 个 seed 的一轮（60 次，约 7 小时）能放进预算。详见 3.T11。
- trace 回放（2.6）最后做、最先砍。数据集的字段我只从 Hugging Face 的数据集卡片上看到过，没有下载核实，所以第一项任务是"下载并检查，再定字段映射"。

## 1. 目标与范围

**交付**

| 交付物 | 对应原计划 | 说明 |
|---|---|---|
| `load_gen.py`（重写，单文件） | 2.1–2.4 | 从实验 YAML 读参数，生成合成负载、自检、open-loop 发送、写约定格式的 CSV，并把负载摘要写进 `meta.json` |
| `load_gen.py` 的 trace 模式 | 2.6 | LMCache agentic traces 回放。最低优先级 |
| `real_ttft.py`（扩展） | 3.3 中 E0 用到的部分 | 并发度 1/2/4/8 的 TTFT profile；默认参数下行为与现在一致 |
| `configs/E0.yaml`、`E1.yaml`、`E2.yaml`、`E3.yaml`、`E3_ctrl512.yaml`、`E2B.yaml`（仅 E2 落入分支 B 时用）、`E3_trace.yaml`（可选） | 2.1、实验计划"实验设置" | 具体取值见 3.T10；依赖 E0 的值标为 `PLACEHOLDER(E0)` 并给出公式 |
| `tests/test_load_gen.py`、`tests/stubs.py` | 2.1–2.4 的验收 | 本地用 `fake_worker` 和故障桩验证 |

**不包含**

- `tools/check_kb.py`（2.5）由另一份计划负责。本文只保证它能 `import load_gen` 拿到同一条序列（3.T1、3.T2 的接口）。
- router、策略、`slurm/`、`analysis/`、`tools/fit_cost_model.py`、`configs/cost_model_v0.yaml`。
- E0 的编排脚本（3.3）。本文只提供 `configs/E0.yaml`、`real_ttft.py` 的命令行，以及 `load_gen.py` 的速率覆盖参数。

## 2. 依赖

| 依赖 | 来自 | 用在哪里 |
|---|---|---|
| CSV 列、header、YAML schema、`meta.json` 内容 | 约定第 4 节 | 全部任务 |
| router 接受 `X-Doc-Key`、`X-Req-Id`、`X-Prefix-Len`，原样转发 body | 阶段 1（1.2） | 3.T5 的联调。阶段 1 完成前，可直接对 `fake_worker` 发送来验证 |
| `fake_worker.py` 在 `stream_options.include_usage` 为真时输出 usage 块 | 阶段 1 的测试任务（1.10）或本文 3.T8，谁先做谁加 | 本地验收。现在的 `fake_worker` 不输出 usage，按本文规则每个请求都会被判为失败 |
| `calibration.kv_capacity_tokens`、`calibration.q_cap` | E0（3.3） | `x_total_qcap` 速率、`num_docs`、`num_req` 的回填 |
| `run_one.sl` 调用 `load_gen.py` 并写 `meta.json` 的其余字段 | 阶段 3（3.1） | 3.T6 的合并规则需要两边一致 |
| numpy、pyyaml、httpx 版本固定在 `env/versions.txt` | 阶段 0 | 序列跨机器逐字节一致的前提 |
| Qwen3 tokenizer、`datasets`、`huggingface_hub` | 阶段 0 | 仅 trace 模式 |

## 3. 任务分解

`load_gen.py` 保持单文件，内部分成纯函数层（配置、生成、哈希、自检，不做任何 I/O 以外的事）和发送层。
模块导入时不能有副作用（现在的文件一导入就生成负载并发送，必须改掉），入口放在 `if __name__ == "__main__"` 下面。

### T1 配置加载与速率解析（2.1）

文件：`load_gen.py`。

```
load_experiment(path) -> Experiment
    # 顶层字段原样读入：experiment, model, n_workers, slo_ms, warmup_frac, q_len,
    # control_period_s, cost_model, configs[], policies[], seeds[], calibration{}
resolve(exp, name, *, rate=None, rate_unit=None, num_req=None, n_workers=None, q_cap=None) -> Resolved
    # Resolved 字段：name, model, q_len, n_workers, num_docs, lens(list[int]), doc_len(list[int], 长度 num_docs),
    # zipf_s, whale_share, probs(list[float], 长度 num_docs), rate, rate_unit, q_cap_eff, rate_rps, num_req,
    # expected_duration_s, working_set_tokens, working_set_x_single
```

规则：

1. `prefix_len` 是整数时 `lens = [prefix_len]`，是列表时 `lens = 列表`（顺序有意义，见 T2）。
2. 文档 `d`（0 起）的前缀长度固定为 `doc_len[d] = lens[d mod len(lens)]`。这是 key 的固定属性，与 seed、速率、请求序号都无关。
3. `rate_unit: rps` 时 `rate_rps = rate`。
4. `rate_unit: x_total_qcap` 时 `rate_rps = rate × n_workers × q_cap_eff`，其中
   - 单一长度：`q_cap_eff = calibration.q_cap[prefix_len]`；
   - 混合长度：`q_cap_eff = 1 / Σ_L (share_L / calibration.q_cap[L])`，`share_L` 是长度为 L 的文档的理论流量份额之和（由 `probs` 和 `doc_len` 算）。这是按流量加权的调和平均：每个请求占用的单卡时间是 `1/q_cap[L]`，混合后的容量是其加权平均的倒数。
   - 需要的 `q_cap[L]` 是 `null` 或缺失时报错退出（退出码 2），提示"E0 尚未回填"。命令行 `--q-cap X` 可以用一个标量覆盖所有长度，只用于本地测试。
5. 校验（任一不满足，退出码 2）：`num_docs ≥ 1`；`0 ≤ whale_share < 1`；`whale_share > 0` 时 `num_docs ≥ 2`；`zipf_s ≥ 0`；`rate_rps > 0`；`num_req ≥ 1`；`seed` 是非负整数；`name` 在文件内唯一。
6. 警告（不退出）：`lens` 里有不是 16 的倍数的值（vLLM 以 16 token 为一个 block，文档边界不在 block 边界时最后一个 block 无法被复用）；混合长度时 `num_docs` 不是 `len(lens)` 的倍数。
7. `working_set_tokens = Σ_d (doc_len[d] + q_len)`，`working_set_x_single = working_set_tokens / kv_capacity_tokens`（容量未回填时为 `null`）。这两个值只用于打印和写 `meta.json`，方便核对 `num_docs` 回填得对不对。

`tools/check_kb.py`、`run_matrix.sl`、`analyze.py` 都通过这两个函数读配置，不各自解析 YAML。

### T2 合成负载生成（2.1）

文件：`load_gen.py`。

```
build_workload(res: Resolved, seed: int, *, materialize=True) -> Workload
    # Workload 字段：t(float64[num_req]), key_idx(int[num_req]), req_id(list[str]), key(list[str]),
    # docs(list[str], 长度 num_docs), q(list[str], 长度 num_req), key_stream_attempt(int)
    # materialize=False 时不生成 docs 和 q，只给 t、key_idx（check_kb 用，秒级完成）
```

**热度分布**（`D = num_docs`，`s = zipf_s`，`w = whale_share`，文档下标即热度名次，0 最热）

- `w = 0`：`p_i = (i+1)^(−s) / Σ_{j=1..D} j^(−s)`，`i = 0..D−1`。`s = 0` 时即均匀分布。
- `w > 0`：`p_0 = w`；`p_i = (1−w) × i^(−s) / Σ_{j=1..D−1} j^(−s)`，`i = 1..D−1`。也就是说，巨鲸是文档 0，计入 `num_docs`；其余 `D−1` 篇按 Zipf(s) 分掉剩下的 `1−w`。
- `w > 0` 且 `w < p_1` 时报错：巨鲸必须是最热的 key，否则"最热 key 份额"的自检没有意义。
- `w = 0` 表示"没有巨鲸"，不是"文档 0 没有流量"。

**随机数纪律**

- 只用 numpy 的 `Generator(PCG64(SeedSequence(entropy=seed, spawn_key=(流编号, ...))))`，并且只调用 `Generator.random()`（[0,1) 上的 float64）。指数分布、类别抽样、数字串都由它经逆变换得到，不调用 `choice`、`exponential`、`integers` 等高层方法（numpy 不保证这些方法的输出跨版本不变）。
- 不使用 Python 的 `random` 模块、`hash()`、`time`、`os.environ`、输出路径、策略名。生成函数的输入只有 `Resolved` 和 `seed`。
- 四条互相独立的流：

| 流 | `spawn_key` | 抽取内容 | 用法 |
|---|---|---|---|
| 文档 | `(1, d)`，每篇文档一条 | `doc_len[d]` 个 u | `floor(10u)` 得到每位数字；文档内容只取决于 `(seed, d, doc_len[d])` |
| 到达 | `(2,)` | `num_req` 个 u | `E = cumsum(−ln(1−u))`，`t = E / rate_rps`；`t[0]` 是第一个间隔，不是 0 |
| 选 key | `(3, attempt)` | `num_req` 个 u | `key_idx = searchsorted(cdf, u, side="right")`，`cdf = cumsum(p)`，末位强制为 1.0 |
| 问题后缀 | `(4,)` | `num_req × q_len` 个 u，按行填充 | 第 r 行 `floor(10u)` 得到请求 r 的问题 |

  这样安排的结果：只改 `rate` 时，key 序列、文档、问题完全不变，到达时刻按比例缩放（E1、E3 的 RATE 扫描各档之间是同一组随机数）；只改 `zipf_s` 时到达时刻不变。

- **确定性重抽**：`attempt` 从 0 开始。每次抽出 `key_idx` 后算最热 key 的实际份额，与设定值相差超过 2 个百分点就 `attempt += 1` 重抽，最多 16 次，仍不满足则报错（退出码 2，多半是 `num_req` 太小）。采用的 `attempt` 写进 `meta.json`。重抽只取决于 `(配置, seed)`，与策略无关，所以不破坏"各策略序列相同"。
  - "最热 key"：`p_0 > p_1` 时是文档 0，目标值 `p_0`；并列最热（`s = 0` 且 `w = 0`）时取实际份额最大的那篇，目标值 `1/D`。
  - 为什么需要：纯随机抽样下最热 key 份额的标准差是 `sqrt(p(1−p)/N)`。超出 2 个百分点的概率如下，在团队原定规模（约 1200 个请求）下不能忽略。

    | 最热 key 份额 p | N = 600 | N = 1200 | N = 3000 | N = 5400 |
    |---|---|---|---|---|
    | 0.185（30 篇、s = 0.8、无巨鲸） | 20.7% | 7.4% | 0.5% | < 0.1% |
    | 0.34（24 篇、s = 1.2、无巨鲸） | 30.1% | 14.4% | 2.1% | 0.2% |
    | 0.60（巨鲸） | 31.7% | 15.7% | 2.5% | 0.3% |

**标识与请求体**

- `key = f"d{d:04d}"`；`req_id = f"s{seed}-{r:06d}"`，`r` 是按到达顺序的序号。
- prompt = `docs[d] + q[r]`，全是数字字符，token 数 = `doc_len[d] + q_len`。
- 请求体不经过 `json.dumps`，用固定字节模板拼接，保证发出去的字节就是被哈希的字节：

  ```
  BODY_HEAD = b'{"model":"<model>","prompt":"'
  BODY_TAIL = b'","max_tokens":1,"stream":true,"stream_options":{"include_usage":true}}'
  body(r)   = BODY_HEAD + docs[d].encode() + q[r].encode() + BODY_TAIL
  ```

  prompt 只含数字，不需要转义。请求体在发送时现拼（一次内存拷贝），不预先全部存下来，内存占用是"文档 + 问题"而不是"请求数 × 请求体"。
- header：`Content-Type: application/json`、`X-Doc-Key: <key>`、`X-Req-Id: <req_id>`、`X-Prefix-Len: <doc_len[d]>`（不含问题的 256）。

### T3 序列哈希（2.1）

文件：`load_gen.py`，函数 `workload_sha256(res, wl) -> str`。

```
h = sha256(b"loadgen-seq-v1\n")
对 r = 0..num_req−1 依次：
    h.update(f"{req_id}\t{t:.6f}\t{key}\t{prefix_len}\t{sha256(body(r)).hexdigest()}\n" 的 UTF-8 字节)
返回 h.hexdigest()
```

哈希覆盖了约定规则 2 要求一致的全部内容：顺序、计划发送时刻、三个 header 的值、请求体字节。
它在发送前算好，写入 `meta.json` 的 `loadgen.workload_sha256`。

检查方式有三处：

1. `python load_gen.py plan ... --json` 不发送任何请求就能打印哈希，本地和 CARC 上对同一 `(配置, seed)` 应输出相同的值。
2. 分析阶段的健全性检查（4.3）按 `(实验, 配置, seed)` 分组，组内所有策略的 `loadgen.workload_sha256` 必须相同，否则该组全部标为无效。这一条需要阶段 4 的计划加上。
3. 单元测试（T8）。

### T4 负载自检（2.2）

文件：`load_gen.py`，函数 `selfcheck(res, wl) -> dict`，`plan` 和 `run` 两个子命令在生成后都调用并打印。

打印内容（人读的表格输到 stderr，同样的数值进 `meta.json`）：

1. 解析后的参数：`rate_rps`、`q_cap_eff`、`num_req`、预计时长 `t[-1]`、工作集 token 数及其与单卡容量的比值。
2. 热度表，前 10 个 key 加"其余合计"一行：`key`、`prefix_len`、设定份额、实际份额、差值（百分点）。
3. 前缀长度表，每个长度一行：文档数、设定请求份额、实际请求份额、实际 token 份额（`Σ(prefix_len + q_len)` 的占比）。
4. 到达：实际平均速率 `num_req / t[-1]` 与 `rate_rps` 的相对偏差。
5. `key_stream_attempt` 和 `workload_sha256`。

通过规则：

| 项目 | 规则 | 不通过时 |
|---|---|---|
| 最热 key 份额 | 与设定值相差 ≤ 2 个百分点（定义见 T2） | 退出码 2，不发送。有了重抽，这条只会在 16 次都不满足时触发 |
| 文档长度 | 每个 key 在所有请求中的 `prefix_len` 相同，且等于 `lens[d mod len(lens)]` | 退出码 2（实现错误） |
| 到达速率 | 相对偏差 > 10% | 只警告。N = 1200 时速率的标准差约 2.9%，10% 是 3.5 个标准差 |
| 工作集 | `working_set_x_single` 与配置注释里的目标（如 1.5）相差 > 10% | 只警告，提示 `num_docs` 可能没按 E0 回填 |

### T5 发送（2.3）

文件：`load_gen.py`，`async def send_all(res, wl, url, opts) -> list[Row]`。

**客户端**

- 一个 `httpx.AsyncClient`，`http2=False`，`trust_env=False`（集群上常有 `HTTP_PROXY` 之类的环境变量，不能让 localhost 请求走代理）。
- `limits = httpx.Limits(max_connections=None, max_keepalive_connections=200, keepalive_expiry=30)`。不设连接上限，避免请求在本地连接池里排队（那是看不见的客户端排队，会让 open-loop 变成半闭环）。
- `timeout = httpx.Timeout(connect=5.0, read=None, write=30.0, pool=5.0)`；整个请求另有一个总超时 `--timeout-s`（默认 60 s，是 SLO 的 30 倍），用 `asyncio.wait_for` 包住。
- 启动时把 `RLIMIT_NOFILE` 软限制提到硬限制并打印。router 和 vLLM 进程的 `ulimit -n` 需要 `run_one.sl` 设置（建议 65536），这一条交给阶段 3。
- 并发保护 `--max-in-flight`（默认 2000）：达到上限时，新请求**不发送、不等待**，直接记为失败（原因 `shed`）。它只在严重过载时触发，作用是不把文件描述符耗尽。

**调度**（open-loop，从不等待之前的响应）

```
t0 = perf_counter() + 1.0                      # 留 1 s 启动余量
t_start_unix = time.time() + 1.0               # 只用于记录，不参与生成
对 r = 0..num_req−1：
    delay = t0 + t[r] − perf_counter()
    若 delay > 0：await asyncio.sleep(delay)
    tasks.append(create_task(send_one(r)))     # 不 await
    若已触发中止条件：跳出
await gather(tasks)                            # 每个任务最长 timeout_s，所以总时长 ≤ 预计时长 + timeout_s
```

**单个请求**

```
send_one(r):
    若 in_flight ≥ max_in_flight：记失败 "shed"，返回
    t_send = perf_counter()；lag_ms[r] = (t_send − (t0 + t[r])) × 1000
    在 wait_for(timeout_s) 内：
        以 stream 方式 POST，content = body(r)，带 4 个 header
        状态码不是 200：记失败 "http_4xx" 或 "http_5xx"
        逐行读，只看以 "data:" 开头的行：
            内容是 "[DONE]"：结束
            解析 JSON；失败记 "bad_chunk"；含 "error" 键记 "stream_error"
            第一条 choices 非空的块到达时：ttft_ms = (perf_counter() − t_send) × 1000
            含 usage 时：prompt_tokens = usage.prompt_tokens；
                         cached_tokens = usage.prompt_tokens_details.cached_tokens，
                         prompt_tokens_details 缺失或为 null 时记 0，并把 n_missing_details 加 1
    超时：记失败 "timeout"；httpx.HTTPError：记失败 "transport"
    流结束时没有拿到首个 token：记失败 "no_first_token"；没有 usage：记失败 "no_usage"
```

- `ttft_ms` 从**实际**发出时刻算起，与现有 `load_gen.py`、`real_ttft.py` 的口径一致；调度延迟单独记录，不混进 TTFT。
- 读 usage 的方式与 `real_ttft.py` 相同。区别只有一点：首个 token 要求 `choices` 非空，避免把错误块或 usage 块当成首个 token。
- 失败原因不进 CSV（约定的列里没有），按原因计数写进 `meta.json`，前 20 条失败的详情（状态码、响应前 300 字节或异常类型）打到 stderr。

**发送端自己跟不上时**

- 迟到的请求立即发送，不丢弃、不改写计划时刻；CSV 的 `t` 永远是计划时刻。
- 记录每个请求的 `lag_ms`，运行结束时汇总 p50、p99、最大值，以及 `late_frac` = 迟到超过 50 ms 的请求占比。
- p99 > 10 ms 时警告；`late_frac > 1%` 时本次运行标为无效（到达过程已经不是设定的 Poisson 过程），退出码 3。
- 降低迟到风险的做法：所有文档和问题在发送前生成完；请求体只做字节拼接；CSV 在全部结束后一次写出；生成完成后调用 `gc.freeze()`。

**提前中止**（省 GPU 时间，不影响 open-loop 性质）

- 失败数超过 `max(50, 5% × num_req)` 时停止派发，已发出的请求等到结束或超时，未派发的请求记为失败（原因 `aborted`），退出码 4。此时本次运行必然无效（阈值是 0.5%），继续发只是浪费时间。
- 收到 SIGTERM 或 SIGINT 时同样处理。

**运行后的三项附带检查**（写进 `meta.json`，只警告）

- `n_token_mismatch`：成功请求中 `prompt_tokens ≠ prefix_len + q_len` 的个数。合成负载下应为 0，它在每次运行里复核"1 位数字 = 1 token"。
- `cached_all_zero`：所有成功请求的 `cached_tokens` 之和为 0。出现时大概率是 vLLM 没有返回 `prompt_tokens_details`（见 5.1 第 6 条）。
- `max_in_flight_seen`。

### T6 CSV 与 `meta.json`（2.4）

**CSV**（列与约定完全一致，不增不减）

```
req_id,t,key,prefix_len,ttft_ms,prompt_tokens,cached_tokens,failed
```

- 行数恒等于 `num_req`，按 `req_id` 顺序；提前中止时未发送的请求也有一行（`failed = 1`）。
- `t` 用 `%.6f`，`ttft_ms` 用 `%.3f`，其余为整数；`failed = 1` 的行 `ttft_ms`、`prompt_tokens`、`cached_tokens` 三列留空。
- 先写 `<out>.tmp` 再 `os.replace`，保证 `run_matrix.sl` 看到的文件要么完整要么不存在。
- 给阶段 4 的提示：算 P99 和 SLO 达标率时，失败行应按 TTFT = +∞ 处理，不能直接丢掉，否则过载时 P99 会被低估。

**`meta.json`**

`load_gen.py` 只负责其中的 `loadgen` 这一个顶层键。`--meta <path>` 给出时：文件存在就读入、替换 `loadgen` 键、原子写回；不存在就新建只含这个键的文件。其余字段（git commit、配置副本、策略、起止时间、最终的"是否有效"）由 `run_one.sl` 用同样的"读入—改自己的键—写回"方式写入，先后顺序无所谓。

```
"loadgen": {
  "format": "loadgen-1",
  "config_file": str, "config_name": str, "seed": int, "mode": "synthetic" | "trace",
  "resolved": { num_docs, lens, zipf_s, whale_share, rate, rate_unit, n_workers, q_cap_eff,
                rate_rps, num_req, q_len, model, working_set_tokens, working_set_x_single },
  "workload_sha256": str, "key_stream_attempt": int,
  "selfcheck": { top_key, top_share_cfg, top_share_real, top_share_diff_pp, pass,
                 len_dist: { "<L>": { n_docs, req_share_cfg, req_share_real, token_share_real } },
                 realised_rate_rps },
  "send": { t_start_unix, t_end_unix, n_rows, n_failed, failed_frac,
            fail_reasons: { timeout, http_4xx, http_5xx, transport, bad_chunk, stream_error,
                            no_first_token, no_usage, shed, aborted },
            lag_ms: { p50, p99, max }, late_frac, max_in_flight_seen,
            n_token_mismatch, n_missing_details, cached_all_zero, aborted: null | "fail_frac" | "signal" },
  "valid_loadgen": bool,          # n_rows == num_req 且 failed_frac < 0.005 且 late_frac ≤ 0.01 且未中止
  "numpy_version": str, "python_version": str
}
```

`t_start_unix` 让分析阶段能把 CSV 的相对时刻 `t` 对到 router 日志的 unix 时间戳（控制周期的归属要用）。

### T7 命令行（2.4）

`load_gen.py` 不再读 `sys.argv[1]` 作为策略标签，也不再读环境变量 `RATE`；策略名根本不传给它，只出现在 `--out` 路径里。
现有 `run_router.sl` 的调用方式（`python load_gen.py "$P"`）随之失效，由 `slurm/run_one.sl` 取代。

```
python load_gen.py run  --config configs/E1.yaml --name len8k_s0.8_r0.75 --seed 0 \
                        --out  results/E1/len8k_s0.8_r0.75/ours_seed0.csv \
                        --meta results/E1/len8k_s0.8_r0.75/ours_seed0.meta.json \
                        [--url http://localhost:8000/v1/completions] \
                        [--rate X] [--rate-unit rps|x_total_qcap] [--num-req N] [--n-workers K] [--q-cap Q] \
                        [--timeout-s 60] [--max-in-flight 2000]

python load_gen.py plan --config configs/E1.yaml --name len8k_s0.8_r0.75 --seed 0 [--json]
python load_gen.py plan --config configs/E2.yaml --all        # 文件内每个 配置 × seed 各一行：哈希、自检结果、预计时长
python load_gen.py list --config configs/E1.yaml --field configs|policies|seeds   # 每行一个值，给 bash 循环用
```

| 参数 | 含义 |
|---|---|
| `--config`、`--name` | 选哪个 YAML 的哪个配置项（`configs[].name`） |
| `--seed` | 必填，不从 YAML 的 `seeds` 里取；遍历 seed 是 `run_matrix.sl` 的事 |
| `--out`、`--meta` | 输出路径；父目录不存在时创建 |
| `--url` | 默认 `http://localhost:8000/v1/completions`（router）。E0 单 worker 也经过 router（`WORKERS` 只有一个地址），保持路径一致 |
| `--rate`、`--rate-unit`、`--num-req` | 覆盖配置项里的值。E0 脚本做二分查找时用；覆盖后的值写进 `meta.json` 的 `resolved` |
| `--n-workers` | 覆盖顶层 `n_workers`（只拿到 2 张卡时用）。`x_total_qcap` 的速率随之变化 |
| `--q-cap` | 标量，覆盖 `calibration.q_cap` 的所有长度，仅本地测试用 |

`plan --json` 输出 `resolved`、`workload_sha256`、`selfcheck`、`expected_duration_s`。`run_one.sl` 可以从中取 `q_cap_eff` 设 router 的 `Q_CAP`，取 `expected_duration_s` 估作业时长（见 5.2 第 3 条）。

退出码：

| 码 | 含义 | CSV |
|---|---|---|
| 0 | 完成且 `valid_loadgen` 为真 | 有 |
| 2 | 配置错误或自检不通过，没有发送任何请求 | 无 |
| 3 | 发送完成但本次运行无效（失败率 ≥ 0.5%、行数不对或迟到过多） | 有 |
| 4 | 提前中止（失败过多或收到信号） | 有，未发送的行 `failed = 1` |

### T8 本地测试支撑

1. `fake_worker.py`：请求带 `stream_options.include_usage` 时，在 `[DONE]` 之前多发一个块
   `{"choices": [], "usage": {"prompt_tokens": n, "prompt_tokens_details": {"cached_tokens": c}}}`，`n`、`c` 就是它已经算出的值。
   这个改动与阶段 1 的单元测试共用，先到的一方加；它不改变 `fake_worker` 的计时行为。
2. `tests/stubs.py`：一个只用于测试的小 ASGI 应用，按请求序号返回 500、挂起不响应、发一个 token 后断开、不发 usage。用来验证失败路径，不放进 `fake_worker.py`。
3. `tests/test_load_gen.py`：见第 4 节的本地验收项。

### T9 `real_ttft.py` 扩展并发度（E0 用）

文件：`real_ttft.py`。现有逻辑是：对每个长度重复 5 次，每次生成一条新 prompt，先发一次（冷），原样再发一次（热）。

```
python real_ttft.py [--url http://localhost:8001/v1/completions] [--model Qwen/Qwen3-8B]
                    [--lengths 1024,2048,4096,8192,16384] [--repeats 5]
                    [--concurrency 1] [--modes cold,hot] [--q-len 0] [--seed 0] [--gap-s 0.5] [--out PATH]
```

- **不带任何参数时，行为和 stdout 格式与现在完全一样**（`n i tokens cold_ms cold_cached hot_ms hot_cached`），阶段 0.4"复现已有 profile，偏差 ≤ 5%"要靠它。唯一的变化是随机数有了固定 seed。
- `--concurrency` 接受逗号列表，E0 用 `1,2,4,8`。对每个 `(n, k, rep)`：
  1. 生成 k 篇新文档（各 n 位数字）。
  2. `cold` 突发：k 个请求同时发出（一次 `asyncio.gather`），prompt = 文档 + 新问题（`q_len` 位；`q_len = 0` 时就是文档本身）。
  3. 等全部返回，停 `--gap-s`。
  4. `hot` 突发：同样 k 篇文档，各配一个新问题（`q_len = 0` 时原样重发），同时发出。
  5. `mixed`（可选，仅 k ≥ 2）：1 篇新文档 + 上一步的 k−1 篇旧文档，新文档排在第 0 个发出。这是路由里最常见的情形（一个冷请求挡住几个热请求）。
- `--out` 给出时写长表 CSV，每个请求一行：
  `n,q_len,conc,mode,rep,slot,send_off_ms,prompt_tokens,cached_tokens,ttft_ms`
  （`slot` 是突发内的发出顺序，`send_off_ms` 是该请求实际发出时刻相对突发起点的偏移，用来确认"同时"成立）。`tools/fit_cost_model.py` 读这个文件。
- 每个请求的 TTFT 从它自己的发出时刻算；读 usage 的方式不变。
- `hot` 行的 `cached_tokens` 小于 `n − 16` 时在 stderr 警告（说明突发之间发生了驱逐）。8 × (16384 + 256) ≈ 13.3 万 token，接近预计的单卡容量 16–18 万，16K × 并发 8 这一格要留意。
- 随机数：`SeedSequence(seed, spawn_key=(n, k, rep, slot, 0|1))`，文档和问题各一条流，规则同 T2。

E0 的调用（直连单个 worker，不经过 router）：

```
python real_ttft.py --url http://localhost:8001/v1/completions --lengths 512,2048,8192,16384 \
    --concurrency 1,2,4,8 --modes cold,hot,mixed --q-len 256 --repeats 5 --seed 0 \
    --out results/E0/profile_conc.csv
```

约 900 个请求，预计 5–10 分钟。给 3.3/3.4 的建议：并发下的"预测值"按 router 的串行排队模型算，即突发内第 j 个完成的请求的预测 TTFT = 按 `slot` 顺序累加的 `prefill_ms(n_i, c_i)`，`c_i` 用实测的 `cached_tokens`，再与实测值按升序配对求 MAPE。

### T10 `configs/` 的具体内容

所有文件遵守约定的 schema，没有新增字段（trace 文件除外，见 T12）。标 `PLACEHOLDER(E0)` 的值在 E0 之后回填，下面给的数字按 `kv_capacity_tokens = 170000`（团队预计 16–18 万的中间值）算出，只是示例。

**回填公式**（`C` = `calibration.kv_capacity_tokens`，`q` = `q_len` = 256，`R` = `n_workers`）

| 量 | 公式 | C = 170000 时 |
|---|---|---|
| 单一长度 L 的 `num_docs`（工作集 = 1.5 × 单卡） | `round(1.5 × C / (L + q))` | 512: 332；2K: 111；8K: 30 |
| 混合长度的 `num_docs` | `len(lens) × round(1.5 × C / (len(lens) × (mean(lens) + q)))` | `[16384, 512, 2048, 8192]`：4 × 9 = 36 |
| E0 q_cap 扫描的 `num_docs`（单 worker 的 affinity 份额 = 0.5 × 单卡） | `round(0.5 × C / (L + q))` | 512: 111；2K: 37；8K: 10；16K: 5 |
| 容量压力 x × 总容量（E2B） | `round(x × R × C / (L + q))` | 8K：x = 1.0 → 60，x = 1.5 → 91；512：664、996 |
| `rate_rps` | `rate × R × q_cap_eff`（T1） | 取决于 E0 |
| `num_req` | `ceil50(max(1000, rate_rps × D_target))`，`D_target`：E0 = 180 s，E1 = 240 s，E2/E3 = 330 s（理由见 T11） | 取决于 E0 |
| `whale_share`（E2/E3） | 使 `whale_share × rate × R = 1.35`，即巨鲸到达率 = 1.35 × q_cap，`k_b = 2` | `rate = 0.75`、`R = 3` → 0.6；`R = 2` → 0.9 |

`whale_share` 为什么取 0.6 而不是 0.5：`k_b = ⌈λ_b / q_cap⌉` 用上一周期的计数估计 λ_b，本身有 Poisson 噪声。巨鲸到达率是 1.125 × q_cap（份额 0.5）时离阈值 1 太近，q_cap = 2 req/s 时约 18% 的周期会算出 `k_b = 1`；1.35 × q_cap（份额 0.6）时这个比例降到约 1%（q_cap 更大时两者都更小）。原计划写的范围是 40–60%，其中 44% 以下在 0.75 负载、3 卡时 `k_b` 恒为 1。

**`configs/E0.yaml`**（单 worker，q_cap 扫描；并发 profile 不走 YAML，见 T9）

```yaml
experiment: E0
model: Qwen/Qwen3-8B
n_workers: 1
slo_ms: 2000
warmup_frac: 0.10
q_len: 256
control_period_s: 30
cost_model: configs/cost_model_v0.yaml
configs:
  # num_docs = round(0.5 × C / (L + 256))            PLACEHOLDER(E0)：C 从 vLLM 启动日志读出后先填这一项
  # rate 网格 = {0.25, 0.5, 0.75, 1.0, 1.5, 2.0} × 现有 cost model 预测的"全热串行速率" 1000 / prefill_ms(L+256, L)
  #            512: 34 req/s；2K: 31；8K: 23；16K: 17
  # num_req = ceil50(max(1000, rate × 180))
  - {name: qcap_len512_rps008, num_docs: 111, prefix_len: 512,   zipf_s: 0.8, whale_share: 0.0, rate: 8,  rate_unit: rps, num_req: 1450}
  - {name: qcap_len512_rps017, num_docs: 111, prefix_len: 512,   zipf_s: 0.8, whale_share: 0.0, rate: 17, rate_unit: rps, num_req: 3100}
  - {name: qcap_len512_rps025, num_docs: 111, prefix_len: 512,   zipf_s: 0.8, whale_share: 0.0, rate: 25, rate_unit: rps, num_req: 4500}
  - {name: qcap_len512_rps034, num_docs: 111, prefix_len: 512,   zipf_s: 0.8, whale_share: 0.0, rate: 34, rate_unit: rps, num_req: 6150}
  - {name: qcap_len512_rps051, num_docs: 111, prefix_len: 512,   zipf_s: 0.8, whale_share: 0.0, rate: 51, rate_unit: rps, num_req: 9200}
  - {name: qcap_len512_rps068, num_docs: 111, prefix_len: 512,   zipf_s: 0.8, whale_share: 0.0, rate: 68, rate_unit: rps, num_req: 12250}
  # 2K：num_docs 37，rate 8 / 16 / 23 / 31 / 47 / 62
  # 8K：num_docs 10，rate 6 / 12 / 17 / 23 / 35 / 46
  # 16K：num_docs 5，rate 4 / 9 / 13 / 17 / 26 / 34
  # （三组各 6 项，写法同上，名字 qcap_len2k_rpsNNN、qcap_len8k_rpsNNN、qcap_len16k_rpsNNN）
policies: [rr]
seeds: [0]
calibration:
  kv_capacity_tokens: null
  q_cap: {512: null, 2048: null, 8192: null, 16384: null}
```

- q_cap 的定义：该长度下 P99 TTFT ≤ `slo_ms` 的最高一档 `rate`。这里测的是"单 worker 只承担自己那份 affinity 文档"的情形，文档全部放得进显存，热身后几乎全是命中。这个定义对后续实验影响很大，见 5.1 第 1 条。
- 网格是按现有 cost model 猜的，真实拐点可能偏离。3.3 的脚本可以按升序跑、第一档超出 SLO 后停止该长度，或用 `--rate` 做二分；我只要求最终写回 `calibration.q_cap` 的值来自一次真实运行。
- 可选的第二组（团队想量化"q_cap 不唯一"时才跑）：`qcapfull_len8k_rpsNNN`，`num_docs: 30`（单 worker 承担整个 1.5 × 工作集，有驱逐），`rate` 1 / 2 / 3 / 4 / 6 / 8。

**`configs/E1.yaml`**（基础与 SOTA 对比）

```yaml
experiment: E1
model: Qwen/Qwen3-8B
n_workers: 3
slo_ms: 2000
warmup_frac: 0.10
q_len: 256
control_period_s: 30
cost_model: configs/cost_model_v0.yaml
configs:
  # num_docs = round(1.5 × C / 8448)                                   PLACEHOLDER(E0)
  # num_req  = ceil50(max(1000, rate × 3 × q_cap[8192] × 240))         PLACEHOLDER(E0)
  - {name: len8k_s0.8_r0.25, num_docs: 30, prefix_len: 8192, zipf_s: 0.8, whale_share: 0.0, rate: 0.25, rate_unit: x_total_qcap, num_req: 1200}
  - {name: len8k_s0.8_r0.5,  num_docs: 30, prefix_len: 8192, zipf_s: 0.8, whale_share: 0.0, rate: 0.5,  rate_unit: x_total_qcap, num_req: 1200}
  - {name: len8k_s0.8_r0.75, num_docs: 30, prefix_len: 8192, zipf_s: 0.8, whale_share: 0.0, rate: 0.75, rate_unit: x_total_qcap, num_req: 1200}
  - {name: len8k_s0.8_r1.0,  num_docs: 30, prefix_len: 8192, zipf_s: 0.8, whale_share: 0.0, rate: 1.0,  rate_unit: x_total_qcap, num_req: 1200}
policies: [rr, ll, cache, sglang, sglang_tuned, dynamo, ours]
seeds: [0, 1, 2]
calibration:
  kv_capacity_tokens: null                                             # PLACEHOLDER(E0)
  q_cap: {512: null, 2048: null, 8192: null, 16384: null}              # PLACEHOLDER(E0)
```

**`configs/E2.yaml`**（H1：前缀长度 × Zipf，负载固定 0.75）

顶层字段同 E1，只列不同的部分。

```yaml
experiment: E2
configs:
  # num_docs = round(1.5 × C / (L + 256))                              PLACEHOLDER(E0)
  # whale_share = 1.35 / (0.75 × n_workers)，3 卡时 0.6
  # num_req  = ceil50(max(1000, 0.75 × 3 × q_cap[L] × 330))            PLACEHOLDER(E0)
  - {name: len512_s0.8_w0.6_r0.75, num_docs: 332, prefix_len: 512,  zipf_s: 0.8, whale_share: 0.6, rate: 0.75, rate_unit: x_total_qcap, num_req: 1200}
  - {name: len512_s1.2_w0.6_r0.75, num_docs: 332, prefix_len: 512,  zipf_s: 1.2, whale_share: 0.6, rate: 0.75, rate_unit: x_total_qcap, num_req: 1200}
  - {name: len2k_s0.8_w0.6_r0.75,  num_docs: 111, prefix_len: 2048, zipf_s: 0.8, whale_share: 0.6, rate: 0.75, rate_unit: x_total_qcap, num_req: 1200}
  - {name: len2k_s1.2_w0.6_r0.75,  num_docs: 111, prefix_len: 2048, zipf_s: 1.2, whale_share: 0.6, rate: 0.75, rate_unit: x_total_qcap, num_req: 1200}
  - {name: len8k_s0.8_w0.6_r0.75,  num_docs: 30,  prefix_len: 8192, zipf_s: 0.8, whale_share: 0.6, rate: 0.75, rate_unit: x_total_qcap, num_req: 1200}
  - {name: len8k_s1.2_w0.6_r0.75,  num_docs: 30,  prefix_len: 8192, zipf_s: 1.2, whale_share: 0.6, rate: 0.75, rate_unit: x_total_qcap, num_req: 1200}
policies: [cacheroute, cacheroute_affinity]
seeds: [0, 1, 2]
```

**`configs/E3.yaml`**（H2：混合长度，s = 1.2，RATE 4 档）

```yaml
experiment: E3
configs:
  # prefix_len 列表的第一个元素是巨鲸（文档 0）的长度，这里故意让巨鲸是 16K
  # num_docs = 4 × round(1.5 × C / (4 × 7040))                         PLACEHOLDER(E0)
  # num_req  = ceil50(max(1000, rate × 3 × q_cap_eff × 330))           PLACEHOLDER(E0)，q_cap_eff 见 T1
  - {name: lenmix_s1.2_w0.6_r0.25, num_docs: 36, prefix_len: [16384, 512, 2048, 8192], zipf_s: 1.2, whale_share: 0.6, rate: 0.25, rate_unit: x_total_qcap, num_req: 1200}
  - {name: lenmix_s1.2_w0.6_r0.5,  num_docs: 36, prefix_len: [16384, 512, 2048, 8192], zipf_s: 1.2, whale_share: 0.6, rate: 0.5,  rate_unit: x_total_qcap, num_req: 1200}
  - {name: lenmix_s1.2_w0.6_r0.75, num_docs: 36, prefix_len: [16384, 512, 2048, 8192], zipf_s: 1.2, whale_share: 0.6, rate: 0.75, rate_unit: x_total_qcap, num_req: 1200}
  - {name: lenmix_s1.2_w0.6_r1.0,  num_docs: 36, prefix_len: [16384, 512, 2048, 8192], zipf_s: 1.2, whale_share: 0.6, rate: 1.0,  rate_unit: x_total_qcap, num_req: 1200}
policies: [ours, cacheroute, cacheroute_affinity, ours_replicate]
seeds: [0, 1, 2]
```

- 巨鲸取 16K 的理由：P9 与 P7 只有在"P7 想复制、而冷启动代价足够大"的 key 上才会做出不同决定。除巨鲸外，第二热的 key 只占约 12.7% 流量（0.75 负载下约 0.29 × q_cap），`k_b` 恒为 1。所以 E3 能否区分 P7 和 P9，取决于巨鲸的长度；巨鲸是 512 时冷启动代价约 40 ms，两者必然相同。
- 这样分配后，各长度的请求份额是 16K 65.6%、512 17.5%、2K 9.7%、8K 7.1%，平均每个请求约 11900 token。
- 各档下巨鲸的 `λ_b / q_cap`：0.45、0.90、1.35、1.80，对应 `k_b` = 1、1、2、2。低两档没有任何 key 会被复制，见 5.1 第 3 条。

**`configs/E3_ctrl512.yaml`**（E3 对照组：所有前缀 512）

```yaml
experiment: E3_ctrl512
configs:
  # num_docs 与 E3 相同（36），热度分布完全一样，只有长度不同
  # num_req = ceil50(max(1000, rate × 3 × q_cap[512] × 330))           PLACEHOLDER(E0)
  - {name: len512_s1.2_w0.6_r0.75, num_docs: 36, prefix_len: 512, zipf_s: 1.2, whale_share: 0.6, rate: 0.75, rate_unit: x_total_qcap, num_req: 1200}
  - {name: len512_s1.2_w0.6_r1.0,  num_docs: 36, prefix_len: 512, zipf_s: 1.2, whale_share: 0.6, rate: 1.0,  rate_unit: x_total_qcap, num_req: 1200}
policies: [cacheroute, ours_replicate]
seeds: [0, 1, 2]
```

只取 0.75 和 1.0 两档，因为只有这两档 `k_b ≥ 2`，P7 与 P9 才可能不同；只跑 P7 和 P9，因为对照组要回答的就是"两者是否趋同"。
对照组保持文档数不变而不是保持"工作集 = 1.5 × 单卡"（那样是 332 篇），代价是它几乎没有容量压力（工作集约 0.16 × 单卡）。

**`configs/E2B.yaml`**（仅 E2 落入分支 B 时使用：容量压力）

```yaml
experiment: E2B
configs:
  # num_docs = round(x × 3 × C / (L + 256))，x = 工作集 / 总容量         PLACEHOLDER(E0)
  # x = 0.5 这一档就是 E2 已有的配置（1.5 × 单卡 = 0.5 × 总容量），不重跑，分析时直接引用 E2 的结果
  - {name: len512_s0.8_w0.6_r0.75_ws1.0, num_docs: 664, prefix_len: 512,  zipf_s: 0.8, whale_share: 0.6, rate: 0.75, rate_unit: x_total_qcap, num_req: 1200}
  - {name: len512_s0.8_w0.6_r0.75_ws1.5, num_docs: 996, prefix_len: 512,  zipf_s: 0.8, whale_share: 0.6, rate: 0.75, rate_unit: x_total_qcap, num_req: 1200}
  - {name: len8k_s0.8_w0.6_r0.75_ws1.0,  num_docs: 60,  prefix_len: 8192, zipf_s: 0.8, whale_share: 0.6, rate: 0.75, rate_unit: x_total_qcap, num_req: 1200}
  - {name: len8k_s0.8_w0.6_r0.75_ws1.5,  num_docs: 91,  prefix_len: 8192, zipf_s: 0.8, whale_share: 0.6, rate: 0.75, rate_unit: x_total_qcap, num_req: 1200}
policies: [cacheroute, cacheroute_affinity]
seeds: [0, 1, 2]
```

- 只取 s = 0.8：巨鲸之外的流量越平，同时"活着"的文档越多，容量压力越大。512 和 8K 两个长度用来对比"一份副本挤占 0.5% 还是 5% 的单卡容量"。
- 速率仍按 E0 的 q_cap 归一化。容量压力下大量请求不命中，0.75 这一档可能已经过载；真出现时用 `--rate` 降档重跑，并在结果里注明。
- 分支 B 下 E3 的对应版本（`configs/E3B.yaml`）按同一公式派生：混合长度、`num_docs = 4 × round(1.5 × 3 × C / (4 × 7040)) = 108`、`rate` 0.75 和 1.0 两档、策略同 E3。等 E2 的分支确定后再建文件。

### T11 运行次数、每次运行的长度与预算

**运行次数**

| 实验 | 配置数 × 策略数 × seed 数 | 次数 | 团队估计 | 说明 |
|---|---|---|---|---|
| E0 | 24 × 1 × 1（按升序跑、超出 SLO 即停时约 16） | ≤ 24 | 未计入 | 单 worker。另有一次并发 profile 作业，约 10 分钟 |
| E1 | 4 × 7 × 3 | 84 | 约 84 | 一致 |
| E2 | 6 × 2 × 3 | 36 | 约 36 | 一致 |
| E3 主矩阵 | 4 × 4 × 3 | 48 | 约 50 | 团队的 50 应是 48 加一个 1 档、1 seed 的对照（2 次） |
| E3 对照组 | 2 × 2 × 3 | 12 | — | 我的方案是 2 档 × 2 策略 × 3 seed，因为 1 个 seed 的对照无法判断"趋同"是否在方差之内 |
| 合计 E1–E3 | | 180 | 约 170 | 多出的 10 次全部来自对照组 |
| E2B（仅分支 B） | 4 × 2 × 3 | 24 | 未计入 | |

先跑 1 个 seed 的一轮：28 + 12 + 16 + 4 = 60 次。

**每次运行需要多少请求、多长时间**

三个约束，分别来自 P99 的统计精度、热身是否充分、控制周期。

1. **P99 的尾部样本数**。去掉 10% 热身后有效样本 `N_eff = 0.9 × num_req`，P99 以上只有 `0.01 × N_eff` 个样本。即使各请求独立，P99 估计的 95% 置信区间也很宽；排队系统里相邻请求正相关，实际只会更差。

   | `num_req` | `N_eff` | P99 以上的样本数 | 95% 置信区间对应的分位 | 指数尾下 P99 的相对误差 |
   |---|---|---|---|---|
   | 600 | 540 | 5 | P98.2 – P99.8 | −13% / +40% |
   | 1200 | 1080 | 11 | P98.4 – P99.6 | −10% / +20% |
   | 3000 | 2700 | 27 | P98.6 – P99.4 | −7% / +10% |
   | 5000 | 4500 | 45 | P98.7 – P99.3 | −6% / +8% |
   | 10000 | 9000 | 90 | P98.8 – P99.2 | −4% / +5% |

   完成标准"同一配置重跑两次 P99 差异在 10% 以内"、以及 E2 要分辨的 Δ，都要求单次运行的抽样误差明显小于 10%，对应 `num_req` 至少 3000–5000。1200 个请求时，光抽样误差就有 10–20%。

2. **热身覆盖不了"首次触达"**。热身按请求数的前 10% 切。热身结束后才第一次被访问的文档，无论哪种策略都要付一次完整的冷启动。下表是这类请求占有效样本的期望比例（按 T2 的分布算）：

   | 配置 | `num_req` = 1200 | 3000 | 6000 | 12000 |
   |---|---|---|---|---|
   | E1：8K、30 篇、s = 0.8 | 0.26% | 0.01% | 0 | 0 |
   | E2：8K、30 篇、s = 1.2、巨鲸 0.6 | 1.24% | 0.24% | 0.04% | 0 |
   | E2：2K、111 篇、s = 1.2、巨鲸 0.6 | 8.2% | 2.7% | 1.0% | 0.3% |
   | E2：512、332 篇、s = 1.2、巨鲸 0.6 | 28% | 10.5% | 4.8% | 2.0% |
   | E3：混合、36 篇、s = 1.2、巨鲸 0.6 | 1.7% | 0.37% | 0.08% | 0.01% |

   这个比例一旦接近或超过 1%，P99 就由"首次触达的冷启动"决定，而不是由路由策略决定。8K 的冷/热 TTFT 相差 16 倍（约 700 ms 对 43 ms），P99 会在两个模式之间跳。
   8K 配置把 `num_req` 提到 3000 以上可以压到 0.3% 以下；512 和 2K 配置的文档数多，靠加请求数解决不了，见 5.1 第 4 条。

3. **控制周期**。P7–P9 的第一个周期（0–30 s）全部走 power-of-two，之后每 30 s 重新决策一次。负载阶段 330 s 时是 1 个引导周期加 10 个受控周期；10% 热身约 33 s，正好盖住引导周期和第一次放置。负载阶段 120 s 时只有 3 个受控周期，而且热身（12 s）结束时引导周期还剩 18 s 被计入指标。

据此取 `D_target`：E1 = 240 s（没有控制周期，只受约束 1、2 限制），E2/E3 = 330 s，E0 的 q_cap 扫描 = 180 s；并规定 `num_req` 不低于 1000。

`num_req` 取决于 q_cap，而 q_cap 的量级现在不知道（现有 cost model 预测 8K 全热的串行速率约 23 req/s，全冷约 1.4 req/s）。按三种假设列出：

| 假设的 `q_cap[8192]` | E1 四档的 `rate_rps` | E1 四档的 `num_req`（240 s） | E2 的 8K 配置（0.75 档，330 s） |
|---|---|---|---|
| 2 req/s | 1.5 / 3 / 4.5 / 6 | 1000 / 1000 / 1100 / 1450（前两档被下限拉长到 667 s、333 s） | 4.5 req/s，1500 个 |
| 6 req/s | 4.5 / 9 / 13.5 / 18 | 1100 / 2200 / 3250 / 4350 | 13.5 req/s，4500 个 |
| 15 req/s | 11.25 / 22.5 / 33.75 / 45 | 2700 / 5400 / 8100 / 10800 | 33.75 req/s，11150 个 |

低负载档的请求数偏少。低负载下尾部本来就轻，这是可以接受的折中；如果 E0 测出的 q_cap 落在 2 req/s 一侧，约束 1 在所有档位都达不到 3000，需要靠 3 个 seed 合并样本来补（建议阶段 4 除了"各 seed 的 P99 的均值 ± 标准差"，再报一个合并 3 个 seed 有效样本后的 P99）。

**与"每次约 4 分钟"的冲突**

团队的 4 分钟包含 worker 重启。重启耗时 `T_over` 我不知道（3.1 打通后才有实测值），下面按 2 分钟估算；现有脚本里 200 个请求、4 req/s 的负载阶段只有 50 s，所以 4 分钟这个数字本身隐含 `T_over` 约 2–3 分钟。

| 方案 | 负载阶段 | 单次耗时 | 全矩阵（180 次） | 能得到什么 |
|---|---|---|---|---|
| 守住 4 分钟 | 约 120 s | 4 min | 12 h | P7–P9 只有 3 个受控周期；q_cap = 2 req/s 时每次 180–720 个请求，P99 没有意义；q_cap = 6 时 540–2160 个 |
| 本计划 | E1 240 s，E2/E3 330 s | E1 约 6 min，E2/E3 约 7.5 min | 8.4 + 4.5 + 7.5 ≈ 20.4 h | 10 个受控周期；`num_req` 多数在 1000–5000 |
| 本计划，先跑 1 个 seed | 同上 | 同上 | 60 次，约 6.8 h | 能放进 11–12 小时预算；补齐 3 个 seed 另需约 13.6 h |

以上按 `T_over` = 2 分钟、且没有配置被 1000 个请求的下限拉长来算；q_cap 偏小时低负载档会更长（上一张表）。

4 分钟的预算和"P99 有统计意义、控制周期有多个循环"不能同时满足。我的建议是按本计划的长度先跑 1 个 seed 的一轮，再按优先级补 seed（E2 的 8K 和 512、E1 的 0.75 档优先）。
另一个能省时间的办法是用 `/reset_prefix_cache` 代替重启（现有 `run_router.sl` 就是这么做的，失败才重启），180 次可省约 `180 × T_over` ≈ 6 小时，但这与约定规则 3 冲突，见 5.2 第 6 条。

### T12 trace 回放（2.6，最低优先级，最先砍）

**关于数据集，我知道的和不知道的**

以下来自 2026-11-19 读到的 Hugging Face 数据集卡片和预览页，**没有下载文件核实**。

| 项目 | 卡片上的信息 | 未核实或不一致之处 |
|---|---|---|
| 位置 | `sammshen/lmcache-agentic-traces`；另有一份内容相同的 `DiscoPosse/lmcache-agentic-traces` | 哪个是原始发布者没有确认，以 `sammshen` 为准 |
| 规模 | 1 个 split（`train`），Parquet，约 2.37 GB，约 24 880 行，许可 CC-BY-4.0 | 卡片写 787 个会话，预览显示 767 个不同的 `session_id`，两者对不上 |
| 粒度 | 一行是一次 LLM 调用，同一会话的行共享 `session_id` | 没有显式的轮次序号列，会话内的行序是否就是轮次顺序要检查 |
| 列 | `session_id`（字符串，编码了来源、任务、模型）、`model`（4 种）、`input`（OpenAI 格式的 messages 列表，累积的完整历史，长度 2–204）、`output_length`（整数）、`pre_gap`（浮点，秒） | message 内部的键、`content` 是字符串还是分段列表、工具调用怎么表示，都没看到 |
| 时间 | `pre_gap` 是"上一个响应结束到下一个请求发出"的间隔，会话首轮为 0；中位数 0.71 s，均值 2.08 s，最大约 1510 s | **没有绝对时间戳，也没有响应时长**。所以数据集里没有"请求到请求"的原始间隔，也没有会话之间的到达间隔 |
| token | 输入中位数约 2.1 万 token，从约 1.4 万增长到第 50 轮的约 3.5 万 | 卡片没说用的哪个 tokenizer；Qwen3 下的数字要自己算 |

**真实文本带来的问题**

router 现在把 prompt 的字符数当 token 数用：`matched_chars` 返回公共前缀的字符数，`prefill_ms(len(prompt), matched)` 把两者都当 token。数字串下这成立，真实文本下一个 token 平均 3–4 个字符，于是：

- `n` 被高估 3–4 倍，`prefill_ms` 里的二次项被高估约 10 倍，P6 和 P9 的估计、E4 的预测误差全部失真；
- P5 的"16 token 一个 block"按字符算是错的；
- 约定里"`X-Prefix-Len` 缺失时退回 `len(prompt) − 256`"不再成立（trace 里也没有 256 token 的问题）；
- 只用相对大小的策略（P1、P2、P3）不受影响。

本计划的做法是 trace 模式下**发送 token id 列表**：`/v1/completions` 的 `prompt` 字段按 OpenAI 规范可以是整数列表。load_gen 用 Qwen3 tokenizer 预先分好词，`prompt` 里一个元素就是一个 token，router 的 `len(prompt)` 和公共前缀长度仍然以 token 为单位，cost model 不用改。
这需要阶段 1 让 `Req.prompt` 和 `State.matched` 接受 `list[int]`（见 5.2 第 4 条），并在真机上确认 vLLM 0.31.0 接受这种输入、返回的 `prompt_tokens` 等于列表长度。
如果阶段 1 不支持，退路是发文本并新增一个 header 传 token 数，router 按 `n / len(prompt)` 把匹配的字符数折算成 token 数，精度较差。

**任务**

R0 **下载并检查，然后才定字段映射**（在登录节点做，计算节点通常不能联网；Hugging Face 缓存目录指到项目盘，不要放 home）。检查清单：

1. 列名、类型、行数、不同 `session_id` 的个数；787 与 767 的差异是不是重复的 `session_id`。
2. 同一会话的行按文件顺序排列时，`len(input)` 是否单调增加，后一轮的 messages 是否以前一轮的 messages 为前缀（逐条相等）。不满足的会话有多少。
3. message 的键集合；`content` 的类型；工具调用、工具结果怎么表示。
4. `pre_gap` 的单位和分布；`model` 的 4 个取值。
5. 抽 20 个会话用 Qwen3 tokenizer 计数：每轮 token 数的分布，超过 vLLM `max_model_len`（从 worker 的 `/v1/models` 读）的比例。
6. 不同会话首轮输入的公共前缀有多长（同一 agent 框架的 system prompt 和工具定义很可能相同）。
7. 在真机上发一个 token id 列表形式的请求，确认可用且 `prompt_tokens` 等于列表长度。

产出：`docs/PROGRESS.md` 里的一小节，加上代码里一处集中的字段映射常量。目前的假设是 `session → session_id`、`messages → input`、`gap → pre_gap`、`out_len → output_length`，以 R0 的结果为准。

R1 **预处理**：`python load_gen.py trace-prep --dataset sammshen/lmcache-agentic-traces --out data/traces/lmcache_qwen3_v1.npz [--max-turns 20] [--max-prompt-tokens 30000] [--max-gap-s 60]`

- 每条 message 序列化成一段文本（角色标记 + 内容；内容不是字符串时用 `json.dumps(sort_keys=True, ensure_ascii=False)`），**逐条** 分词（不加特殊 token），会话的 token 序列是各条 message 的 token 拼接。这样第 j 轮的 prompt 就是整个序列的一个前缀 `ids[:n_j]`，token 级别的前缀关系由构造保证。
- 每个会话保存：`session_id`、`model`、完整的 `ids`、每轮的 `n_j`、`pre_gap_j`、`output_length_j`。
- 丢弃不满足检查项 2 的会话；每个会话截到 `--max-turns` 轮，且截到最后一个 `n_j ≤ --max-prompt-tokens` 的轮次；`pre_gap` 超过 `--max-gap-s` 的截到该值。
- 打印并保存统计：会话数、请求数、每轮 token 数的分位数。预处理结果的 SHA-256 写进 `meta.json`。

R2 **回放时间表**（open-loop，事先算好，不依赖响应）

- 选会话：用流 `(5,)` 对会话做一次确定性洗牌，取前 `num_sessions` 个。
- 会话起始时刻：数据集里没有，只能合成。用流 `(6,)` 按速率 `session_rate` 生成 Poisson 到达。
- 会话内：`t_{k,0} = S_k`；`t_{k,j} = t_{k,j−1} + (resp_{j−1} + pre_gap_j) / g`，其中 `resp_{j−1} = 0.5 s + output_length_{j−1} × 0.02 s` 是用输出长度重建的"名义响应时长"（数据集没有记录真实响应时长；两个常数可配）。
- `g` 是全局速率缩放：会话到达间隔和会话内间隔同除以 `g`。
- 全部请求按 `t` 排序后编号，之后的哈希、发送、CSV 与合成负载走同一套代码。请求体在发送时现拼（3 万个整数的 JSON 约 200 KB，不能全部预先存下来）。
- header：`X-Doc-Key = session_id`（一个会话一个 key）；`X-Prefix-Len` = 同一会话上一轮的 `n_{j−1}`，首轮为 0，即"靠会话历史最多能复用多少 token"。CSV 的 `prefix_len` 同此。

R3 **配置**（需要扩展 schema，见 5.2 第 5 条）：

```yaml
experiment: E3_trace
configs:
  - name: lmcache_g1.0
    source: trace                                   # 缺省为 synthetic
    trace_file: data/traces/lmcache_qwen3_v1.npz
    num_sessions: 60                                # PLACEHOLDER(R0)
    session_rate: 0.2                               # 会话/秒，g = 1 时     PLACEHOLDER(R0)
    rate: 1.0
    rate_unit: trace_scale                          # rate 即 g
policies: [cache, ours, cacheroute, ours_replicate]
seeds: [0]
```

`num_req` 由选中的会话决定，不在配置里写。

**已知的局限**（都写进结果说明）

- 真实的 agent 是闭环的：上一轮没返回，下一轮不会发。open-loop 回放在过载时会把下一轮提前发出，那一轮就复用不到上一轮的 KV。选 open-loop 是为了满足约定规则 2（各策略的发送时刻完全相同）。
- 会话到达是合成的，不是 trace 里的。
- "一个会话一个 key"会低估复用：不同会话共享的 system prompt 前缀对 P7–P9（按 key 统计）是不可见的，对 P3、P6（按前缀匹配）是可见的。
- 单个请求 1.4–3.5 万 token，单卡 KV 容量只够放 5–10 个会话的上下文，同时活跃的会话数必须很小。

## 4. 验收

### 4.1 本地可验（`fake_worker` 或纯函数，不需要 GPU）

| # | 对应任务 | 命令或做法 | 通过标准 |
|---|---|---|---|
| A1 | T1 | `python load_gen.py plan --config configs/E1.yaml --name len8k_s0.8_r0.75 --seed 0` | 回填前退出码 2 并提示 q_cap 未回填；加 `--q-cap 4` 后退出码 0，打印 `rate_rps = 9.0` |
| A2 | T1 | pytest：混合长度 `[16384, 512, 2048, 8192]`、36 篇 | `doc_len[d] == lens[d % 4]`；`q_cap_eff` 等于手算的调和平均 |
| A3 | T2/T3 | 同一 `(配置, seed)` 运行 `plan --json` 两次；再分别设 `POLICY=rr`、`POLICY=ours`、不同的 `PYTHONHASHSEED`、不同的当前目录各一次 | `workload_sha256` 全部相同；换 seed 后不同 |
| A4 | T2 | pytest：只把 `rate` 从 0.5 改成 1.0 | `key_idx`、文档、问题逐项相同；`t` 恰好是原来的一半（相对误差 < 1e−12） |
| A5 | T2 | pytest：`num_req = 200000`，四种分布（s = 0；s = 0.8；s = 1.2；s = 1.2 且 w = 0.6） | 每个 key 的实际份额与公式值相差 < 0.5 个百分点；w = 0.6 时文档 0 的份额在 0.6 ± 0.005 |
| A6 | T2 | pytest：`w = 0.1`、5 篇、s = 1.2 | 报错"巨鲸不是最热 key"，退出码 2 |
| A7 | T2/T4 | pytest：w = 0.6、`num_req = 1200`，seed 0–199 | 每个 seed 最终的最热份额都在 0.6 ± 0.02 内；`key_stream_attempt > 0` 的 seed 占 8%–24%（理论值 15.7%，200 个 seed 下约 ±3 个标准差） |
| A8 | T3 | pytest：用 T2 的字节模板拼出的请求体 | `json.loads` 能解析，字段与 `real_ttft.py` 的请求体一致，另多出的只有 header |
| A9 | T5/T6 | 起 2 个 `fake_worker`（8001、8002）和 router，`python load_gen.py run --config tests/data/tiny.yaml --name t --seed 0 --out /tmp/x.csv --meta /tmp/x.meta.json`（200 个请求、文档 512、20 req/s） | 退出码 0；CSV 表头与约定逐字相同，200 行，`failed` 全 0，`prompt_tokens == prefix_len + 256`；`meta.json` 有 `loadgen` 键且 `valid_loadgen` 为真 |
| A10 | T5 | 同 A9，但直接对 `tests/stubs.py` 的故障桩发送（每 10 个请求里 1 个 500、1 个挂起），`--timeout-s 2` | 失败行的 `ttft_ms`、`prompt_tokens`、`cached_tokens` 为空且 `failed = 1`；`fail_reasons` 的计数与桩的注入一致；退出码 3 或 4 |
| A11 | T5 | 同 A9，对一个每个请求固定延迟 3 s 的桩发送 | 总耗时 ≈ 预计时长 + 3 s，而不是"请求数 × 3 s"（证明不等待之前的响应）；`lag_ms.p99 < 10` |
| A12 | T5 | pytest：桩全部返回 500 | 派发在失败数超过阈值后停止，CSV 仍有 `num_req` 行，退出码 4 |
| A13 | T6 | A9 之前先放一个含其他键的 `meta.json` | 运行后其他键原样保留，`loadgen` 键被写入 |
| A14 | T7 | `python load_gen.py list --config configs/E2.yaml --field configs` | 输出 6 行配置名 |
| A15 | T9 | 对 `fake_worker` 运行不带参数的 `real_ttft.py` | stdout 的列与 `ttft_8b_13955170.txt` 相同 |
| A16 | T9 | 对 `fake_worker` 运行 `--concurrency 1,2,4 --modes cold,hot,mixed --q-len 256 --lengths 512 --repeats 2 --out /tmp/p.csv` | 行数 = 2 × [(1+1) + (2+2+2) + (4+4+4)] = 40；`cold` 行 `cached_tokens = 0`；同一突发内 `send_off_ms` 最大值 < 5 |
| A17 | T10 | 对每个 YAML 运行 `plan --all --q-cap 4` | 全部退出码 0；打印的 `working_set_x_single` 在回填后与注释里的目标一致（1.5、0.5 等） |
| A18 | T12 R1 | pytest：用 3 个手写的小会话跑预处理 | 第 j 轮的 `ids[:n_j]` 是第 j+1 轮的前缀；不满足前缀关系的会话被丢弃 |

### 4.2 必须上 CARC 真机验

| # | 对应任务 | 做法 | 通过标准 |
|---|---|---|---|
| B1 | T5 | 3 个 vLLM worker + router（`POLICY=cache`），跑 E1 的 0.5 档、seed 0 | `n_token_mismatch = 0`；`cached_all_zero` 为假；失败率 < 0.5%；`lag_ms.p99 < 10 ms`；`late_frac = 0` |
| B2 | T3 | 同一 `(配置, seed)` 分别用 `rr` 和 `ours` 各跑一次 | 两个 `meta.json` 的 `workload_sha256` 相同，且等于本地 `plan` 算出的值 |
| B3 | T5 | E1 的 1.0 档用 `rr` 跑一次（预计过载） | 进程按时结束（总时长 ≤ 预计时长 + 超时），退出码 3 或 4，CSV 行数正确，router 和 worker 没有因文件描述符耗尽而报错 |
| B4 | T9 | 单 worker 上不带参数运行 `real_ttft.py` | 与 `ttft_8b_13955170.txt` 偏差 ≤ 5%（即阶段 0.4） |
| B5 | T9 | 单 worker 上运行 T9 的 E0 命令 | 产出 `results/E0/profile_conc.csv`；`hot` 行 `cached_tokens ≥ n − 16` 的比例 ≥ 95%（16K × 并发 8 那一格可以例外，但要记下来） |
| B6 | T10 | E0 回填后，对 E1/E2/E3 的每个配置运行 `plan --all` | 无 `PLACEHOLDER` 残留；预计时长落在 `D_target` 的 ±10% 内（被 1000 下限拉长的除外）；E2/E3 再交给 `tools/check_kb.py` |
| B7 | T12 | R0 的检查清单全部有结论；回放一次 `lmcache_g1.0` | 每个成功请求的 `prompt_tokens` 等于发送的列表长度；token 数的中位数与卡片的"约 2.1 万"同量级；把 `g` 改成 2.0 后总时长约减半 |

## 5. 风险与未决问题

### 5.1 需要团队拍板或需要 E0 数据的事

1. **q_cap 的定义决定了整个实验落在什么负载区间。** 按本文的定义（单 worker 只承担自己的 affinity 份额，几乎全是命中），8K 的 q_cap 会接近全热速率（cost model 预测串行约 23 req/s）。那么 E1 的 0.25 档对 `rr`、`ll` 来说可能已经过载（每个 worker 约 6 req/s，而全冷只能做约 1.4 req/s），四档里它们可能没有一档有效。反过来，如果按"单 worker 承担整个 1.5 × 工作集"来测，q_cap 会低得多，cache-aware 的策略在四档里都很轻松，彼此拉不开。同一个 q_cap 还决定 `k_b`。我的建议是用 affinity 定义，并让 E1 在看到 E0 结果后有权把档位改成更低的一组（例如 0.1 / 0.25 / 0.5 / 0.75）；需要团队确认。
2. **平稳负载下，复制的冷启动代价在指标里几乎看不见。** 巨鲸的 `k_b` 一旦稳定，副本只创建一次。而且第一个周期走 power-of-two，会把巨鲸铺到所有 worker 上，等到第一次放置时两个目标 worker 都已经是热的，连那一次冷启动都没有。这使 E2 几乎必然落入分支 B 或 C。若想让冷启动代价反复出现，负载需要"热点漂移"（每隔若干周期换一篇文档当巨鲸）。这是对负载模型的扩展，不在现有 schema 里，本文没有实现，只在这里提出。
3. **"E3 的每个配置至少有一个 key 的 `k_b ≥ 2`"在低负载档不可能满足。** 0.25 档的总负载是 0.75 × q_cap，任何 key 都不可能超过 q_cap；0.5 档需要巨鲸份额 > 66.7%。按本文的配置（份额 0.6），四档的 `k_b` 是 1、1、2、2。0.5 档的巨鲸到达率是 0.90 × q_cap，离阈值很近，`k_b` 会在周期之间来回跳（q_cap = 2 req/s 时约 21% 的周期为 2）。请团队在两个做法里选：把 2.5 的检查放宽为"只要求 `rate × whale_share × n_workers > 1` 的配置"，或者把 E3 的档位改成 0.5 / 0.75 / 1.0 / 1.25 并把份额提到 0.7。
4. **文档数随前缀长度变化，会把"首次触达"的比例混进 E2 的长度对比。** 按"工作集 = 1.5 × 单卡容量"，512 要 332 篇、8K 只要 30 篇。巨鲸占 60% 后，512 配置在 `num_req` 为 1200–6000 时有 5%–28% 的有效样本是热身之后才第一次访问的文档，12000 个请求时仍有 2%（T11 的表）；8K 配置在 3000 个请求时只有 0.24%。E2 比的是不同长度下的 Δ，这个混杂因素需要处理。建议阶段 4 在离线分析时标出"首次触达"的请求（由 CSV 的 key 序列就能确定），分别报告含与不含它们的 P99。另一个办法是在序列开头加一段"每篇文档访问一次"的预热段，这改变了负载定义，需要团队同意。
5. **4 分钟预算与统计要求的冲突**，见 T11。需要团队确认：接受每次 6–7.5 分钟、先跑 1 个 seed；或者守住 4 分钟并接受 P7–P9 只有 3 个受控周期。
6. **`cached_tokens` 可能全为 0。** 据我所知，vLLM 需要启动参数 `--enable-prompt-tokens-details` 才会在 usage 里返回 `cached_tokens`；现有 `run_router.sl` 的启动命令里没有这个参数，而 `real_ttft.py` 在字段缺失时会静默记成 0。0.31.0 是否仍然需要它，我没有验证。已有的 profile 文件里热请求的 `cached_tokens` 非零，说明当时那次运行是能拿到的。本文加了 `cached_all_zero` 警告，但根治要靠阶段 0/3 在启动命令里确认。
7. **E3 巨鲸的长度**取 16K 是我定的（理由见 T10）。如果团队更想看"热 key 是短前缀"的情形，把列表顺序改成 `[512, ...]` 即可，不需要改代码。
8. **E3 对照组的范围**：我取 2 档 × P7/P9 × 3 seed = 12 次，并保持文档数为 36。团队原估计似乎只有 2 次。
9. **只拿到 2 张卡时**：`x_total_qcap` 的速率自动按 `n_workers = 2` 缩小，但巨鲸份额要从 0.6 提到 0.9 才能保持 `λ_b = 1.35 × q_cap`，这时其余文档只剩 10% 流量，实验的性质变了。届时需要重新商量。
10. **trace 回放**：数据集没有绝对时间戳和响应时长，"按原始时间间隔回放"只能做到"会话内的思考间隔是原始的，响应时长和会话到达是重建的"。是否值得做，建议等 R0 的检查结果出来再定。

### 5.2 对约定（`00_contracts.md`）的修改建议

1. **CSV 增加一列 `send_lag_ms`**（实际发出时刻相对计划时刻的延迟）。现在只能把汇总值放进 `meta.json`，逐请求的延迟无处可放。不采纳也不影响本计划。
2. **写明 `meta.json` 的分工**：`load_gen.py` 只写顶层键 `loadgen`，其余由 `run_one.sl` 写，双方都用"读入—改自己的键—原子写回"。并在 4.3 的健全性检查里加上"同一 `(实验, 配置, seed)` 下各策略的 `loadgen.workload_sha256` 相同"。
3. **混合长度时 router 的 `Q_CAP` 取什么值没有规定。** `calibration.q_cap` 是按长度分的，`Q_CAP` 是标量。建议规定：`Q_CAP` 取 `load_gen.py plan --json` 输出的 `q_cap_eff`（单一长度时就是该长度的 q_cap，混合时是按流量加权的调和平均），由 `run_one.sl` 传给 router。
4. **`Req.prompt` 的类型**从 `str` 放宽为 `str | list[int]`，`State.matched` 对两者都按"元素个数"算公共前缀。这是 trace 模式让 router 仍以 token 为单位的前提；合成负载不受影响。同时把"`X-Prefix-Len` 缺失时退回 `len(prompt) − 256`"限定为只对合成负载有效。
5. **YAML schema 的说明性补充**（不改已有字段）：
   - `prefix_len` 为列表时，文档 d 的长度是 `列表[d mod 长度]`，列表第一个元素是最热文档的长度；
   - `whale_share > 0` 时巨鲸是文档 0，计入 `num_docs`，其余文档按 Zipf 分 `1 − whale_share`；
   - trace 模式新增 `source: trace`、`trace_file`、`num_sessions`、`session_rate`，以及 `rate_unit: trace_scale`；目录结构里加 `data/traces/`（不进 git）。
6. **规则 3（每次运行前重启 worker）**：如果预算紧，可以考虑改为"先调用 `/reset_prefix_cache`，并用一次冷请求验证 `cached_tokens = 0`，验证不过才重启"。180 次运行可省约 6 小时。是否值得为此放宽规则，由团队决定；本计划不依赖它。
7. **`calibration` 的唯一来源**：现在每个实验 YAML 各有一份 `calibration`，E0 之后要回填 5–6 个文件，容易不一致。建议规定只有 `configs/E0.yaml` 里的那份有效，其他文件用一个路径引用它。在约定修改之前，本计划按"各文件各自回填"实现，并由 `plan --all` 打印各文件的 calibration 值供人核对。
8. **热身按请求数的前 10% 切**，对 P7–P9 来说是否应改为"按时间切，且不少于一个控制周期"，请阶段 4 的计划一并考虑（见 T11 约束 3）。

## 6. 预计工作量与可并行性

| 任务 | 工作量（code agent） | 前置 | 可并行 |
|---|---|---|---|
| T1–T4 配置、生成、哈希、自检 | 约 0.5 天 | 无 | 与阶段 1 完全并行；完成后 `tools/check_kb.py` 即可开工 |
| T5–T7 发送、CSV、`meta.json`、命令行 | 约 0.5 天 | T1–T4 | 用 `fake_worker` 和故障桩自测，不依赖 router；与 router 联调（A9）需要阶段 1 的 header 解析 |
| T8 测试支撑 | 约 2 小时 | 无 | `fake_worker` 的 usage 块与阶段 1 协调 |
| T9 `real_ttft.py` | 约 2 小时 | 无 | 独立；B4、B5 需要节点 |
| T10 `configs/` 初稿 | 约 1 小时 | T1 | 独立；E0 之后的回填约 0.5 小时，回填后跑 B6 |
| T11 | 不是编码任务 | E0、3.1 的 `T_over` 实测值 | 团队决定运行长度后，只需改 `num_req` |
| T12 trace 回放 | R0 约 2 小时（含下载 2.4 GB）；R1–R3 约 0.5–1 天 | T5–T7；5.2 第 4 条 | 排在全部主实验之后；进度落后时整项砍掉 |

合计（不含 T12）约 1.5 天，其中真机验收 B1–B3 需要一次约 30 分钟的 3 卡会话，可以与阶段 3.1"单次运行打通"合并进行。
