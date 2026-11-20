# 02 阶段 1：router 扩展核心部分（步骤 1.1–1.6、1.10）

本文件遵守 `docs/plans/00_contracts.md`（下称"约定"）。只写计划，不写实现代码。
凡是我认为约定需要补充或修改的地方，都没有自行偏离，统一列在 §5.3。

阅读提示：§3.0 先给出模块边界和 8 个关键设计决定（D1–D8），后面的任务 T1–T13 都引用它们。

---

## 1. 目标与范围

**交付**

1. `router.py` 重构：worker 列表可配置（1.1）、header 解析与原样转发（1.2）、逐决策 JSONL 日志（1.3）、
   控制周期回调 `on_tick` 的宿主与 `control` 日志行的写出通道。
2. `cost_model.py` + `configs/cost_model_v0.yaml`（1.4）。
3. `policies/` 包：`Req / State / Policy` 接口、命中估计器、注册表（1.5）；
   `rr / ll / cache / ours` 迁移为 P1 / P2 / P3 / P6，`lt / p2c / hash` 保留（1.5）；
   新增 P4 `sglang` / `sglang_tuned`、P5 `dynamo`（1.6）。
4. `fake_worker.py` 的小扩展（只为测试服务，默认行为不变）。
5. `tests/` 下的 pytest（1.10），含迁移前后等价性测试。

**不包含**

- P7 / P8 / P9 / P10 的算法（1.7–1.9，另一份计划）。本文件只保证接口能承载它们（T4、T8）。
- `load_gen.py`、Slurm 脚本、`analysis/`、`tools/`。本文件只说明它们需要从 router 得到什么（§5.3）。
- 任何实验数字。本步骤的全部测试都跑在 `fake_worker` 上，**不产生也不允许引用任何实验数字**（T13.5）。

---

## 2. 依赖

| 依赖 | 说明 |
|---|---|
| 约定 §3 | `POLICY` 取值与 P1–P9 语义 |
| 约定 §4 | 环境变量、三个 header、决策日志 schema、`control` 行 |
| 约定 §5 | `Req / State / Policy` 接口；状态更新留在 router |
| 约定 §6 规则 5 | `prefill_ms` 系数不许改 |
| Python 包 | 运行时新增 `pyyaml`；测试新增 `pytest`。本地 `venv/` 目前只有 fastapi 0.162 / starlette 1.10 / uvicorn 0.54 / httpx 0.28 / anyio 4.16，**没有 pyyaml 和 pytest**，需要 `venv/bin/pip install pyyaml pytest` 并进阶段 0 的 `env/versions.txt`。异步测试用 anyio 自带的 pytest 插件（`@pytest.mark.anyio`），不引入 pytest-asyncio |
| `03_stage1_replication_policies.md`（1.7–1.9） | 反向依赖：它依赖本文件 T4（接口）和 T8（`on_tick` 宿主）。T4 合入后即可并行开工。本文件已按它的要求对齐：`now` 与日志 `ts` 同一时钟、`on_tick` 的返回值原样写出、`kv_capacity_tokens` 经 `POLICY_PARAMS` 传入 |
| `04_stage2_loadgen_configs.md` | load_gen 发三个 header、靠状态码判失败（依赖本文件 D6）；fake_worker 的 usage 块两边共用，格式以它的 T8 为准（本文件 T12）；故障桩 `tests/stubs.py` 两边共用 |
| `06_stage4_analysis.md` | 它的 T4.2 已定义命中估计偏差（`belief_mismatch`）和 oracle-cache 误差分解；本文件 T5.5 不另立口径 |
| E0 | `kv_capacity_tokens`（D1 用）由 E0 回填；回填前默认不淘汰 |

本步骤不需要 GPU。全部验收项里只有 §4.2 的几条必须上 CARC。

---

## 3. 任务分解

### 3.0 总览

**文件清单**

| 文件 | 动作 | 内容 |
|---|---|---|
| `router.py` | 重写 | `Settings`、`DecisionLogger`、`create_app()`、请求处理、`RelayResponse`、ticker。模块末尾保留 `app = create_app(Settings.from_env())`，入口仍是 `uvicorn router:app` |
| `cost_model.py` | 新建 | `CostModel`、`PiecewiseMaxV1`、`FORMS`、`load_cost_model()` |
| `configs/cost_model_v0.yaml` | 新建 | 现有系数 |
| `policies/__init__.py` | 新建 | 注册表 `REGISTRY`、`register()`、`make_policy()` |
| `policies/base.py` | 新建 | `Req`、`State`、`Ticket`、`Policy`、`PolicyContext` |
| `policies/cache_est.py` | 新建 | 命中估计器 `PrefixCacheEst`、`LruCacheEst` |
| `policies/rr.py` `ll.py` `cache.py` `ours.py` | 新建 | P1 / P2 / P3 / P6 |
| `policies/sglang.py` | 新建 | P4 两个变体 |
| `policies/dynamo.py` | 新建 | P5 |
| `policies/extra.py` | 新建 | `lt / p2c / hash`（不进实验矩阵） |
| `fake_worker.py` | 小改 | `create_app(cfg)` 工厂、请求记录、闸门、usage、可选淘汰（T12） |
| `tests/stubs.py` | 新建或补充 | 故障桩，与 04 计划共用（T12） |
| `pytest.ini` | 新建 | 3 行，见 T13.1（约定目录结构里没有，见 §5.3-C3） |
| `tests/*` | 新建 | 见 T13 |

`test_worker.py`、`real_ttft.py`、`load_gen.py`、`run_router.sl` 本步骤不动。

**关键设计决定**

| 编号 | 决定 | 默认 | 理由（细节见对应任务） |
|---|---|---|---|
| D1 | 命中估计器可切换：`lru`（按 `X-Doc-Key`、容量受限、尾部优先淘汰）或 `prefix`（现有的无界排序前缀表） | `lru`，容量未给时不淘汰 | 无界表在容量压力下必然高估命中；E2 分支 B 专门加容量压力。T5 |
| D2 | 所有策略的最终平局用同一个带种子的随机数打破 | `random` | 现有"取最小下标"在低负载时把所有冷文档都放到 worker 0，是实现假象。T4.5 |
| D3 | 某 worker 上未出首 token 的请求数回到 0 时，把 `pending_ms` 归零 | 开 | 浮点加减有残差（实测 `5.7e-14`），会让"相等"的 est 被噪声决定。T6.3 |
| D4 | D1–D3 各有一个"legacy 值"，三者同时取 legacy 值时新 router 与现 `router.py` 逐决策、逐 bit 一致 | — | 这就是 1.5 的迁移等价性测试。T9 |
| D5 | 转发**原始字节**，不重新序列化 JSON | — | 现代码 `json=body` 会改变字节；约定要求 body 一致。T2 |
| D6 | 透传上游状态码 | — | 现代码永远回 200，load_gen 无法判定 `failed`。T6.1 |
| D7 | 日志热路径只做 `json.dumps` + `list.append`，I/O 在单线程 executor 里 | 1 s 或 256 行刷一次 | 不阻塞事件循环。T7 |
| D8 | `prefill_ms(n, c, conc=0)` 从第一天起带并发度参数，v0 忽略它 | — | E0 重新拟合加并发项时调用方不用改。T3 |

D1–D3 的默认值与现有行为不同，**需要团队确认**（§5.2-Q1）。如果团队不同意，改回 legacy 只需要在 `POLICY_PARAMS` 里写三个键，代码不用动。

**router 级参数**（放在 `POLICY_PARAMS` JSON 的顶层保留键里，原因见 §5.3-C1）

| 键 | 类型 | 默认 | legacy 值 | 含义 |
|---|---|---|---|---|
| `cache_model` | str | `"lru"` | `"prefix"` | D1 |
| `kv_capacity_tokens` | int \| null | `null` | — | `lru` 每个 worker 的容量（token）。`null` = 不淘汰。E0 之后由 `run_one.sl` 从实验 YAML 的 `calibration.kv_capacity_tokens` 传入 |
| `kv_block_tokens` | int | `16` | — | `lru` 模式下 `matched` 向下取整到这个粒度（vLLM block 大小） |
| `tie_break` | str | `"random"` | `"first"` | D2 |
| `tie_seed` | int | `0` | — | 平局随机数种子，也是 `p2c` 和 P7–P9 power-of-two 的随机源 |
| `pending_snap_zero` | bool | `true` | `false` | D3 |

---

### T1（1.1）worker 列表与 `Settings`

**文件**：`router.py`

```
@dataclass(frozen=True)
class Settings:
    workers: tuple[str, ...]
    policy: str                    # POLICY，默认 "rr"
    params: dict                   # 解析后的 POLICY_PARAMS，默认 {}
    cost_model_path: str           # COST_MODEL，默认 "configs/cost_model_v0.yaml"
    router_log: str                # ROUTER_LOG，默认 "router_decisions.jsonl"
    control_period_s: float        # CONTROL_PERIOD_S，默认 30
    q_cap_raw: str | None          # Q_CAP 原始字符串，不在这里解释
    @classmethod
    def from_env(cls, env: Mapping[str, str] = os.environ) -> "Settings"
```

`workers` 的解析规则（纯函数 `parse_workers(env) -> tuple[str, ...]`）：

1. `WORKERS` 已设置且去掉空白后非空：按 `,` 切分，每项 `strip()`，去掉末尾的 `/`，丢弃空项。
2. 否则退回 `N_WORKERS`（默认 `2`），生成 `http://localhost:{8001+i}`。与现代码一致。
3. 校验：每项必须以 `http://` 或 `https://` 开头；不能有重复项；至少 1 项。不满足时启动失败并打印出错的那一项。
4. `WORKERS` 和 `N_WORKERS` 同时设置且数量不一致：以 `WORKERS` 为准，向 stderr 打一行 warning。
5. 数量不是 2 或 3 时打一行 warning 但不拒绝（E0 的单卡 RATE 扫描如果走 router 需要 N = 1，见 §5.2-Q9）。

`POLICY_PARAMS` 解析：`json.loads`，必须是 object，否则启动失败。键校验放在 `make_policy()`（T4.4）。

其他数值变量解析失败一律启动失败，不静默用默认值。

`create_app(settings: Settings) -> FastAPI` 是唯一的构造入口；测试直接传 `Settings`，不依赖进程环境变量。
模块导入时除了读取 `COST_MODEL` 文件外不做任何 I/O：日志文件和 `httpx.AsyncClient` 都在 lifespan startup 里打开。

httpx 客户端：`httpx.AsyncClient(timeout=httpx.Timeout(None), limits=httpx.Limits(max_connections=None, max_keepalive_connections=100))`。
现代码用默认上限 100 条连接，过载时请求会在 router 的连接池里排队而不被 `in_flight` 之外的任何东西看见，所以去掉上限。

新增两个只读端点（约定没有，见 §5.3-C4）：

- `GET /health` → `200 {"ok": true, "policy": ..., "n_workers": ...}`，供 `run_one.sl` 探活（现脚本探 `/docs`，仍可用）。
- `GET /router/info` → 生效配置（workers、policy、合并后的全部参数及其默认值、cost model 的 `describe()`、cache model）、
  计数器（见 T2、T6、T7）、当前 `in_flight / pending_ms / cache_size`。供 `run_one.sl` 存进 `meta.json`，也供测试断言。

只代理 `POST /v1/completions`。其他路径返回 404（vLLM benchmark CLI 在阶段 0 是直连 worker 的，不经过 router）。

---

### T2（1.2）header 解析与原样转发

**文件**：`router.py`，纯函数 `make_req(headers, prompt: str, seq: int) -> tuple[Req, int]`（第二个返回值是"用了哪些回退"的位掩码）。

处理顺序：

1. `raw = await request.body()`；`body = json.loads(raw)`。解析失败 → `400 {"error": {"message": ..., "type": "router_bad_request"}}`，不写决策行。
2. `prompt = body.get("prompt")`；不是 `str` → 400（同上）。router 只读 `prompt`，不读也不改其他字段。
   约定里 `Req.prompt` 是 `str`。04 计划为 trace 回放提议放宽成 `str | list[int]`（发 token id 列表）；
   团队采纳后的改动点见 §5.3-C5，都在本任务和 T5.3 之内。
3. `n = len(prompt)`。数字串下 1 字符 = 1 token，与现代码一致。真实 trace 下这不是 token 数，见 §5.3-C5。
4. `prefix_len`：
   - `X-Prefix-Len` 存在且是非负十进制整数 → 取该值；大于 `n` 时截到 `n` 并记一次异常计数。
   - 缺失或非法 → `max(0, n - 256)`（约定 §4 的回退）。
5. `key`：
   - `X-Doc-Key` 存在且非空 → 取该值。
   - 缺失 → `"h:%08x" % zlib.crc32(prompt[:prefix_len].encode())`；`prefix_len == 0` 时用 `prompt[:1024]`。
     注意不能照搬现 `pick_hash` 的 `prompt[:1024]`：512 token 前缀时前 1024 字符包含一半问题，每个请求的 key 都不同。
6. `req_id`：`X-Req-Id` 存在且非空 → 取该值；缺失 → `"auto-%08d" % seq`（`seq` 是 router 进程内的请求序号，从 0 开始）。

**缺 header 时的行为**：不拒绝，按上面回退继续路由，每种回退各有一个计数器（`/router/info` 的
`missing_req_id / missing_doc_key / missing_prefix_len / bad_prefix_len`），每种首次出现时向 stderr 打一行 warning。
回退值带固定前缀（`auto-`、`h:`），分析脚本的健全性检查可以据此判定"这次运行有请求没带 header"并把运行标为无效。
这样现有的 `load_gen.py`（不带 header）在阶段 2 完成前仍能跑通 router。

**转发**（D5）：

- body：`content=raw`，即收到的原始字节。不用 `json=body`（httpx 会用 `separators=(",", ":")` 重新序列化，字节会变）。
- 请求 header 白名单：`content-type`（缺失时补 `application/json`）、`accept`、`authorization`、
  `x-doc-key`、`x-req-id`、`x-prefix-len`。其余不转发。vLLM 忽略未知 header；转发三个 `X-` 是为了 fake_worker 能记录、
  真机上能在抓包或日志里对上号。
- 响应：状态码透传（D6）；`media_type` 取上游的 `content-type`，缺失时 `text/event-stream`；
  额外加响应 header `X-Router-Worker: <下标>`（测试和调试用，load_gen 可以不理会）。
- 响应体用 `aiter_bytes()` 逐块转发，不解码。

---

### T3（1.4）`cost_model.py` 与 `configs/cost_model_v0.yaml`

**YAML 布局**

```yaml
name: v0
form: piecewise_max_v1            # 公式族，决定用哪个类解释 coef
units: {n: tokens, c: tokens, out: ms}
fit:                              # 只做记录，代码不读
  source: ttft_8b_13955170.txt
  model: Qwen/Qwen3-8B
  gpu: L40S
  vllm: 0.31.0
  concurrency: 1
coef:
  floor_base: 28
  floor_per_tok: 0.0018
  compute_base: 5
  per_new_tok: 0.067
  attn: 0.0000036
```

小数一律写成普通十进制（`0.0000036`），不要写 `3.6e-6`：PyYAML 对不带小数点或不带指数符号的科学计数法会解析成字符串。
加载时对每个系数做 `isinstance(v, (int, float)) and not isinstance(v, bool)` 检查，不通过就报错。

**代码结构**

```
class CostModel:
    name: str; form: str; path: str; coef: dict[str, float]
    def prefill_ms(self, n: int, c: int, conc: int = 0) -> float
    def describe(self) -> dict        # name / form / coef / 文件 sha256，给 /router/info 和 meta.json

class PiecewiseMaxV1(CostModel):      # form == "piecewise_max_v1"
    REQUIRED = ("floor_base", "floor_per_tok", "compute_base", "per_new_tok", "attn")

FORMS: dict[str, type[CostModel]] = {"piecewise_max_v1": PiecewiseMaxV1}

def load_cost_model(path: str | None = None) -> CostModel
```

`PiecewiseMaxV1.prefill_ms` 的算式必须与现代码**同构、同运算顺序**，才能逐 bit 相等：

```
c = min(max(c, 0), n)                       # 对合法输入无影响
m = n - c
floor   = floor_base + floor_per_tok * n
compute = compute_base + per_new_tok * m + attn * (m * c + m * m / 2)
return max(floor, compute)                  # conc 被忽略
```

`load_cost_model(path)`：`path` 为 `None` 时取环境变量 `COST_MODEL`，再没有就取 `configs/cost_model_v0.yaml`。
相对路径先按当前工作目录找，找不到再按 `cost_model.py` 所在目录找。文件不存在、`form` 不在 `FORMS` 里、
`coef` 缺键或多键，都直接抛错让 router 启动失败。**不设硬编码兜底系数**，否则配置写错会被悄悄掩盖。

**重新拟合的模型怎么接入（D8）**

- 调用方只有两处：`State.est()` 和 `State.dispatch()`（T4.2）。它们从第一天起就写成
  `cost.prefill_ms(req.n, matched, self.in_flight[i])`。
- `conc` 的定义固定为：**做决策时该 worker 上已派发、尚未结束的请求数，不含本请求**。
  E0 的"并发度 k"测量对应 `conc = k - 1`。`tools/fit_cost_model.py` 必须按这个定义拟合。
- 新模型 = 一个新 `form` 名 + 一个新类注册进 `FORMS` + 一个新 YAML（如 `configs/cost_model_v1.yaml`，
  多一个并发项系数）。切换只改 `COST_MODEL`。`State`、策略、router 都不动。新旧两套文件并存，满足约定规则 5。
- 并发项的具体函数形式不在本步骤决定（属于 3.4）。提醒 3.4：`pending_ms` 已经把"排在前面的 prefill"算了一遍，
  并发项如果也表达排队，会重复计算（§5.2-Q7）。

`fake_worker.py` 里那份 `prefill_ms` **保持独立拷贝**，不改成 import `cost_model`：fake worker 不应随 `COST_MODEL` 变化，
T3 的金标准测试也不拿它当参照。

**测试**（`tests/test_cost_model.py`）

1. `test_v0_bitwise_equals_legacy`：测试文件里放一份现 `router.py` 第 64–68 行 `prefill_ms` 的逐字拷贝作为冻结参照。
   在网格 `n ∈ {1, 16, 100, 256, 512, 768, 1024, 2048, 2304, 4096, 8192, 8448, 16384, 16640, 32768}` ×
   `c ∈ {0, 1, 16, n//2, n-256, n-16, n-1, n}`（只取 `0 ≤ c ≤ n`）加上 10000 组带种子的随机 `(n, c)` 上，
   断言 `==`（不是 `approx`）。同时断言 `conc ∈ {0, 1, 7}` 结果相同。
2. `test_v0_golden_values`：写死几个值，防止参照和实现一起被改：

   | (n, c) | 期望值 |
   |---|---|
   | (1024, 0) | 75.49543680000001 |
   | (8192, 0) | 674.6599552 |
   | (16384, 0) | 1585.9118208 |
   | (8448, 0) | 699.4796672000001 |
   | (8448, 8192) | 43.2064 |
   | (8192, 8176) | 42.745599999999996 |
   | (768, 512) | 29.3824 |
   | (16640, 16384) | 57.952 |

3. `test_v0_yaml_literal`：读 `configs/cost_model_v0.yaml`，断言五个系数等于 `28 / 0.0018 / 5 / 0.067 / 0.0000036`（守住规则 5）。
4. `test_loader_errors`：缺文件、未知 `form`、缺系数、系数是字符串，各自抛 `ValueError` / `FileNotFoundError`。
5. `test_new_form_plugs_in`：测试里临时注册一个带 `conc_slope` 的假 `form`，写一个临时 YAML，
   断言 `State.est()` 的结果随 `in_flight[i]` 变化，而 `State` 和策略代码没有任何分支。这证明 D8 的接入方式成立。

---

### T4（1.5）`Req / State / Policy` 接口

**文件**：`policies/base.py`、`policies/__init__.py`

#### T4.1 `Req`

```
@dataclass(frozen=True, slots=True)
class Req:
    req_id: str
    key: str
    n: int             # len(prompt)
    prefix_len: int    # 0 ≤ prefix_len ≤ n
    prompt: str
```

#### T4.2 `State`

状态**只有一份**，由 `create_app()` 构造，挂在 `app.state.rs`。类定义放在 `policies/base.py`
（约定 §5 的标题就是"策略接口（`policies/`）"，而且策略的单元测试不应该需要 import FastAPI）。
"状态更新留在 router"的落实方式：`State` 的三个修改方法只允许 `router.py` 调用，策略只能调用只读方法；
T13 的 `test_policy_contract` 对每个策略断言 `pick()` 前后状态完全相同。

```
class State:
    # —— 约定 §5 规定的字段 ——
    n_workers: int
    in_flight: list[int]             # 已派发、流未结束
    pending_ms: list[float]          # 已派发、未出首 token 的请求的 cost 之和
    pending_tok: list[int]           # 同上，按 n 求和（lt 用）
    # —— 本计划补充的只读字段（P4、P5 需要，见 §5.3-C2）——
    pending_cnt: list[int]           # 未出首 token 的请求数
    pending_prefill_tok: list[int]   # 未出首 token 的请求的 (n - 派发时的 matched) 之和
    in_flight_tok: list[int]         # 流未结束的请求的 n 之和（不去重）
    cost: CostModel
    cache: CacheEst                  # T5

    # —— 只读方法（策略可调用）——
    def matched(self, req, i) -> int
    def est(self, req, i) -> float           # pending_ms[i] + cost.prefill_ms(req.n, matched(req, i), in_flight[i])
    def matched_vec(self, req) -> list[int]
    def est_vec(self, req) -> list[float]
    def cache_size(self, i) -> int           # worker i 上估计缓存的 token 总数
    def active_tok(self, i) -> int           # 流未结束的请求占用的 token 数，同 key 的共享前缀只算一次
    def key_active(self, i, key) -> bool     # worker i 上是否有该 key 的在途请求

    # —— 只允许 router.py 调用 ——
    def begin(self, req) -> None             # 算好并缓存 matched_vec / est_vec
    def dispatch(self, req, i) -> Ticket
    def first_token(self, t: Ticket) -> None
    def finish(self, t: Ticket) -> None
```

`begin(req)` 把两个向量各算一次并存进 `self._memo = (req, matched, est)`；`matched()/est()` 在 `req is self._memo[0]`
时直接读缓存，否则现算（单元测试可以不调 `begin`）。三个修改方法都把 `_memo` 置空。
这样每个请求的命中查询恰好做 N 次，不随策略内部调用次数增长。

```
@dataclass(slots=True)
class Ticket:
    worker: int; key: str; n: int; prefix_len: int
    cost: float          # 派发时算的 prefill_ms，之后原样减掉
    new_tok: int         # n - 派发时的 matched
    released: bool = False     # pending 是否已减
    finished: bool = False
```

三个修改方法的精确语义见 T6.3。

#### T4.3 `Policy` 与 `PolicyContext`

```
class PolicyContext:
    n_workers: int
    params: dict                  # 合并默认值之后、属于该策略的参数
    cost: CostModel
    router_params: Mapping        # router 级保留键的生效值（只读）。P9 的容量代价项从这里读 kv_capacity_tokens
    control_period_s: float
    q_cap: float | None           # 标量 Q_CAP。按前缀长度分的值由 03 计划自己的参数 q_cap_by_len 传
    rng: random.Random            # random.Random(tie_seed)，平局与 p2c 用；策略也可以自带随机源
    def choose(self, cands: list[int]) -> int  # D2，见 T4.5

class Policy:
    name: str = ""                              # 等于 POLICY 取值，写进日志的 policy 字段
    PARAMS: dict[str, object] = {}              # 参数名 → 默认值
    NEEDS: frozenset[str] = frozenset()         # P7–P9 写 {"q_cap"}
    def __init__(self, ctx: PolicyContext)
    def pick(self, req: Req, state: State, now: float) -> int
    def on_tick(self, state: State, now: float) -> dict | None     # 默认返回 None
```

router 对策略的保证（P7–P9 可以依赖）：

- 每个通过校验的请求**恰好调用一次** `pick()`，并且一定派发到它返回的 worker。所以策略可以在 `pick()` 里
  给自己的私有计数器加一（例如每个 key 的周期内到达数、`prefix_len`）。
- `pick()` 和 `on_tick()` 都在事件循环线程里同步执行，互相之间、与状态更新之间不会交错，不需要加锁。两者内部不能 `await`。
- `now` 是 `time.time()`（unix 秒），与决策行的 `ts` 是**同一个值**。这是 03 计划的要求（它把 `now` 直接写进 `control` 行的 `ts`）。
  单调时钟在求时间差上更严谨，但一次运行只有几分钟，系统时钟跳变的风险可以忽略；两份计划保持一致更重要。
  ticker 内部的睡眠仍按单调时钟排程（T8）。
- 策略构造时能拿到的东西都在 `PolicyContext` 里。03 计划的构造签名
  `PeriodicReplicationPolicy(name, n_workers, period_s, q_cap, params, prefill_ms, decide_k)` 由它的注册代码从 ctx 取值填入：
  `ctx.n_workers`、`ctx.control_period_s`、`ctx.q_cap`、`ctx.params`、`ctx.cost.prefill_ms`（`conc` 有默认值，可以按两参数调用）。
- `pick()` 返回值必须是 `0 ≤ i < n_workers` 的 `int`。不满足或抛异常时 router 返回 500 并在 stderr 打 traceback，
  不做兜底路由：策略的 bug 应该让这次运行失败，而不是变成一个悄悄走了 rr 的数据点。
- 策略可以有私有状态（rr 的指针、P7 的路由表），但不能写 `State`。

#### T4.4 注册表

`policies/__init__.py`：

```
REGISTRY: dict[str, type[Policy]] = {}
def register(name: str) -> Callable        # 类装饰器，同时设置 cls.name = name；重名抛错
def make_policy(name, *, n_workers, params, cost, control_period_s, q_cap_raw) -> Policy
```

- `__init__` 显式 import 本步骤的模块（`rr, ll, cache, ours, sglang, dynamo, extra`）。
  对 1.7–1.9 的模块名（`cacheroute`、`ours_replicate`、`kvrouting`）用 `importlib.import_module` 逐个尝试，
  只吞掉"这个模块本身不存在"的 `ModuleNotFoundError`（判断 `e.name`），模块内部的 import 错误照常抛出。
  这样两份计划的实现可以先后合入而不互相改 `__init__`。
- `make_policy` 的参数校验：`允许的键 = router 级保留键 ∪ 所有已注册策略的 PARAMS 键`。
  不在允许集合里的键 → `ValueError`（拼写错误在启动时暴露）。属于别的策略的键 → 忽略并在 stderr 打一行。
  这样 `run_matrix.sl` 可以对同一个配置的所有策略传同一份 `POLICY_PARAMS`。
  值的类型必须与默认值的类型一致（int 与 float 互通；默认值为 `None` 的接受数字）。
- `name` 不在 `REGISTRY` → `ValueError`，消息里列出全部可用名字。
- `NEEDS` 里有 `"q_cap"` 而 `Q_CAP` 未设置 → `ValueError`（约定："P7–P9 必填"）。

#### T4.5 统一的平局规则（D2）

`ctx.choose(cands)`，`cands` 是按下标升序的候选列表：

```
if len(cands) == 1: return cands[0]
if tie_break == "first": return cands[0]
return cands[rng.randrange(len(cands))]      # "random"
```

每个策略先按自己的规则筛出"并列最优"的集合，再调用 `choose`。"并列"指数值**严格相等**（`==`），不设 epsilon。

为什么默认不用 `first`：冷文档在所有 worker 上 `matched = 0`；低负载时到达时刻大概率所有 `in_flight` 都是 0。
`first` 会把它放到 worker 0。P3 之后永远跟着命中走，于是所有文档都堆在 worker 0；P2、P5、P6 也有同样的初始偏置。
现代码没有明显表现出这个问题，是因为字符级前缀匹配在随机数字串之间有 1–2 个字符的偶然匹配，起了伪随机的作用，
而且之前只在 RATE = 4 的高并发下跑过。参考实现里，vLLM production-stack 的 prefix-aware 路由在匹配到的端点里随机取一个，
Dynamo 在 `temperature = 0` 时对并列的最小 cost 也是随机取一个。这两点是我的记忆，**需对照官方文档核实**：
前者查 production-stack 的 `routing_logic.py` 里 prefix-aware 路由选端点的那一行，后者见 T11 核实清单第 5 条。

---

### T5（1.5）命中估计器：设计问题的回答

**文件**：`policies/cache_est.py`

#### T5.1 现状的三个问题

1. **不淘汰**。`seen[i]` 只增不减。工作集是单卡 KV 容量的 1.5 倍时：rr 下每个 worker 都会见到全部文档，
   vLLM 一定淘汰；P6 在负载高时把热文档分流到别的 worker，时间一长"每个 worker 都见过大多数文档"，
   router 认为到处都命中，实际只有容量以内的部分命中。一次误判的代价是 `prefill_ms(8448, 0) - prefill_ms(8448, 8192) ≈ 656 ms`。
   E2 分支 B（主观概率 45%）要把工作集加到总容量的 1.5 倍，那时无界表完全不可用。
2. **粒度比 vLLM 细**。字符级匹配会把两篇无关文档开头碰巧相同的 1–2 位数字算成"命中 1–2 token"。
   vLLM 按 16 token 的 block 命中，这种匹配实际是 0。它不影响 cost（差 0.1 ms），但会左右 P3 的冷放置（见 T4.5）。
3. **慢**。`os.path.commonprefix` 是 Python 层逐字符循环，现代码每次决策调用它 8–14 次（3 个 worker 时）。
   在开发机上的微基准（3 个 worker、每个 `seen` 400 条；只是为了说明量级，不是实验数字）：

   | 前缀长度 | 现 `pick_cache_only` + cost | 现 `pick_ours` + cost |
   |---|---|---|
   | 512 | 0.12 ms | 0.07 ms |
   | 8192 | 1.9 ms | 1.1 ms |
   | 16384 | 3.9 ms | 2.2 ms |

   8K 以上已经**超过 1.3 要求的 1 ms**。

内存倒不是实际问题：每次运行都重启 router，1200 个请求 × 8.4 KB 约 10 MB。

#### T5.2 接口

```
class CacheEst:
    name: str
    def match(self, i: int, req: Req) -> int                  # 只读
    def insert(self, i: int, req: Req, matched: int) -> None  # 派发时调用；matched 是插入前的 match 值
    def size(self, i: int) -> int                             # 估计缓存的 token 总数（P4 的"最小树"用）
    def evicted(self, i: int) -> int                          # 累计淘汰的 token 数（/router/info 用）
```

两个实现都是纯 Python、不依赖 router，可以被离线工具直接 import 来重放日志（T5.5 用到）。

#### T5.3 `PrefixCacheEst`（`cache_model = "prefix"`，legacy）

- 结构与现代码相同：每个 worker 一个保持有序的 `list[str]`，`bisect.insort` 插入，`match` 取左右邻居的最长公共前缀长度。无界，字符级，不取整。
- 唯一的改动是把 `os.path.commonprefix` 换成等价但快的 `lcp(a, b) -> int`：先比较 `a[:k] == b[:k]`（`k = min(len)`），
  不等时对"第一个不同的位置"做二分，每步比较一个切片（C 层 memcmp）。结果与原函数的长度完全相同，
  所以不影响等价性；同样的微基准下 3 个 worker 的全部匹配合计约 0.02 ms。
- `size(i)`：累加每次插入的 `len(prompt) - matched`，即"新增的不重复字符数"，等价于一棵 radix 树的大小。
- 用途：T9 的等价性测试；真实 trace 回放（会话的前缀逐轮增长，只有真正的文本前缀匹配才对，见 §5.2-Q10）；
  以及作为 `lru` 的对照做消融。

#### T5.4 `LruCacheEst`（`cache_model = "lru"`，默认）

目标是用最少的状态镜像 vLLM 的行为：容量按 token 计、最久未用的先淘汰、同一个请求的 block 从尾部开始淘汰。

每个 worker 一个 `collections.OrderedDict[str, int]`（条目 id → token 数，表头是最久未用）和一个总数 `tot[i]`。条目有两种：

- **文档条目**：id = `req.key`，值 = 该 key 在这个 worker 上估计仍在缓存里的前缀长度。
- **尾巴条目**：id = `"\x00" + req.req_id`，值 = `n - prefix_len`（问题部分，占 KV 但不会被复用）。
  只在 `kv_capacity_tokens` 不为 `null` 时存储（不淘汰时存它们没有意义，还会无限增长）。
  尾巴必须计入：512 token 前缀 + 256 token 问题时，尾巴占每个请求 KV 的三分之一，不计会把可容纳的文档数高估约 1.5 倍。
  header 值里不可能出现 `\x00`，所以不会与真实 key 冲突。

```
match(i, req):
    e = d[i].get(req.key)
    if e is None: return 0
    m = min(req.prefix_len, e)
    return (m // B) * B                      # B = kv_block_tokens

insert(i, req, matched):
    sfx = req.n - req.prefix_len
    tot[i] += sfx
    if cap is not None and sfx > 0:
        d[i]["\x00" + req.req_id] = sfx      # 先放尾巴：它比同一请求的文档条目更早被淘汰
    old = d[i].pop(req.key, 0)
    new = max(old, req.prefix_len)
    d[i][req.key] = new                      # pop 再赋值 = 移到最近使用端
    tot[i] += new - old
    if cap is not None:
        while tot[i] > cap and len(d[i]) > 1:
            k0 = next(iter(d[i])); v0 = d[i][k0]
            need = tot[i] - cap
            if v0 <= need:
                del d[i][k0]; tot[i] -= v0; ev[i] += v0
            else:
                d[i][k0] = v0 - need         # 只淘汰尾部；原地赋值不改变它在 LRU 里的位置
                tot[i] -= need; ev[i] += need
```

边界情况：

- `len(d[i]) > 1` 的条件保证单个超过容量的请求不会把自己淘汰掉。
- `cap is None` 时 `tot[i]` 仍然累加尾巴（只是不存条目），所以 `size(i)` 在两种容量设置下含义一致：累计放进去、还没被淘汰的 token 数。
- 同一个 key 的 `prefix_len` 在不同请求间变化时取最大值。
- 完全相同的 prompt 重发：`match` 返回 `prefix_len`，而 vLLM 实际命中接近 `n`。合成负载的问题部分是随机的，不会出现这种情况。

**我对 vLLM 淘汰行为的理解（需对照 vLLM 0.31.0 源码核实）**：空闲 block 进入一个队列，请求结束时它的 block
按**逆序**入队（尾部 block 先被复用），命中一个空闲的缓存 block 会把它从队列里取出，新分配从队头取。
要核实的三点：(a) 0.31.0 仍是这个"按释放时间的 LRU + 尾部优先"；(b) 在途请求的 block 被钉住、不可淘汰；
(c) 启动日志里的容量是 block 数 × 16。本模型没有模拟 (b)，也用"派发时刻"而不是"结束时刻"作为最近使用时间；
`max_tokens = 1` 时两者相差一个 TTFT，影响的只是同时在途的少数几个条目的相对顺序。

#### T5.5 默认值，以及怎么从日志里量出估计与实际的差距

**默认**：`cache_model = "lru"`，`kv_block_tokens = 16`，`kv_capacity_tokens = null`。

- 容量为 `null` 时启动打一行 warning："未设置 kv_capacity_tokens，命中估计不淘汰"。此时在合成负载上
  `lru` 与 `prefix` 的差别只剩 T5.1 的第 2 点。
- E0 得到容量后，`run_one.sl` 把它放进 `POLICY_PARAMS`。**所有策略用同一个值**（公平性）。
- 所有用到命中信息的策略（P3–P6，以及 P7–P9 的 `est` 日志）都通过 `State.matched()` 读同一个估计器。
  真实的 SGLang 用带 LRU 淘汰的近似文本前缀树，真实的 Dynamo 用 worker 上报的 KV 事件；我们统一成一个估计器，
  这一点要在 slides 的 "reimplementation" 说明里写明。

**量化方法。** 分析在阶段 4 实现，`06_stage4_analysis.md` 的 T4.2 已经定义了口径，本计划不另立一套，只保证日志里有所需字段
并补充两点建议。按 `req_id` 把决策行和 load_gen 的 CSV 合并，对每个请求：

```
m = matched[worker]                 # router 的估计（决策行）
a = cached_tokens                   # vLLM 的实际值（CSV，来自 usage）
belief_mismatch : |m - a| > 64      # 06 计划的定义，容差 4 个 block
```

06 计划已有的两个量：`belief_mismatch_pct`，以及用真实命中重算预测
`est' = pending_ms[worker] + prefill_ms(n, a)` 得到的 `mape_oracle_cache_pct`。`mape_pct − mape_oracle_cache_pct`
就是"预测误差里来自命中估计的部分"，剩下的才是排队模型的误差。这直接回应 TA 关心的问题。

本计划建议阶段 4 再加两个量（§5.3-C8）：

1. 把 mismatch 按方向拆开：`false_hit`（`m − a > 64`，router 以为命中、实际没命中，说明淘汰没被模型捕捉到）和
   `false_miss`（`a − m > 64`，模型淘汰得太早，或别的请求刚把它暖好）。两个方向的修正办法相反，合在一起看不出该调大还是调小容量。
2. `token_err = Σ|m − a| / Σ prompt_tokens`，与 KV hit rate 同一口径。

06 计划写的是"router 的命中表从不淘汰"，那是现状；采用 D1 之后，容量回填了的运行里 router 会淘汰，`belief_mismatch_pct` 度量的就是镜像模型的残余误差。
另外 04 计划指出 vLLM 可能需要 `--enable-prompt-tokens-details` 才返回 `cached_tokens`；没有它，以上全部量都算不出来。

交叉检查：按决策行的 `worker` 分组求 `Σ cached_tokens`，应与该 worker `/metrics` 里
`vllm:prefix_cache_hits_total` 的增量一致（现 `run_router.sl` 已经在抓这个指标）。

**用一次 P1 运行校准容量，不需要额外的 GPU 时间**：rr 的决策不依赖命中估计，所以它的日志是无偏的真值来源。
离线对这份日志用不同的 `kv_capacity_tokens` 重放 `LruCacheEst`（按决策行的顺序对 `worker` 调 `match` 再 `insert`），
取 `token_err` 最小的容量，与 vLLM 启动日志的容量对比。两者相差超过 10% 说明镜像模型有系统性偏差，要回到 T5.4 的核实清单。
建议把这个重放函数放进 `analysis/analyze.py` 或 `tools/`（§5.3-C8）。

---

### T6（1.5）请求处理流程与状态更新时机

**文件**：`router.py`

#### T6.1 流程

```
POST /v1/completions:
    raw  = await request.body()
    body = json.loads(raw)                      # 失败 → 400
    req, flags = make_req(request.headers, body["prompt"], seq)     # T2

    # ======== 原子区开始：到 logger.write 为止不允许出现 await ========
    now = time.time()                           # 同时是决策行的 ts
    t0  = time.perf_counter_ns()
    state.begin(req)
    w = policy.pick(req, state, now)            # 校验返回值；异常 → 500
    matched = state.matched_vec(req); est = state.est_vec(req)
    inf = state.in_flight[:]; pend = state.pending_ms[:]            # 加上本请求之前的快照
    ticket = state.dispatch(req, w)
    t1  = time.perf_counter_ns()
    logger.write({决策行})                       # T7
    start_ticker_once(now)                      # T8
    # ======== 原子区结束 ========

    try:
        up_req = client.build_request("POST", workers[w] + "/v1/completions", content=raw, headers=fwd)
        up = await client.send(up_req, stream=True)
    except (httpx.HTTPError, OSError) as e:
        state.finish(ticket)
        return JSONResponse(502, {"error": {"message": str(e), "type": "router_upstream_error", "worker": w}})
    except BaseException:                       # 包括取消
        state.finish(ticket); raise

    return RelayResponse(up, ticket, state,
                         status_code=up.status_code,
                         media_type=up.headers.get("content-type", "text/event-stream"),
                         headers={"X-Router-Worker": str(w)})
```

原子区的意义：asyncio 是单线程的，`pick` 和 `dispatch` 之间没有 `await` 就不会有别的请求插进来，
所以策略看到的状态和日志里记的快照一定是同一个，`dispatch` 也一定建立在这个状态上。**这是硬性要求**，T13 的等价性测试依赖它。

为了让这一点由结构保证而不是靠自觉，原子区里从 `t0` 到 `t1` 的部分实现成一个**同步**函数
`route_once(state, policy, req, now) -> tuple[Ticket, dict]`（返回的 dict 就是决策行），处理函数只调用它再 `logger.write`。
同步函数里写不了 `await`；测试也可以不起任何服务直接调用它（T13.3 的决策耗时测试）。

#### T6.2 `RelayResponse`

`StreamingResponse` 的子类。清理必须是**确定性**的，不能依赖异步生成器被垃圾回收时才跑的 `finally`：

```
class RelayResponse(StreamingResponse):
    body iterator:
        async for chunk in up.aiter_bytes():
            state.first_token(ticket)           # 幂等：只有第一次生效
            yield chunk
    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            state.finish(ticket)                # 同步、幂等，必须放在任何 await 之前
            with anyio.CancelScope(shield=True):
                await up.aclose()
```

背景：本地这版 uvicorn 报告的 ASGI `spec_version` 是 2.3，Starlette 因此走"监听断连 + 取消任务组"的路径。
取消可能落在 `send()` 上（生成器此时停在 `yield`，不会被显式关闭），也可能落在生成器内部的 `await` 上。
而且在被取消的作用域里，`finally` 中的任何 `await` 会立刻再次被取消，所以状态归还必须是同步代码并且排在最前，
关闭上游连接要放进 shield。

#### T6.3 状态更新的精确时机

| 事件 | 发生在 | 更新（按顺序） |
|---|---|---|
| **派发** `dispatch(req, i)` | `pick` 返回后、同一个原子区内 | `c = matched(req, i)`；`cost = cost.prefill_ms(n, c, in_flight[i])`（与 `est` 里的 prefill 项是同一个数）；`pending_ms[i] += cost`；`pending_tok[i] += n`；`pending_prefill_tok[i] += n - c`；`pending_cnt[i] += 1`；`in_flight[i] += 1`；`in_flight_tok[i] += n`；活跃 key 引用计数加一（该 key 首次活跃时 `active_tok += prefix_len`），`active_tok += n - prefix_len`；`cache.insert(i, req, c)` |
| **首个响应块** `first_token(t)` | 从上游读到第一个 chunk 时，转发给客户端之前 | 若 `t.released` 则直接返回。否则 `pending_ms[w] -= t.cost`；`pending_tok[w] -= t.n`；`pending_prefill_tok[w] -= t.new_tok`；`pending_cnt[w] -= 1`；若 `pending_snap_zero` 且 `pending_cnt[w] == 0` 则 `pending_ms[w] = 0.0`（D3）；`t.released = True` |
| **结束** `finish(t)` | 流正常结束、上游报错、连接 worker 失败、客户端断开、请求被取消，全部走 T6.1 / T6.2 的同一处 | 若 `t.finished` 则直接返回。若未 `released`，先执行一遍上一行的归还。然后 `in_flight[w] -= 1`；`in_flight_tok[w] -= t.n`；活跃 key 引用计数减一（归零时 `active_tok` 减去首次活跃时加的那个 `prefix_len`），`active_tok -= n - prefix_len`；`t.finished = True` |

前三项（`pending_ms`、`pending_tok`、`in_flight`）和 `cache.insert` 的顺序、时机与现代码完全一致。新增字段只给 P4、P5 用。

说明与边界：

- **命中表是乐观插入的**：派发时就认为 worker 已有这个前缀，与现代码一致。紧接着到来的同一 key 的请求会被估计为命中。
  真实 vLLM 里两个请求如果落在同一个调度步，第二个可能不命中；这会表现为 T5.5 的 `false_hit`，可以量出来。
- **出错不回滚命中表**（与现代码一致）。失败率 ≥ 0.5% 的运行本来就无效；单次失败只会让一个 key 在一个 worker 上被高估，直到它下次被访问。
- **上游返回非 2xx**：错误 JSON 的第一个 chunk 触发 `first_token`，流结束触发 `finish`，状态码透传给客户端。
- **"首个 chunk = 首个 token"** 沿用现代码的假设。vLLM `/v1/completions` 的流里第一个 SSE 事件就带第一个 token，成立；
  `/v1/chat/completions` 会先发一个只有 role 的空事件，不成立，所以本步骤不支持 chat 接口。
- **客户端在首 token 之前断开**：router 要等到上游吐出第一个 chunk、尝试向客户端发送失败时才会发现并清理。
  load_gen 的 `timeout=None`，实验里不会出现这种情况，不为它加主动探测（§5.1-R6）。
- `pending_ms` 不随时间衰减：一个已经算了 600 ms 的 680 ms 冷请求仍按 680 计。这是现有模型的性质，本步骤不改，E4 会量到它。

---

### T7（1.3）决策日志

**文件**：`router.py`，类 `DecisionLogger`

#### T7.1 行格式

与约定 §4 的 schema **字段完全一致，不多不少**：

```
{"type":"decision","ts":<time.time()>,"req_id":str,"key":str,"policy":str,"worker":int,"n":int,
 "matched":[int×N],"est":[float×N],"in_flight":[int×N],"pending_ms":[float×N],"decision_us":float}
```

- `ts`：原子区开始时的 `time.time()`，与传给 `pick()` 的 `now` 是同一个值。
- `policy`：`policy.name`（`sglang_tuned` 与 `sglang` 因此可以区分）。
- `matched / est / in_flight / pending_ms`：T6.1 里在 `dispatch` **之前**取的快照。
- `est` 和 `pending_ms` 写成 `round(x, 3) + 0.0`（微秒精度；`+ 0.0` 把 `-0.0` 变成 `0.0`）。
- `decision_us = round((t1 - t0) / 1000, 1)`，计时范围是 `begin + pick + 取快照 + dispatch`，即"为这个请求做路由所需的全部状态操作"。
  不含 body 解析（任何代理都要做）和日志序列化（记录自身在计时结束后才能构造）。这两段另行累计，
  在 `/router/info` 里给出 `parse_us` 和 `log_us` 的均值与最大值，验收时三者相加看是否 < 1 ms。
- 序列化：`json.dumps(rec, separators=(",", ":"))`，一行一个对象，UTF-8。

**每个策略都有 `est[]`**：`est` 向量由 router 在 `begin(req)` 里通过 `State.est_vec()` 统一计算，与策略是否使用无关。
rr、ll、P4、P5、P7–P9 的日志里都有它，并且都用同一个命中估计器和同一个 cost model。E4 用 `est[worker]`。

`control` 行：`on_tick` 返回的 dict 原样写出，router 只在缺少时补上 `type / ts / policy` 三个键；走同一个 logger（T8）。

#### T7.2 写入方式（D7）

```
class DecisionLogger:
    def __init__(self, path, flush_interval_s=1.0, flush_lines=256)
    def open(self) -> None              # lifespan startup：建目录，open(path, "w")，建单线程 executor，起 flusher 任务
    def write(self, rec: dict) -> None  # 热路径
    async def aclose(self) -> None      # lifespan shutdown
```

- **热路径 `write`**：`json.dumps` 后 `self._buf.append(line)`，行数达到 `flush_lines` 时 `self._wake.set()`。
  没有 I/O，没有 `await`。微基准下一行的 `json.dumps` 约 2–3 µs。
- **flusher 任务**：`await` "`_wake` 被置位或 `flush_interval_s` 超时"；把 `self._buf` 整个换成新列表；
  把换下来的那批交给**单线程** `ThreadPoolExecutor`（单线程保证顺序）执行 `f.write("\n".join(lines) + "\n"); f.flush()`，
  并 `await` 它完成后再进入下一轮。磁盘写不在事件循环线程上发生。CARC 的 `/project`、`/scratch` 是网络文件系统，
  写入偶尔会卡几十毫秒，这是必须放到线程里的原因。
- **关闭 `aclose`**：取消 flusher；等在途的那次 executor 写完成；同步写出剩余 buffer；`f.flush()`、`os.fsync()`、`close()`；关 executor。
- **异常退出兜底**：`atexit` 注册一个同步函数，文件仍打开时把 buffer 写完。
- 文件用 `"w"` 打开（截断）。每次运行有自己的文件名；如果 router 在一次运行中途重启，状态已经丢了，这次运行本来就无效。
- lifespan 关闭顺序：取消 ticker → `logger.aclose()` → `client.aclose()`。

**对编排脚本的要求**（写进 §5.3-C6）：必须用 SIGTERM 结束 router 并 `wait`（现 `run_router.sl` 的 `kill $RP; wait $RP` 就是 SIGTERM）；
先停 load_gen 再停 router；建议 uvicorn 加 `--timeout-graceful-shutdown 5`，否则有挂住的流时 router 不退出。
`kill -9` 最多丢 1 秒的行，分析阶段"决策行数 ≠ 请求数"的检查会把这次运行标为无效。

"日志行数等于请求数"的精确含义：`type == "decision"` 的行数 = 通过 T2 校验并做了路由决策的请求数。
转发失败（502、上游 5xx、客户端断开）的请求**也有**决策行；被 400 拒绝的没有。

---

### T8（1.5）`on_tick` 的宿主

**文件**：`router.py`

- 只有当 `type(policy).on_tick is not Policy.on_tick`（策略重写了它）时才启动 ticker。P1–P6 没有 ticker，日志里也不会有 `control` 行。
- 周期起点是**第一个请求的到达时刻**，不是 router 启动时刻。
  否则 router 启动到负载开始之间的空等会让第一个周期的计数偏少，而且每次运行偏的量不同。
  03 计划两种起点都能工作（它按实际经过时间算 λ），并且也推荐从第一个请求起算。
- 第 k 次回调（k = 1, 2, …）的目标时刻是"第一个请求到达 + k × `CONTROL_PERIOD_S`"。排程用单调时钟、按绝对时刻睡眠，不累积漂移；
  传给 `on_tick` 的 `now` 是 `time.time()`，与 `pick` 的 `now` 同一时钟：

```
# 第一个请求到达时：m_first = time.monotonic()，然后 create_task(_ticker())
async def _ticker():
    k = 1
    while True:
        await asyncio.sleep(max(0.0, m_first + k * T - time.monotonic()))
        now = time.time()
        rec = policy.on_tick(state, now)                     # 同步调用
        if rec is not None:
            rec.setdefault("type", "control"); rec.setdefault("ts", now); rec.setdefault("policy", policy.name)
            logger.write(rec)
        k += 1
```

- `on_tick` 抛异常：stderr 打 traceback，`/router/info` 的 `tick_errors` 加一，ticker 继续。
  `run_one.sl` 在收尾时应检查 `tick_errors == 0`，否则把运行标为无效。
- 关闭时取消 ticker，不补最后半个周期的回调。
- `rec` 的内容由 03 计划的任务 D 定义（它自己带 `type / ts / policy`）；router 原样写出，只在这三个键缺失时补上。
  router 不解释、不校验其余字段，只要求它能被 `json.dumps`。
- 第一个周期内没有回调，策略自己在 `pick()` 里处理"第一个周期全部走 power-of-two"。

---

### T9（1.5）迁移 `rr / ll / cache / ours`，保留 `lt / p2c / hash`

每个策略先求出候选集合，再 `return self.ctx.choose(cands)`。N = 1 时所有策略返回 0。

| ID | `POLICY` | 文件 | 规则 | 参数 |
|---|---|---|---|---|
| P1 | `rr` | `policies/rr.py` | 私有指针 `self._next`；返回它并 `(self._next + 1) % N`。不看 `State` | 无 |
| P2 | `ll` | `policies/ll.py` | `cands = {i : in_flight[i] == min(in_flight)}` | 无 |
| P3 | `cache` | `policies/cache.py` | 先取 `matched` 最大的集合，再在其中取 `in_flight` 最小的集合 | 无 |
| P6 | `ours` | `policies/ours.py` | `cands = {i : est(req, i) == min_j est(req, j)}` | 无 |
| — | `lt` | `policies/extra.py` | `cands = {i : pending_tok[i] == min}` | 无 |
| — | `p2c` | `policies/extra.py` | `a, b = ctx.rng.sample(range(N), 2)`；`in_flight[a] <= in_flight[b]` 取 a，否则 b | 无 |
| — | `hash` | `policies/extra.py` | `zlib.crc32(req.prompt[:1024].encode()) % N`（保持现状） | 无 |

与现代码逐条对照（`tie_break = "first"` 时 `choose` 取最小下标）：

- `rr`：相同。
- `ll`：`in_flight.index(min(in_flight))` = 最小值里的最小下标。相同。
- `cache`：现代码的循环只在严格更优时才换 `best`，结果是 `(matched, -in_flight)` 字典序最大者里的最小下标。相同。
- `ours`：现代码只在严格更小时才换，结果是最小 est 里的最小下标；`prefill + pending` 与 `pending + prefill` 浮点相等。相同。

**迁移等价性测试**（`tests/test_legacy_equivalence.py`，1.5 的验收项）

- `tests/legacy_ref.py`：把现 `router.py` 第 15–91 行（状态变量、七个 `pick_*`、`matched_chars`、`prefill_ms`）和
  `relay()` 里对状态的三处更新**逐字**搬进一个类 `LegacyRouter(n_workers, policy)`，提供
  `arrive(prompt) -> worker`、`first(handle)`、`finish(handle)`。文件头写明拷贝自哪个 git commit。这个文件此后不许再改。
- 被测对象：`State` + `make_policy`，参数取 legacy 值：`cache_model = "prefix"`、`tie_break = "first"`、`pending_snap_zero = false`。
- 操作序列生成器（带种子）：16 篇文档，长度在 `{64, 512, 2048, 8192}` 里循环取，其中 3 篇与另一篇共享前半段
  （触发部分前缀匹配）；prompt = 文档 + 256 位随机数字，5% 的概率原样重发一条旧 prompt，5% 的概率只发文档本身。
  200 次到达，与 `first`、`finish` 两种完成事件随机交错：每个请求的 `first` 一定在它的 `finish` 之前或被跳过
  （跳过 = 出错或断开的路径）。
- 每个操作之后断言：到达操作选中的 worker 相同；`in_flight` 相等；`pending_tok` 相等；
  `pending_ms` **逐元素 `==`**；到达操作时 `state.matched_vec(req)` 等于参照对每个 worker 的 `matched_chars`。
- 参数化：策略 `rr / ll / cache / ours / lt / hash` × N ∈ {2, 3} × 种子 {0, 1, 2}。`p2c` 用了全局随机数，不参与。

---

### T10（1.6）P4 SGLang-style

**文件**：`policies/sglang.py`，两个注册名共用一个实现；`sglang_tuned` 是只覆盖默认值的子类。

**参数**（全部经 `POLICY_PARAMS`）

| 参数 | `sglang` 默认 | `sglang_tuned` 默认 | 来源 |
|---|---|---|---|
| `cache_threshold` | 0.5 | 0.5 | 团队表格（"命中率 > 0.5"） |
| `balance_abs_threshold` | 32 | 2 | 团队表格与约定 §3 |
| `balance_rel_threshold` | 1.0001 | 1.0001 | 我的记忆，**需核实** |
| `low_match_fallback` | `"min_cache"` | `"min_cache"` | 我的记忆，**需核实**。另一个取值是 `"min_load"` |

同一份 `POLICY_PARAMS` 如果给了 `balance_abs_threshold`，两个变体都会被覆盖；要分别调时由编排脚本按策略传不同的 JSON。

**决策规则**

```
pick(req, state, now):
    load = state.in_flight
    mx, mn = max(load), min(load)

    # 1) 负载不均 → shortest queue
    if (mx - mn) > balance_abs_threshold and mx > balance_rel_threshold * mn:
        return choose({i : load[i] == mn})

    # 2) 负载均衡 → cache-aware
    m = [state.matched(req, i) for i in range(N)]
    best_m = max(m)
    rate = best_m / req.n if req.n > 0 else 0.0
    if rate > cache_threshold:
        A = {i : m[i] == best_m}
        return choose({i in A : load[i] == min(load[j] for j in A)})

    # 3) 命中率不够
    if low_match_fallback == "min_cache":
        s = [state.cache_size(i) for i in range(N)]
        A = {i : s[i] == min(s)}
        return choose({i in A : load[i] == min(load[j] for j in A)})
    else:   # "min_load"
        return choose({i : load[i] == mn})
```

三个比较都是严格不等号。`mn == 0` 时相对条件退化为 `mx > 0`。

我们的负载下的命中率：8192 / 8448 = 0.97，2048 / 2304 = 0.89，512 / 768 = 0.67，都大于 0.5，所以只要文档在某个 worker 上，就一定走分支 2。
`sglang` 的 abs = 32 在 2–3 个 worker、`in_flight` 只有个位数时永远不会触发分支 1，它实际上等价于"P3 + 最小树冷放置"；
`sglang_tuned` 在 `max - min ≥ 3` 时触发。这与团队文档"默认值几乎不会触发"的判断一致。

**来源划分**

| 内容 | 来源 |
|---|---|
| 两种模式；不均衡判据是 abs **且** rel；命中率阈值 0.5；选匹配最长；abs 默认 32、调小版 2 | 团队"对比策略"表、约定 §3 |
| `balance_rel_threshold` 的默认值 1.0001 | 我对 SGLang router 的记忆 |
| 命中率 ≤ 阈值时选"树最小的 worker"（缓存内容最少），而不是负载最小的 | 我的记忆（`get_smallest_tenant`） |
| 负载的度量是 router 自己记的每 worker 在途请求数 | 我的记忆 |
| 不均衡分支里仍然把请求插入被选 worker 的前缀树 | 我的记忆。我们的 `dispatch` 在所有分支都会 `cache.insert`，与此一致 |
| 命中率的分母是整个请求文本的长度 | 我的记忆。我们用 `req.n`，数字串下相同 |
| 匹配最长的并列时先比 `in_flight` 再走统一平局规则 | 我补的；SGLang 的树只返回一个 tenant，并列时取谁没有明确语义 |
| SGLang 自己的树淘汰（`max_tree_size`、`eviction_interval`）换成共享估计器（D1） | 我们的简化，slides 里注明 |

**需对照官方文档核实**（SGLang router / model gateway 的 cache-aware 策略文档和 `cache_aware.rs`；记录核对时的版本或 commit）：

1. 三个默认值：`cache_threshold = 0.5`、`balance_abs_threshold = 32`、`balance_rel_threshold` 是 1.0001 还是别的值（我见过 1.5 的说法，不确定）。
2. 不均衡判据确实是 `(max - min) > abs AND max > rel × min`，两个都是严格大于。
3. 命中率低时的去向是"树最小"还是"负载最小"。如果是后者，把 `low_match_fallback` 的默认值改成 `"min_load"`。
4. 负载用的是请求数而不是 token 数。
5. 不均衡分支是否更新前缀树。
6. 新版本是否改了这个策略的结构（例如按模型分树、加入其他负载信号）。若有，以我们要对标的那个版本为准，并在报告里写明版本。

核实结果写进 `policies/sglang.py` 的模块 docstring（来源链接 + 版本 + 与官方的差异列表）。

**`sglang_tuned` 的取值必须在 E1 之前定死**，不能看着 E1 的结果调（§5.2-Q5）。

---

### T11（1.6）P5 Dynamo-style

**文件**：`policies/dynamo.py`

**参数**

| 参数 | 默认 | 来源 |
|---|---|---|
| `overlap_score_weight` | 1.0 | 团队表格（w = 1.0） |
| `block_size` | 16 | 团队表格 |
| `prefill_scope` | `"potential"` | 我的记忆，**需核实**。`"potential"` = 该 worker 尚未做完的 prefill + 本请求的；`"request"` = 只算本请求的 |
| `active_dedup` | `true` | 我的记忆，**需核实**。同一 worker 上并发的同 key 请求，共享前缀的 block 只算一次 |

**决策规则**

```
pick(req, state, now):
    B = block_size; w = overlap_score_weight
    for i in range(N):
        overlap_tok = (state.matched(req, i) // B) * B
        queued = state.pending_prefill_tok[i] if prefill_scope == "potential" else 0
        prefill_blocks = (queued + req.n - overlap_tok) / B                     # 浮点除，不取整

        if active_dedup:
            add = (req.n - req.prefix_len) + (0 if state.key_active(i, req.key) else req.prefix_len)
            active_blocks = ceil((state.active_tok(i) + add) / B)
        else:
            active_blocks = ceil((state.in_flight_tok[i] + req.n) / B)

        cost[i] = w * prefill_blocks + active_blocks
    return choose({i : cost[i] == min(cost)})
```

两项都是"假如把这个请求放到 worker i，它会有多少"的值。不实现 `temperature > 0` 的 softmax 采样（团队表格是"选 cost 最小"）。

**三个手算例子**（N = 2，B = 16，w = 1.0，请求 `n = 8448`、`prefix_len = 8192`、key = D；同时用作单元测试）

| 场景 | cost[0] | cost[1] | 选 |
|---|---|---|---|
| A：D 缓存在 worker 0，两边都空闲 | 256/16 + 8448/16 = 16 + 528 = **544** | 8448/16 + 8448/16 = **1056** | 0 |
| B：D 缓存在 worker 0；worker 0 上有 2 个 D 的请求还没出首 token（`pending_prefill_tok = 512`，`active_tok = 8192 + 2×256 = 8704`）；worker 1 空闲且冷 | (512 + 256)/16 + (8704 + 256)/16 = 48 + 560 = **608** | **1056** | 0 |
| C：D 缓存在 worker 0；worker 0 上有 1 个**别的文档**的请求在途且已出首 token（`pending_prefill_tok = 0`，`active_tok = 8448`）；worker 1 空闲且冷 | 256/16 + (8448 + 8448)/16 = 16 + 1056 = **1072** | **1056** | **1** |
| B'：同 B，但 `active_dedup = false`（`in_flight_tok = 16896`） | 48 + (16896 + 8448)/16 = **1632** | **1056** | 1 |

场景 C 值得注意：w = 1.0 时，一个 active block 和一个要 prefill 的 block 等价，所以热 worker 上只要有**一个**别的长请求在途，
这个公式就宁可去冷 worker 付 680 ms，也不等那大约 43 ms。长前缀下 P5 因此会非常积极地分流和复制。
这可能就是真实 Dynamo 的行为，也可能是我对公式的理解有偏差。**P5 在 E1 里的排名对下面的核实结果很敏感**（§5.1-R2）。

**来源划分**

| 内容 | 来源 |
|---|---|
| `cost = w × 需 prefill 的 block 数 + active block 数`，block = 16，w = 1.0，选最小 | 团队"对比策略"表、约定 §3 |
| "需 prefill 的 block 数"包含该 worker 已排队未完成的 prefill | 我对 Dynamo KV router 的记忆（"potential prefill tokens"） |
| prefill 项用浮点除、active 项是 block 计数 | 我的记忆 |
| active block 按 block 去重（并发的同前缀请求共享） | 我的记忆（active sequences 按 block hash 去重） |
| prefill 计数在首 token 时扣除，active block 在请求结束时释放 | 我的记忆。与 T6.3 的 `first_token / finish` 对应 |
| 并列时随机选一个 | 我的记忆。我们走统一平局规则（D2） |
| 用共享估计器的 `matched` 代替 Dynamo indexer 的 overlap（真实系统来自 worker 上报的 KV 事件） | 我们的简化，slides 里注明 |
| 用 key + `prefix_len` 近似按 block hash 的去重 | 我们的简化 |

**需对照官方文档核实**（README 写的基线是 Dynamo 1.6.0；查该版本的 KV cache routing 文档和 KV router 的 worker selector 源码）：

1. cost 公式的确切形式，尤其是两项是否都是"加入本请求后的 potential 值"，以及 prefill 项是否包含 worker 已有的未完成 prefill。
2. `overlap_score_weight` 的默认值是否为 1.0；block 大小是否取自引擎（vLLM = 16）。
3. active（decode）block 是否跨并发请求去重。不去重的话把 `active_dedup` 默认改成 `false`。
4. prefill 项是 token 数除以 block 大小的浮点值，还是整数 block 数。
5. `router_temperature = 0` 时并列的处理方式。
6. 1.6.0 是否在 cost 里加了我不知道的项（例如输出 token 的预估、队列阈值）。有的话列出来，由团队决定是否纳入。
7. 约定里提到"真实 Dynamo 前端可作为可选的健全性检查"：如果做，用同一请求序列对比逐请求的 worker 选择一致率，这是验证本实现最直接的办法。

核实结果同样写进 `policies/dynamo.py` 的 docstring。

---

### T12 `fake_worker.py` 的局限与小扩展

**与测试有关的局限**

| 局限 | 影响 |
|---|---|
| 一把全局锁，prefill 严格串行 | 它的排队行为恰好等于 router 的 `pending_ms` 模型，而真实 vLLM 是 continuous batching。用它得到的任何延迟都只是在复述 cost model，是循环论证 |
| `SEEN` 不淘汰 | 无法产生"router 以为命中、实际没命中"的情况，测不了 T5.5 的量化方法 |
| 流里没有 usage | 客户端拿不到 `cached_tokens`，同上 |
| `SEEN` 和锁是模块级全局变量 | 同一进程里起不了多个互相独立的 fake worker |
| `cached_chars` 对所有见过的 prompt 做 Python 层逐字符比较 | 每个请求的 CPU 开销随请求数线性增长，8K prompt 下几百个请求之后单次要几十毫秒，并且阻塞它自己的事件循环。测试必须用短 prompt、少请求 |
| sleep 是真实毫秒 | 每个请求至少 28 ms，测试慢 |
| 必须有 `max_tokens`，否则 `KeyError` → 500 | 测试请求体要带上 |
| 不记录收到的请求 | 无法断言"body 原样转发" |
| 不会出错 | 测不了 router 的错误路径 |

**需要的扩展**（都是测试专用；不带任何新环境变量、用 `uvicorn fake_worker:app` 启动时行为与现在完全相同）

```
@dataclass
class FakeCfg:
    time_scale: float = 1.0                 # env FAKE_TIME_SCALE；所有 sleep 乘以它
    kv_capacity_tokens: int | None = None   # env FAKE_KV_CAPACITY；None = 不淘汰
    @classmethod
    def from_env(cls) -> "FakeCfg"

def create_app(cfg: FakeCfg | None = None) -> FastAPI
app = create_app(FakeCfg.from_env())        # 保留原入口
```

每个 app 实例在 `app.state.fw` 上有自己的一套状态：

1. `seen`、`lock`：从模块级搬进来，每个实例独立。
2. `received: list[{"headers": dict, "body": bytes}]`：处理函数改成先 `raw = await request.body()` 再 `json.loads(raw)`，把原始字节和 header 存下来。
3. 计数器 `started / first_token / completed / aborted`。
4. 两个闸门 `hold_prefill`、`hold_decode`（`asyncio.Event | None`）：不为 `None` 时分别在 prefill 的 sleep 之前、第一个 token 发出之后等待它。
   测试用它们把请求**确定性地**停在某个阶段，不靠 sleep 猜时序。
5. usage：请求体里 `stream_options.include_usage` 为真时，在 `[DONE]` 之前多发一个
   `{"choices": [], "usage": {"prompt_tokens": n, "prompt_tokens_details": {"cached_tokens": c}}}`，`n`、`c` 就是它已经算出的值。
   **格式以 04 计划 T8 第 1 条为准**，两边共用，先到的一方加，后到的一方不再改。
6. 淘汰：`kv_capacity_tokens` 不为 `None` 时，`seen` 的总字符数超过容量就从最旧的一条开始整条删除。
   它与 router 的 `LruCacheEst` 不是同一个算法，测试只在双方结论必然一致的顺序场景里比较（T13.3 第 14 项）。
7. `/health` 返回 `{"ok": true, "fake": true}`；另加 `GET /debug/state` 返回计数器和 `len(received)`（子进程测试用）。

2–4 只能在同进程里通过 `app.state.fw` 操作，不暴露成 HTTP 接口。

**故障注入不放进 `fake_worker.py`**，放在 `tests/stubs.py`（04 计划 T8 第 2 条定义的测试专用小 ASGI 应用，两边共用，先到的一方建）。
本计划需要它支持按请求序号执行以下脚本项，04 计划需要的"挂起不响应""不发 usage"由它自己加：
`"ok"`（正常发一个 token 和 `[DONE]`）、`"http500"`（直接返回 500 JSON）、
`"drop_before_first"`（开始流式响应后在第一个 chunk 之前抛异常，连接被截断）、`"drop_after_first"`（发出一个 chunk 后抛异常）。
接口：`make_stub_app(script: list[str]) -> FastAPI`，脚本用完后一律按 `"ok"`。

---

### T13（1.10）pytest 计划

#### T13.1 基础设施

- `pytest.ini`（repo 根目录）：

  ```
  [pytest]
  testpaths = tests
  markers = slow: 起子进程的端到端测试
  ```

  **必须有 `testpaths`**：根目录的 `test_worker.py` 文件名匹配 pytest 的收集规则，而它在 import 时就执行
  `asyncio.run(main())` 去连 `localhost:8001`。不限制收集路径的话，裸跑 `pytest` 会在收集阶段报错或挂住。
- `tests/conftest.py`：把 repo 根目录插到 `sys.path` 最前；`anyio_backend` fixture 固定返回 `"asyncio"`；下面的 fixture。
- 异步测试一律 `@pytest.mark.anyio`。

#### T13.2 怎么启动 fake worker 和 router

**主要方式：同进程、真实 HTTP。** fake worker 和 router 都用 `uvicorn.Server` 作为 asyncio 任务跑在测试自己的事件循环里，监听 `127.0.0.1` 的随机端口。

```
tests/helpers.py:
    class _Server(uvicorn.Server):
        capture_signals → 覆写成空的 context manager（不在测试进程里改信号处理）
    async def serve(app) -> tuple[_Server, asyncio.Task, int]:
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning", lifespan="on")
        起任务，轮询 server.started，端口取 server.servers[0].sockets[0].getsockname()[1]
    async def stop(server, task): server.should_exit = True; await task

fixtures（function 作用域）:
    fake_workers(n, **cfg)  → 返回 [(url, app), ...]，测试通过 app.state.fw 控制和检查
    router(workers, policy, params, tmp_path) → 返回 (url, app)；ROUTER_LOG 固定在 tmp_path 下
    client → httpx.AsyncClient(timeout=10)
```

不用 `httpx.ASGITransport` 直连 app：它会等 app 把整个响应跑完才返回（本地 httpx 0.28 的实现如此），
既看不到流式的中间状态，也测不了客户端中途断开，而且不触发 lifespan（日志的打开和关闭都在 lifespan 里）。

**补充方式：真实子进程**，只用于一个冒烟测试（T13.3 第 16 项），验证环境变量解析和 SIGTERM 落盘：

```
subprocess.Popen([sys.executable, "-m", "uvicorn", "fake_worker:app", "--host", "127.0.0.1",
                  "--port", str(p), "--log-level", "warning"], cwd=REPO, env={..., "FAKE_TIME_SCALE": "0.1"})
subprocess.Popen([sys.executable, "-m", "uvicorn", "router:app", "--host", "127.0.0.1", "--port", str(rp), ...],
                 cwd=REPO, env={..., "WORKERS": "...", "POLICY": "ours", "ROUTER_LOG": str(tmp_path / "d.jsonl")})
```

端口用"绑定 0 号端口、读出端口号、关闭"的方式预先挑；每 50 ms 轮询一次 `/health`，10 秒超时；
收尾 `terminate()` → `wait(5)` → 仍未退出则 `kill()`。

时序断言一律用闸门（T12 第 4 项）加 `await wait_until(cond, timeout=2.0)` 轮询，不用固定 sleep。
prompt 用短的（前缀 64–512 字符 + 32 字符问题），`time_scale = 0.05`；只有决策耗时测试用长 prompt，并且不经过 fake worker 的慢路径。

#### T13.3 测试文件与场景

**纯逻辑（不起任何服务，手工构造 `State`）**

| 文件 | 覆盖 |
|---|---|
| `tests/test_cost_model.py` | T3 的 5 个测试 |
| `tests/test_cache_est.py` | `lcp` 与 `os.path.commonprefix` 长度在 2000 组随机串上相等（含空串、完全相同、一方是另一方前缀）；`PrefixCacheEst.match` 与冻结的 `matched_chars` 相等；`LruCacheEst`：未见过 → 0、见过 → `prefix_len`、取整到 16、容量 `null` 不淘汰、超容量时最久未用的先走、尾巴条目先于同请求的文档条目被淘汰、部分淘汰后 `match` 返回剩余长度、重新访问把条目移到最近端、`size / evicted` 记账守恒（`size + evicted == 累计插入量`）、单个超大请求不把自己淘汰 |
| `tests/test_state.py` | T6.3 表格的每一行：派发后各字段的增量；`first_token` 幂等；不经 `first_token` 直接 `finish` 也归还 pending；`finish` 幂等；`pending_snap_zero` 开关两种取值下 `a, b, c` 交错加减后的残差（关：与手算浮点序列相等；开：恰为 `0.0`）；同 key 两个并发请求时 `active_tok` 只算一次前缀；`est == pending_ms + prefill_ms`；`begin` 的缓存在 `dispatch` 后失效 |
| `tests/test_settings.py` | T1 的 5 条规则各一个用例（含空白、末尾斜杠、重复、非法 scheme、`WORKERS` 与 `N_WORKERS` 冲突）；`POLICY_PARAMS` 非法 JSON / 非 object；`make_req` 的每种回退与异常值（`X-Prefix-Len` 为 `"abc"`、`"-5"`、大于 n）；512 前缀下缺 `X-Doc-Key` 时同一文档的两个请求得到同一个回退 key |
| `tests/test_policy_basic.py` | 见下表 P1 / P2 / P3 / P6 和 `lt / p2c / hash` |
| `tests/test_policy_sglang.py` | 见下表 P4 |
| `tests/test_policy_dynamo.py` | 见下表 P5 |
| `tests/test_policy_contract.py` | 对 `REGISTRY` 里的**每一个**策略参数化（P7–P9 合入后自动被覆盖，给它们的 ctx 里 `q_cap = 1.0`）：N ∈ {1, 2, 3} 下 300 个随机请求、随机状态，返回值是范围内的 `int`；`pick` 前后 `State` 的所有字段和估计器内容不变；同种子同输入两次运行结果相同；未知参数键 → `ValueError`；`cls.name` 等于注册名；`on_tick` 返回 `None` 或可被 `json.dumps` 的 dict |
| `tests/test_legacy_equivalence.py` + `tests/legacy_ref.py` | T9 |
| `tests/test_decision_budget.py` | 不起服务，直接循环调用 `route_once`（T6.1）。`REGISTRY` 里的每个策略 × `cache_model ∈ {lru, prefix}`：30 篇 16K 文档、300 个请求（同一文档反复出现，这是 `prefix` 模式最慢的情况），每次调用后立刻 `first_token` + `finish`。断言返回的决策行里 `decision_us` 的中位数 < 200、最大值 < 1000。**只是门槛检查，不是实验数字**；不用 fake worker 是因为它自己的匹配在长 prompt 下太慢（T12） |
| `tests/test_decision_log.py` | `write` 不触发 I/O（buffer 未满、未到时间时文件大小为 0）；到 256 行触发落盘；到时间触发落盘；`aclose` 后文件行数等于 `write` 次数且顺序不变；每行可被 `json.loads`；`-0.0` 不出现；把 `_write` 换成一个睡 200 ms 的桩，断言这期间事件循环上另一个每 5 ms 跳一次的任务没有被卡住 |

每个策略的典型场景（N = 2 和 N = 3 各跑一遍；除注明外 `tie_break = "first"` 以便写死期望值）：

| 策略 | 场景 |
|---|---|
| P1 `rr` | 连续 7 个请求得到 0, 1, …循环；与 `State` 内容、prompt 无关 |
| P2 `ll` | 唯一最小 → 选它；并列时 `first` 取小下标；并列时 `random` 的结果都落在并列集合内，300 次里每个候选都出现过 |
| P3 `cache` | 只有 worker 1 命中 → 选 1，即使它 `in_flight` 最大；两个 worker 命中长度相同 → 选 `in_flight` 小的；全冷 → 退化为 `ll`；部分命中（4096）与完全命中（8192）并存 → 选 8192 |
| P6 `ours` | 空闲时选命中的 worker；`n = 8448`、worker 0 命中 8192、worker 1 冷：`pending_ms = [656.0, 0]` → 0，`[656.5, 0]` → 1（临界差 = 699.4797 − 43.2064 = 656.2733）；全冷全空闲 → 并列；`est_vec` 与手算一致 |
| P4 `sglang` | abs = 32：`in_flight = [0, 5, 20]`，文档在 worker 2 → 选 2（不触发不均衡）。`sglang_tuned`（abs = 2）：`[0, 1, 3]` → 选 0；`[1, 1, 3]`（差恰为 2，不满足严格大于）→ 选 2。相对条件：设 rel = 2.0、abs = 2，`[40, 80]` 不触发（80 不大于 80），`[39, 80]` 触发。命中率：`n = 512, prefix_len = 256`（恰为 0.5，不满足严格大于）→ 走分支 3；`cache_size = [50000, 8448, 20000]` 全冷 → 选 1；`low_match_fallback = "min_load"` → 选 `in_flight` 最小的。匹配最长并列 → 选 `in_flight` 小的 |
| P5 `dynamo` | T11 的场景 A、B、C、B' 四行，逐个断言 cost 数值和选择；`prefill_scope = "request"` 时场景 B 的 cost[0] = 16 + 560 = 576；`overlap_score_weight = 0` 时只看 active block；`matched` 不是 16 的倍数时向下取整（8200 → 8192）；全冷全空闲 → 并列 |
| `lt` / `p2c` / `hash` | `lt` 选 `pending_tok` 最小；`p2c` 返回两个抽样里 `in_flight` 较小的，N = 1 返回 0；`hash` 对同一 prompt 稳定且等于 `crc32(prompt[:1024]) % N` |

**集成（同进程 uvicorn）**：`tests/test_router_integration.py`

| # | 测试 | 断言 |
|---|---|---|
| 1 | `test_forward_n_workers[N=2,3]` | `rr` 下 12 个请求，每个 worker 收到 12 / N 个；客户端收到的 SSE 字节与直连 worker 时相同；响应带 `X-Router-Worker` |
| 2 | `test_body_bytes_untouched` | 发送一个格式故意不规整的 body（多余空格、键顺序、`中` 转义、router 不认识的字段 `temperature`、`stream_options`），worker 的 `received[-1]["body"]` 与发出的字节**完全相等**；`content-type` 和三个 `X-` header 到达 worker |
| 3 | `test_missing_headers` | 不带任何 `X-` header 仍返回 200；决策行的 `req_id` 以 `auto-` 开头、`key` 以 `h:` 开头；`/router/info` 的三个计数器各加一；只缺其中一个 header 的三种组合 |
| 4 | `test_bad_request` | 非 JSON、`prompt` 是 list → 400；没有决策行；状态不变；worker 没收到请求 |
| 5 | `test_state_lifecycle` | 用 `hold_prefill` 把请求停在 prefill：`in_flight == [1, 0]`、`pending_ms[0] == prefill_ms(n, 0)`、`pending_tok[0] == n`。放开并用 `hold_decode` 停在首 token 之后：`pending_ms[0] == 0.0`、`in_flight[0] == 1`。再放开：全部归零 |
| 6 | `test_upstream_500` | worker 之一换成 `tests/stubs.py` 的桩，脚本 `["http500"]`：客户端收到 500 和上游的 body；状态归零；有 1 行决策行 |
| 7 | `test_upstream_unreachable` | `WORKERS` 里放一个没人监听的端口：客户端收到 502；状态归零；有决策行；之后发往其他 worker 的请求正常 |
| 8 | `test_upstream_drop[before_first, after_first]` | 同样用桩：状态归零；router 不崩；下一个请求正常 |
| 9 | `test_client_disconnect` | `max_tokens = 50`，客户端读到第一行 `data:` 就关闭连接（load_gen 现在就是这么做的）：2 秒内 `in_flight` 归零；worker 的 `completed` 没有增加或 `aborted` 加一 |
| 10 | `test_log_count_and_schema` | `ours`、N = 3、并发发 50 个请求；lifespan 关闭后 JSONL 恰好 50 行 `decision`；每行的键集合**等于**约定里的 12 个键；四个向量长度都是 3；`req_id` 集合与发出的一致；按 `ts` 最早的那行 `in_flight` 全 0 |
| 11 | `test_est_for_every_policy[REGISTRY 全部]` | 每个策略的每行都有 `est`，且 `est[i] == pending_ms[i] + prefill_ms(n, matched[i])`（容差 2e-3，来自取整） |
| 12 | `test_decision_us_field` | 短 prompt 下每行的 `decision_us` 是正数且 < 1000；`/router/info` 里有 `parse_us`、`log_us` 的均值和最大值 |
| 13 | `test_tick_writes_control` | 测试内注册一个探针策略，`on_tick` 返回 `{"period": k}`；`CONTROL_PERIOD_S = 0.1`。第一个请求之前 0.3 秒内没有 `control` 行；之后 0.35 秒内至少 2 行，带 `type / ts / policy / period` |
| 14 | `test_cache_mismatch_observable` | 单 worker，fake worker 容量**恰好等于 2 个 prompt 的长度**（前缀 256 + 问题 32）；顺序发 D1, D2, D3, D1 并从流里读 usage。router 用 `kv_capacity_tokens = null`：第 4 个请求 `matched[worker] − cached_tokens > 64`（按 T5.5 的口径被判为 mismatch）。router 容量与 worker 相同：差不超过 16（fake worker 的字符级匹配可能有 1–2 个偶然相同的字符）。容量取整数个 prompt 是为了让两边的淘汰边界重合，避免 router 侧出现部分淘汰 |
| 15 | `test_no_ticker_for_static_policies` | `rr` 运行后日志里没有 `control` 行，`app.state` 上没有 ticker 任务 |

**子进程（`@pytest.mark.slow`）**：`tests/test_router_subprocess.py`

| # | 测试 | 断言 |
|---|---|---|
| 16 | `test_env_and_sigterm_flush` | 2 个 fake worker 子进程 + 1 个 router 子进程（只通过环境变量配置）；发 20 个带 header 的请求；向 router 发 SIGTERM 并等待退出；JSONL 恰好 20 行、全部可解析；两个 worker 的 `/debug/state` 收到的请求数之和为 20 |
| 17 | `test_bad_env_fails_fast` | `POLICY=nope`、`WORKERS=ftp://x`、`POLICY_PARAMS={"typo":1}`、`COST_MODEL=不存在的路径` 各起一次，进程以非 0 退出，stderr 里有对应的键名 |

`tests/test_fake_worker.py`：不带新参数时的行为与现状一致（冷 / 热两次请求的间隔比例正确、不带 `stream_options` 时流里没有 usage 行）；
usage 块的格式与数值；淘汰；两个闸门；`received` 记录的字节与发出的相同；两个实例互不共享 `seen`。

#### T13.4 运行方式

```
venv/bin/python -m pytest                 # 全部，预计 < 60 s
venv/bin/python -m pytest -m "not slow"   # 不起子进程
```

#### T13.5 明确规则：这些测试不产生实验数字

1. `fake_worker` 的延迟就是 `prefill_ms` 本身，用它"验证" cost model 是循环论证（实验计划的原话）。所以测试只断言**逻辑**：
   选了哪个 worker、状态怎么变、日志是否完整、字节是否相同。
2. 测试里与时间有关的断言只有 `test_decision_budget.py` 和集成第 12 项的门槛，以及"事件循环没被阻塞"这类定性检查。不打印、不保存、不引用任何延迟统计。
3. 所有测试输出只写到 `tmp_path`。`conftest.py` 里加一个 autouse fixture：测试结束时断言 repo 的 `results/` 目录的文件列表与测试开始前相同。
4. fake worker 的 `/health` 带 `"fake": true`。建议 `run_one.sl` 在起 router 之前检查每个 worker 的 `/health` 响应里没有这个字段（§5.3-C6）。
5. §4.1 的手工冒烟命令会让现 `load_gen.py` 在当前目录写一个 `load_<label>.csv`，跑完要删掉，不能提交。

---

## 4. 验收

### 4.1 本地用 fake_worker 可验

| 任务 | 命令 | 通过标准 |
|---|---|---|
| 全部 | `venv/bin/python -m pytest` | 0 failed、0 error；没有被跳过的测试 |
| T1 (1.1) | `pytest tests/test_settings.py tests/test_router_integration.py -k "forward_n_workers or settings"` | 2 个和 3 个 worker 都能正常转发 |
| T2 (1.2) | `pytest tests/test_router_integration.py -k "body_bytes or missing_headers or bad_request"` | body 字节完全相同；缺 header 走回退 |
| T7 (1.3) | `pytest tests/test_decision_log.py tests/test_decision_budget.py`；`pytest tests/test_router_integration.py -k "log or est_for_every or decision_us"`；`pytest -m slow` | 行数等于请求数；schema 键集合严格相等；SIGTERM 后不丢行；`decision_us` 过门槛 |
| T3 (1.4) | `pytest tests/test_cost_model.py` | 与冻结参照逐 bit 相等；金标准值相等 |
| T4–T6、T9 (1.5) | `pytest tests/test_state.py tests/test_cache_est.py tests/test_legacy_equivalence.py tests/test_policy_basic.py tests/test_policy_contract.py` | 等价性测试 36 个参数组合全过 |
| T8 | `pytest tests/test_router_integration.py -k tick` | `control` 行按周期出现 |
| T10、T11 (1.6) | `pytest tests/test_policy_sglang.py tests/test_policy_dynamo.py` | 手算例子的数值和选择一致 |
| T12 | `pytest tests/test_fake_worker.py` | 默认行为不变 |
| 与 1.7–1.9 的接口 | 1.7–1.9 合入后重跑 `pytest tests/test_policy_contract.py tests/test_router_integration.py -k "contract or est_for_every"` | P7–P9 自动被参数化覆盖并通过 |

手工冒烟（验证不带 header 的旧 `load_gen.py` 仍能跑通，以及 3 个 worker 的 `WORKERS` 写法）：

```
for p in 8001 8002 8003; do venv/bin/python -m uvicorn fake_worker:app --port $p --log-level warning & done
WORKERS=http://localhost:8001,http://localhost:8002,http://localhost:8003 POLICY=ours \
  ROUTER_LOG=/tmp/smoke.jsonl venv/bin/python -m uvicorn router:app --port 8000 --log-level warning &
venv/bin/python load_gen.py smoke 16
curl -s localhost:8000/router/info
kill -TERM %4; wait %4
grep -c '"type":"decision"' /tmp/smoke.jsonl      # 期望 200
rm load_smoke.csv; kill %1 %2 %3
```

通过标准：200 行；`/router/info` 里 `missing_req_id == 200`、`in_flight` 全 0、`pending_ms` 全 0.0。

### 4.2 必须上 CARC 真机验

| 项 | 做法 | 通过标准 |
|---|---|---|
| vLLM 接受原样转发的请求（1.2） | 3.1 的单次运行里，带三个 header 发 200 个请求 | 没有 4xx / 5xx；vLLM 日志没有字段校验报错 |
| 决策耗时（1.3） | 同一次运行，16K 前缀、0.75 档负载，`lru` 和 `prefix` 各一次 | `decision_us` 的 P99 < 1000；`/router/info` 的 `parse_us + log_us` 均值与之相加仍 < 1000 |
| 日志在网络文件系统上落盘（1.3） | `ROUTER_LOG` 指向实际的 results 目录，用 SIGTERM 结束 | 行数 = 请求数 |
| 状态码透传 | 发一个超过模型上下文长度的 prompt | 客户端收到 vLLM 的 4xx，router 状态归零 |
| 命中估计的偏差（T5.5） | E0 得到容量后，P1 和 P3 各跑一次 E1 中等负载配置 | 报告 `belief_mismatch_pct`（按方向拆开）和 `token_err`。P3 下 `belief_mismatch_pct` 应 < 2%；P1 下离线重放得到的最优容量与启动日志容量相差 < 10%。不满足时不阻塞 E1，但要在 PROGRESS 里记录并回到 T5.4 的核实清单 |
| vLLM 淘汰行为（T5.4） | 读 0.31.0 的 block pool 源码 | 核实清单的 (a)(b)(c) 有结论并写进 `policies/cache_est.py` 的 docstring |
| P4、P5 的规则（1.6） | 对照官方文档（不需要 GPU，但需要联网） | T10、T11 的核实清单逐条有结论，写进各自模块的 docstring；有出入的改默认值并补测试 |

---

## 5. 风险与未决问题

### 5.1 风险

| # | 风险 | 影响 | 应对 |
|---|---|---|---|
| R1 | 平局规则决定冷文档放在哪（T4.5）。`first` 会让低负载档的 P2 / P3 / P5 / P6 都偏向 worker 0 | E1 低负载档的策略排名可能是实现假象 | 默认 `random`；等团队确认（Q1） |
| R2 | P5 的 active block 项在长前缀下与冷 prefill 项同量级（T11 场景 C） | P5 可能因为我对公式的理解偏差而显得很差或很好 | 上真机前完成 T11 的核实清单；可能的话用真实 Dynamo 前端对比逐请求选择 |
| R3 | `LruCacheEst` 对 vLLM 淘汰顺序的镜像不准 | P3 / P5 / P6 做出错误的放置；E4 的误差里混入命中估计误差 | T5.5 的量化 + 离线重放校准；E4 报告里把这部分单独拆出来 |
| R4 | `kv_capacity_tokens` 在 E0 之前是 `null` | E0 之前的任何试跑都是"不淘汰"模式 | 启动 warning；`/router/info` 里可见；`run_one.sl` 在 E1 之后的运行里强制要求非空 |
| R5 | 现有命中估计在 8K 以上每次决策超过 1 ms（T5.1 实测） | 不处理的话 1.3 的验收过不了 | 已在 T5.3 用等价的快速 `lcp` 解决；`lru` 模式本来就是 O(1) |
| R6 | 客户端在首 token 之前断开时，router 要等上游出第一个 chunk 才清理 | 只在客户端有超时时出现；`pending_ms` 会多挂一会儿 | 实验里 load_gen 没有超时；写进 RUNBOOK 的已知限制 |
| R7 | 测试里用到 `uvicorn.Server` 的 `started / servers / capture_signals` 这些半内部属性 | uvicorn 升级后测试辅助函数可能要改 | 版本在阶段 0 固定；辅助代码集中在 `tests/helpers.py` 一处 |
| R8 | 两份计划的实现同时改 `policies/` | 合并冲突 | T4.4 的注册方式让 1.7–1.9 只新增文件，不改 `__init__.py` 和 `base.py` |

### 5.2 未决问题（需要团队拍板或需要 E0 数据）

- **Q1（最重要）D1–D3 的默认值与现有行为不同，是否接受？** 我建议的实验默认是 `cache_model = lru`、`tie_break = random`、
  `pending_snap_zero = true`。这会改变 P2 / P3 / P6 在并列时的选择，以及 P3 / P6 在容量压力下的选择。
  "迁移后行为与迁移前一致"由 T9 在三个 legacy 值下逐 bit 证明。如果团队要求实验也用 legacy 行为，
  在 `POLICY_PARAMS` 里写 `{"cache_model":"prefix","tie_break":"first","pending_snap_zero":false}` 即可，但我不建议，理由见 T4.5 和 T5.1。
- **Q2 P3 的约定行只写到"平局选 in_flight 少的"**，之后还并列怎么办没有规定。建议约定 §3 补一句"其余并列按统一平局规则"。
- **Q3 SGLang 的三处细节**（rel 默认值、低命中率时的去向、不均衡分支是否更新树）和 **Dynamo 的六处细节**见 T10、T11 的核实清单。核实前不要用 P4 / P5 的真机数据下结论。
- **Q4 Dynamo 的版本**：README 写 Dynamo 1.6.0。我的记忆来自更早的版本，1.6.0 的 cost 公式可能已经有新项。
- **Q5 `sglang_tuned` 的阈值怎么定**：约定只说"例如 abs = 2"。建议在 E0 之后、E1 之前按一条事先写下的规则定死
  （例如"0.75 档负载下 P2 的单 worker `in_flight` 的 P90，向下取整，至少为 1"），写进配置并不再改。否则会被质疑对 baseline 调参不公平。
- **Q6 `kv_capacity_tokens` 是否要打折**：vLLM 启动日志的容量是 block 数 × 16。在途请求钉住的 block 不可淘汰，
  实际可用于缓存的略少。先不打折，由 T5.5 的重放校准决定。
- **Q7 并发项与 `pending_ms` 的关系**（T3）：E0 若要加并发项，需要 3.4 的计划说明它与 `pending_ms` 不重复计算。`conc` 的定义已在 T3 固定。
- **Q8 `Q_CAP` 的格式**：约定是单个环境变量、单位 req/s，但实验 YAML 的 `q_cap` 按前缀长度分别给值。
  03 计划的做法是标量 `Q_CAP` 加 `POLICY_PARAMS.q_cap_by_len`，04 计划建议标量取 `q_cap_eff`。本计划照此只把 `Q_CAP` 解析成一个 float。
- **Q9 N = 1**：E0 的单卡 RATE 扫描是直连 vLLM 还是经过 router？本计划允许 N = 1（打 warning），两种做法都支持。
- **Q10 trace 回放（2.6）用哪个估计器**：`lru` 假设"同一 key 的可复用前缀长度固定、尾巴不复用"。04 计划的 trace 模式里
  `X-Prefix-Len` 是上一轮的总长度，这一轮的"尾巴"就是下一轮的前缀，`lru` 会把每一轮都低估一轮的增量。
  建议 trace 回放用 `cache_model = prefix`（真正的前缀匹配，对逐轮增长的会话是对的）。
- **Q12 P7–P9 与共享估计器**：03 计划写的是"router 的命中表不模拟淘汰"。采用 D1 后，容量回填了的运行里会淘汰；
  它的 `matched_est` 日志字段和 P9 的容量代价项因此会更准，不需要它改代码，但它的风险说明可以相应更新。
- **Q13 两份计划对 `control` 行的字段名不一致**：03 计划任务 D 用 `keys / added / decisions`，06 计划 Q1 假设的是
  `admitted / new_replicas / replicate_checks`。router 原样写出，不受影响，但这两份计划需要对齐一次。
- **Q11 `est` 里 `n` 的单位**：见 C5。

### 5.3 对约定（`00_contracts.md`）的修改建议

以下都**没有**自行偏离；当前实现方式写在括号里。

- **C1 router 级参数没有位置。** `cache_model / kv_capacity_tokens / kv_block_tokens / tie_break / tie_seed / pending_snap_zero`
  不属于任何一个策略，但约定只有"策略专属"的 `POLICY_PARAMS`。（现做法：作为 `POLICY_PARAMS` 的顶层保留键。）
  建议在 §4 的环境变量表里加 `CACHE_MODEL`、`KV_CAPACITY_TOKENS`、`TIE_BREAK`，或者明确写明 `POLICY_PARAMS` 可以带这些保留键，
  并让实验 YAML 的 `calibration.kv_capacity_tokens` 由 `run_one.sl` 传给 router。
- **C2 `State` 需要几个只读补充**：`pending_cnt`、`pending_prefill_tok`、`in_flight_tok`、`cache_size(i)`、`active_tok(i)`、
  `key_active(i, key)`、`matched_vec / est_vec`；`Policy` 的构造函数接收 `PolicyContext`（03 计划的修改建议第 5 条问的就是这个）；
  写明 `now` 是 `time.time()`、与决策行 `ts` 同值。
  P4 的"最小树"和 P5 的两项 cost 没有这些字段写不出来。建议 §5 把它们加进接口定义。
- **C3 目录结构**补充 `policies/base.py`、`policies/cache_est.py`、`policies/extra.py`、`pytest.ini`、`tests/legacy_ref.py`。
- **C4 新增 HTTP 端点** `GET /health`、`GET /router/info`，以及响应 header `X-Router-Worker`。建议 3.1 的 `run_one.sl`
  用 `/health` 探活、把 `/router/info` 存进 `meta.json`（生效参数、cost model 的 sha256、回退计数、`tick_errors`）。
- **C5 `Req.n` 的单位与 `Req.prompt` 的类型。** 现在 `n = len(prompt)`，只有数字串下才等于 token 数；真实 trace 下 cost model 会差几倍。
  04 计划 §5.2 第 4 条建议把 `Req.prompt` 放宽为 `str | list[int]`（trace 模式直接发 token id 列表），我支持这个方案，
  它比新增一个传 token 数的 header 更准。（现做法：按约定只接受 `str`，其他类型返回 400。）采纳后的改动点，约 1 小时：
  1. `make_req`：`prompt` 是 `list` 且元素全是 `int` 时转成 `tuple`，`n = len(prompt)`；缺 `X-Doc-Key` 时的回退 key 改为对
     `repr(prompt[:prefix_len])` 做 crc32；"`X-Prefix-Len` 缺失退回 `n − 256`"只对 `str` 生效，对列表缺失时取 0。
  2. `PrefixCacheEst`：每个 worker 的有序表里不能混放 `str` 和 `tuple`（不可比较）。一次运行只有一种类型；第一次插入时记下类型，之后遇到另一种直接抛错。
     `lcp` 用切片比较，对 `tuple` 原样可用。
  3. `hash` 策略：`prompt[:1024]` 是 `tuple` 时对它的 `repr` 做 crc32。
  4. 转发不受影响（本来就是原始字节）。T13 加一个用列表 prompt 的集成用例。真机上还要确认 vLLM 0.31.0 接受列表并且 `prompt_tokens` 等于列表长度（04 计划已列）。
- **C6 对编排脚本的三条要求**（请 3.1 的计划采纳）：用 SIGTERM 结束 router 并 `wait`，先停 load_gen；
  uvicorn 加 `--timeout-graceful-shutdown 5`；起 router 前检查 worker 的 `/health` 不含 `"fake"`，
  含有时在 `meta.json` 里写 `"backend": "fake"`（06 计划的检查 C6 会据此拒绝处理）。
- **C7 控制周期的起点**定为"第一个请求到达的时刻"（T8），与 03 计划的推荐一致。建议写进约定 §4。
- **C8 分析侧的两项补充**（请 06 计划采纳）：把 `belief_mismatch` 按方向拆成 `false_hit / false_miss` 并加 `token_err`（T5.5）；
  以及"用 P1 日志离线重放 `LruCacheEst` 校准容量"的小工具。
- **C9 可选：`type = "done"` 行。** 06 计划 Q2 提了同样的建议，字段用它的：
  `{"type":"done","req_id":str,"worker":int,"ttft_router_ms":float,"status":int}`，在收到 worker 第一个 chunk 时写。
  E4 就能用 router 侧观测的首 token 时间（不含客户端到 router 的开销）。实现只需要在 `RelayResponse` 调 `first_token` 的地方多一次 `logger.write`，约 10 行。
  这会让日志行数变成请求数的两倍，而约定的 schema 只有 `decision` 和 `control` 两种行，所以本计划**没有**实现，团队同意改约定后再加。
- **C10 §1 现状表的一处补充**：现 `router.py` 永远向客户端返回 200（即使上游报错）。阶段 2 的 `failed` 列依赖本计划的状态码透传（D6）。

---

## 6. 预计工作量与可并行性

按一个 code agent 连续工作估算，不含等待 review。

| 任务 | 估计 | 前置 |
|---|---|---|
| T3 cost model + YAML + 测试 | 1 h | 无 |
| T12 fake_worker 扩展 + 测试 | 1.5 h | 无 |
| T5 命中估计器 + 测试 | 2 h | T4.1（只需要 `Req`） |
| T4 接口、注册表、`State` + `test_state` | 2 h | T3、T5 的接口 |
| T9 迁移 + `legacy_ref` + 等价性测试 | 2 h | T4 |
| T1、T2、T6、T7、T8 router 重写 | 3 h | T4 |
| T10 P4 + 测试 | 1 h | T4 |
| T11 P5 + 测试 | 1.5 h | T4 |
| T13 集成与子进程测试、`conftest`、`helpers` | 3 h | T12、router 重写 |
| T10 / T11 的官方文档核实 | 1–2 h（需联网） | 无，可最先做 |
| 合计 | 约 18–19 h | |

**可并行**

- 第一批（互不依赖）：T3、T12、T5、T10 / T11 的文档核实。
- T4 完成并合入是关键节点：之后 T9、router 重写、T10、T11，以及 **1.7–1.9 的实现**可以四路并行。
  1.7–1.9 只依赖 `policies/base.py` 的接口和 `tests/test_policy_contract.py`，不依赖 router 重写。
- T13 的纯逻辑测试随各任务一起写；集成测试在 router 重写和 T12 都完成后写。
- 与阶段 2（load_gen）完全并行：双方只通过约定 §4 的三个 header 和 CSV / JSONL 的 `req_id` 对接。
  阶段 2 的测试可以直接复用本计划 T12 的 usage 扩展。

**关口**（对应实现计划"执行顺序"第 2a 项）：`venv/bin/python -m pytest` 全部通过，且 1.7–1.9 合入后
`test_policy_contract` 对 P7–P9 也通过。§4.2 的真机项在第 4 步"单次运行打通"时一并验。
