# Cost-Aware Prefix Routing for Multi-GPU LLM Serving

EE451 course project. When many requests share the same long document (prefix), which GPU should a new
request go to: **wait** on the GPU that already caches the prefix, or **replicate** it by recomputing it on
another GPU? We built a KV-cache-aware router and compared routing policies on real GPUs.

**Our policy (`ours`)** predicts, for every request and every GPU,
`TTFT ≈ queueing delay + prefill time of the part of the prefix not cached on that GPU`,
and sends the request to the GPU with the lowest prediction. A new replica appears only when recomputing
elsewhere is faster than waiting.

## Main results

Setup: Qwen3-8B, vLLM 0.31.0 with prefix caching, 3× NVIDIA RTX 6000 Ada (one vLLM worker per GPU),
synthetic workload (document prefix + 256-token question, 1 output token).

| Experiment | Finding |
|---|---|
| **H2 (E3)**: two hot prefixes (512 + 16K tokens), hot set rotates every 90 s | Ours has the lowest P99 TTFT: **1.43 s** at 75% load and **1.65 s** at 100% load; 34% below cache affinity and 7–11× below CacheRoute |
| **H1 (E2)**: replicate a hot prefix or not, 512 → 16K tokens | Replication is essential at 512 tokens (0.10 s vs 6.81 s mean TTFT) but loses from 8K on when the cache is crowded (Zipf 0.8: no replication 45% faster at 8K) |
| **E4**: cost-model accuracy | ~15% error at low load, ~30% at full load; adding a queueing term cuts held-out error from 25.3% to 19.4% |

Details: [docs/REPORT.md](docs/REPORT.md) (short), [docs/REPORT_full.md](docs/REPORT_full.md) (full),
[docs/EXPERIMENTS_SUMMARY.md](docs/EXPERIMENTS_SUMMARY.md) (one-page design + results).

## How it works

```
load_gen.py  ──HTTP──▶  router.py (FastAPI)  ──HTTP──▶  vLLM worker on GPU 0
(requests,               picks a GPU with a policy        vLLM worker on GPU 1
 measures TTFT)          from policies/                   vLLM worker on GPU 2
```

- **`load_gen.py`: the workload generator and client.** Builds the request stream from a YAML config and a
  seed: documents of given prefix lengths, hot "whale" documents with a fixed share of traffic, the rest by a
  Zipf distribution, optional hotspot rotation, Poisson arrivals at a target rate. It sends the requests
  (streaming) and records each request's time to first token (TTFT) to a CSV. The request sequence depends
  only on (config, seed), so every policy sees exactly the same requests.
- **`router.py`: the router.** A FastAPI server in front of the vLLM workers. For each request it asks the
  selected policy for a GPU, forwards the request unchanged, streams the answer back, and logs every decision
  (JSONL). It tracks each GPU's in-flight requests and queue.
- **`policies/`: routing policies** (one class each, registered by name):

  | Name | Policy |
  |---|---|
  | `ours` | Lowest predicted TTFT (queue + prefill of the uncached part) |
  | `cache` | Cache affinity: GPU with the longest cached match |
  | `sglang` | SGLang-style: cache match unless GPU loads are too uneven (our re-implementation) |
  | `dynamo` | Dynamo-style: weighted score of cache overlap and load (our re-implementation) |
  | `cacheroute` | CacheRoute: every 30 s, give each prefix ⌈request rate / per-GPU capacity⌉ GPUs |
  | `cacheroute_affinity` | CacheRoute without replication (one GPU per prefix), control for H1 |
  | `rr`, `ll` | Round robin, least loaded |

  `policies/cache_est.py` estimates what each GPU has cached (LRU over the router's own dispatch history).
- **`cost_model.py`: the TTFT predictor** used by `ours`, with coefficients fitted on our GPUs
  (`configs/cost_model_indus_q1.yaml`, fitted with `tools/fit_cost_model.py` and `tools/fit_queue_term.py`).

## Repository layout

| Path | Contents |
|---|---|
| `router.py`, `policies/`, `cost_model.py` | Router, routing policies, TTFT cost model |
| `load_gen.py`, `real_ttft.py` | Workload generator and client; serial cold/hot TTFT profiler |
| `configs/` | Experiment configs (`E0`–`E3`, `E2L`, `smoke`), policy parameters, cost-model coefficients |
| `scripts/` | Running on the GPU server: worker start/stop, one run (`run_one.sh`), run matrices, batch scripts |
| `analysis/` | Validity checks, metrics, tables and figures (`report_figures.py`, `paper_figures.py`) |
| `tools/` | Calibration, cost-model fitting, offline checks, GPU watcher, report export |
| `results/` | Raw per-run data (`<exp>/<config>/<policy>_seed<k>.{csv,jsonl,meta.json}`), tables, figures |
| `figures/tex/` | pgfplots (LaTeX) sources of the two main figures |
| `docs/` | Reports, runbook, plans, slides |
| `tests/`, `fake_worker.py` | Unit and end-to-end tests with a fake vLLM worker (no GPU needed) |

## Running

Local test without a GPU (fake vLLM worker):

```bash
python -m pytest -q
FAKE_TIME_SCALE=0.1 scripts/run_one.sh --config configs/smoke.yaml --name smoke_512_fake --policy rr --seed 0 --group A --backend fake
```

One real run on the GPU server (starts fresh vLLM workers, the router and the load generator, then cleans up):

```bash
scripts/run_one.sh --config configs/E3.yaml --name tw512x16k_drift90_r0.75 --policy ours --seed 0 --group A
```

Analysis and figures (on the results in `results/`):

```bash
python analysis/analyze.py --help
python analysis/report_figures.py compare      # Figure 2 (policy comparison)
python analysis/paper_figures.py               # paper-style figures for the slides
```

See [docs/RUNBOOK.md](docs/RUNBOOK.md) for the full procedure (GPU groups, ports, preflight checks, stopping).
Software versions are in `env/versions.txt`; vLLM flags in `env/vllm_flags.env`.
