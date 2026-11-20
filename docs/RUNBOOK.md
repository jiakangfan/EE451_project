# RUNBOOK: running EE451 experiments on indus (short version)

Audience: a teammate with indus access. Full design: `docs/plans/05_stage3_orchestration_runbook.md` and
`docs/plans/01_stage0_environment.md`. This page covers only what you type.

## 0. Rules that override everything (owner, 00_contracts.md §6a)

1. **Before every use of indus GPUs, tell the owner and get an explicit yes**: what will run, which
   GPUs, roughly how long. One approval covers one batch only. It does not carry over to the next one.
2. Never start a GPU process without that approval. Read-only queries (`nvidia-smi`, `ls`) are fine.
3. Never touch, stop or disturb anything already running (other users' processes, their tmux sessions).
4. Re-check `nvidia-smi` right before starting. If a target GPU has any other process, **stop and report**.
   Never switch to other GPUs.

Our scripts enforce what they can. Every GPU-starting command prints what it will run and on which GPUs.
It then runs `scripts/preflight.sh` and refuses to start if a target GPU or port is busy. Cleanup only
signals process groups the script itself started (recorded in `pids.tsv`).
**Never** use `pkill`, `killall`, `fuser -k`, `nvidia-smi --gpu-reset`, `tmux kill-server` or `sudo`.
Only use tmux sessions named `ee451_*`.

Request template (paste the `scripts/preflight.sh` output under it):
> Request for indus GPUs, batch <name>. What: <e.g. E1 seed 0, 4 configs x 7 policies, 3 vLLM workers per
> group, Qwen3-8B, loopback only>. GPUs: 0-5 (group A = 0-2, group B = 3-5). Time: about <x> h, hard limit <y> h.
> I re-check nvidia-smi before each run and stop if any of these GPUs is in use. I only stop processes I started. OK to start?

## 1. Layout

| | group A | group B |
|---|---|---|
| GPUs | 0, 1, 2 | 3, 4, 5 |
| worker ports | 8001-8003 | 8011-8013 |
| router port | 8000 | 8010 |

All servers listen on 127.0.0.1 only. vLLM flags come from one file, `env/vllm_flags.env`: Qwen/Qwen3-8B at
revision `b968826d…`, `--gpu-memory-utilization 0.92`, `--enable-prefix-caching`, and the default
max_num_batched_tokens, which is recorded per run. Paths, groups and timeouts live in `scripts/env.sh`.
**All policies of one config run in the same group.** Split work between groups by config, never by policy.
`run_one.sh` refuses a config that already has valid results from the other group.

## 2. One-time bring-up on indus (no GPU)

```bash
ssh indus                                   # USC VPN required
git clone <repo> ~/ee451/router && cd ~/ee451/router
# venv: scripts/env.sh picks ./venv, then ~/ee451/venv, then ~/ee451_serving/venv (or export VENV=...)
CUDA_VISIBLE_DEVICES="" $VENV/bin/python -c "import vllm; print(vllm.__version__)"   # expect 0.31.0
ls ~/.cache/huggingface/hub | grep -i qwen3-8b    # model must be cached: workers start with HF_HUB_OFFLINE=1
export CUDA_HOME=/usr/local/cuda                  # if nvcc lives elsewhere; FlashInfer JIT needs it
bash -n scripts/*.sh && scripts/workers.sh start --group A --dry-run   # prints the exact vLLM commands
```

Still to decide on indus (B0): whether `--enable-prompt-tokens-details` is needed for `cached_tokens`
(see the commented line in `env/vllm_flags.env`, and plan 01 T8.3).

## 3. Before each batch (read-only, ~1 min)

```bash
cd ~/ee451/router && git pull --ff-only && git status      # clean tree; note the commit
scripts/preflight.sh --group A        # and/or --group B; exit 0 = all clear, 11 = GPU busy, 10 = port taken
```
Send the request (§0) with this output and wait for the yes.

## 4. Manual worker bring-up (B0 checks)

```bash
scripts/workers.sh start  --group A [--gpus 0]   # preflight, start, wait /health, print KV capacity
scripts/workers.sh health --group A
scripts/workers.sh stop   --group A              # only our recorded process groups; waits for GPU memory release
```

## 5. One run

```bash
scripts/run_one.sh --config configs/smoke.yaml --name smoke_8k_rps2 --policy rr --seed 0 --group A
#   --dry-run       print everything, start nothing
#   --gpus 0        subset of the group (E0 uses n_workers: 1 -> GPU 0 / GPU 3 automatically)
#   --force         redo even if a valid result exists
```
Each run does preflight, a **fresh worker start** (clears the prefix cache), the router, `load_gen.py run`,
stop router then workers, a wait for GPU memory release, and `meta.json`. Typical overhead is ~2 min per run.
Exit codes: 0 ok/skip, 2 config, 10 port, 11 GPU busy (stop + report), 12 worker start, 13 router, 14 our
GPU memory not released (inspect, do not reset), 20 invalid, 21 disturbed, 30 interrupted.

## 6. A matrix in tmux

```bash
scripts/run_matrix.sh plan  --config configs/E1.yaml --group A --configs 'len8k_s0.8_r0.25,len8k_s0.8_r0.5'
scripts/run_matrix.sh start --config configs/E1.yaml --group A --configs 'len8k_s0.8_r0.25,len8k_s0.8_r0.5'
scripts/run_matrix.sh start --config configs/E1.yaml --group B --configs 'len8k_s0.8_r0.75,len8k_s0.8_r1.0'
scripts/run_matrix.sh status --group A          # progress; tmux attach -t ee451_mx_A to watch (Ctrl-b d detaches)
```
- `start` prints the plan, opens tmux session `ee451_mx_<group>` and returns. SSH drops do not matter.
- The default is seed 0 only. `--seeds 0,1,2` later; all configs finish one seed before the next one starts.
- Several files: `--config configs/E2.yaml,configs/E3.yaml`. Per-config `policies:` lists are honoured.
- Re-running `start` resumes: items with a valid result are skipped. Items whose code/config hash changed
  are listed as STALE and skipped unless you add `--redo-stale`.
- Retries: invalid gets 1 retry. Disturbed waits 10 min, then up to 2 retries. Worker-start failure gets 1 retry.
  A busy GPU or port, a config error or unreleased memory **blocks** the group (status shows why).
- Logs: `logs/matrix/<group>/{driver.log,progress.log,status.json}`, per run `logs/runs/<exp>/<cfg>/<policy>_seed<k>/<ts>/`.

## 7. Stopping

```bash
scripts/run_matrix.sh stop --group A         # finishes the current run, then exits
scripts/run_matrix.sh stop --group A --now   # aborts the current run; its trap stops only its own processes
```
A single `run_one.sh` in a terminal: press Ctrl-C (exit 30, cleanup runs).
Afterwards check that `nvidia-smi` shows no process of ours on the group's GPUs.

## 8. Calibration (E0) and the interference pair

```bash
scripts/run_pair.sh                                   # itf_A_alone on A, then itf_A_par + itf_B_par together
scripts/run_e0.sh profile --group A                   # concurrency profile on GPU 0 -> results/E0/profile_conc.csv
scripts/run_e0.sh profile --group A --legacy          # serial profile (step 0.4 re-check)
scripts/run_e0.sh sweep --group A --length 8192       # adaptive q_cap sweep (appends levels to configs/E0.yaml)
scripts/run_e0.sh sweep --group B --length 2048       # B runs other lengths in parallel (one length = one GPU)
scripts/run_e0.sh kv && scripts/run_e0.sh summary     # KV capacity per GPU; q_cap per length
# laptop, after copying results back:
python tools/calibrate.py writeback --kv <C> --summary results/E0/qcap_summary.json --e0-num-docs   # review
python tools/calibrate.py writeback --kv <C> --summary results/E0/qcap_summary.json --e0-num-docs --apply
```
Only `configs/E0.yaml` holds the `calibration` block. Other YAMLs point to it with `calibration_from`.
If a sweep prints `STOP AND ASK`, stop and bring it to the team.

## 9. Where results go

- Real runs: `results/<exp>/<config>/<policy>_seed<k>.{csv,jsonl,meta.json}`. `meta.json` is written last,
  so its presence means the run is complete. It holds git commit, config copy, policy params, group/GPUs,
  nvidia-smi + uptime before/after, KV capacity, router info, `valid`/`invalid_reasons`/`disturbed`,
  `backend` and `result_code_hash`.
- Replaced or invalid earlier attempts: `results/_attempts/...` (not in git).
- Fake-backend runs (local tests): `results_fake/` only, `backend: "fake"`. Never use them for numbers.
- Copy back to the laptop: `rsync -a indus:~/ee451/router/results/ results/`

## 10. Local self-test (laptop, no GPU)

```bash
venv/bin/python -m pytest tests/test_scripts.py -q     # fake backend end-to-end, SIGTERM cleanup, matrix stop/resume
FAKE_TIME_SCALE=0.1 scripts/run_one.sh --config configs/smoke.yaml --name smoke_512_fake --policy rr --seed 0 --group A --backend fake
```

## 11. Troubleshooting

| symptom | do |
|---|---|
| preflight exit 11 | someone uses the GPU: stop, report to the owner, do not switch GPUs |
| preflight exit 10 | port taken: `ss -ltnp` shows only your own processes; report |
| worker OOM / "free memory less than desired" | foreign memory on the GPU: stop, report; never lower gpu-memory-utilization |
| exit 14 | our process did not free memory: check `logs/runs/.../pids.tsv` and stop only those PGIDs; never reset the GPU |
| FlashInfer / nvcc errors | set `CUDA_HOME` |
| `cached_tokens` all 0 | enable `--enable-prompt-tokens-details` in `env/vllm_flags.env` |
| hangs on HF hub | the model is not in the cache (startup runs offline) |
