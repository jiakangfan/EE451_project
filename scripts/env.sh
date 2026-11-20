# shellcheck shell=bash
# scripts/env.sh -- sourced by every run script.  Definitions only: no process is started here.
# (plan 05 T1; group layout from 00_contracts.md section 6a)

EE451_ROOT="${EE451_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"

# Python environment.  First match wins unless VENV is set explicitly:
#   repo-local venv/ (laptop) -> ~/ee451/venv (indus project venv, plan 01) -> ~/ee451_serving/venv (owner's, read-only)
if [[ -z "${VENV:-}" ]]; then
    for _v in "$EE451_ROOT/venv" "$HOME/ee451/venv" "$HOME/ee451_serving/venv"; do
        if [[ -x "$_v/bin/python" ]]; then VENV="$_v"; break; fi
    done
    unset _v
fi
VENV="${VENV:-}"
PY="${PY:-${VENV:+$VENV/bin/python}}"
PY="${PY:-python3}"
VLLM_BIN="${VLLM_BIN:-${VENV:+$VENV/bin/vllm}}"
VLLM_BIN="${VLLM_BIN:-vllm}"

# vLLM flags: single source of truth.
# shellcheck source=../env/vllm_flags.env
source "$EE451_ROOT/env/vllm_flags.env"
VLLM_FLAGS_FILE="$EE451_ROOT/env/vllm_flags.env"

# Model must already be in the HF cache (plan 01 T4); never touch the hub at startup.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# HF_HOME: leave whatever the user has (default ~/.cache/huggingface).

# FlashInfer JIT needs nvcc.  run_router.sl hard-coded a CARC spack path; on indus use CUDA_HOME if set,
# else /usr/local/cuda when it exists.
if [[ -z "${CUDA_HOME:-}" && -d /usr/local/cuda ]]; then CUDA_HOME=/usr/local/cuda; fi
if [[ -n "${CUDA_HOME:-}" && -d "$CUDA_HOME/bin" ]]; then
    export CUDA_HOME
    case ":$PATH:" in *":$CUDA_HOME/bin:"*) ;; *) PATH="$CUDA_HOME/bin:$PATH" ;; esac
fi

# Triton / inductor compile C stubs and need Python.h.  indus has no python3-dev; the owner keeps
# extracted headers in ~/python310_headers (his serve.sh sets CPATH the same way).  Read-only use.
_pyh="${PYTHON_HEADERS:-$HOME/python310_headers/usr/include}"
if [[ ! -f /usr/include/python3.10/Python.h && -f "$_pyh/python3.10/Python.h" ]]; then
    export CPATH="$_pyh/python3.10:$_pyh${CPATH:+:$CPATH}"
    export C_INCLUDE_PATH="$_pyh/python3.10:$_pyh${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
fi
unset _pyh

# Two groups (owner decision 2026-11-19).  With n_workers < 3 a run uses the first n GPUs/ports of its
# group, or the GPUs given by --gpus (must belong to the group).  GPU i of a group always pairs with
# port i of that group.  There are no per-port overrides on purpose.
GROUP_A_GPUS=(0 1 2); GROUP_A_PORTS=(8001 8002 8003); GROUP_A_ROUTER=8000
GROUP_B_GPUS=(3 4 5); GROUP_B_PORTS=(8011 8012 8013); GROUP_B_ROUTER=8010

# Timeouts (seconds)
STARTUP_TIMEOUT_S="${STARTUP_TIMEOUT_S:-600}"     # first start with a cold compile cache can take 3-4 min
ROUTER_TIMEOUT_S="${ROUTER_TIMEOUT_S:-30}"
STOP_TIMEOUT_S="${STOP_TIMEOUT_S:-60}"
GPU_RELEASE_TIMEOUT_S="${GPU_RELEASE_TIMEOUT_S:-90}"
LOADGEN_SLACK_S="${LOADGEN_SLACK_S:-300}"         # watchdog = expected_duration_s + this

# Shared-machine thresholds
export GPU_IDLE_MEM_MIB="${GPU_IDLE_MEM_MIB:-1024}"   # target GPU above this = "someone is using it"
export GPU_IDLE_UTIL_PCT="${GPU_IDLE_UTIL_PCT:-5}"
LOAD1_WARN="${LOAD1_WARN:-16}"                      # 25% of 64 cores; above it preflight warns
DISK_MIN_GB="${DISK_MIN_GB:-50}"

# Output roots.  The fake backend can only ever write to results_fake/.
RESULTS_ROOT="${RESULTS_ROOT:-$EE451_ROOT/results}"
FAKE_RESULTS_ROOT="$EE451_ROOT/results_fake"
LOGS_ROOT="${LOGS_ROOT:-$EE451_ROOT/logs}"
