#!/usr/bin/env bash
# tools/collect_env.sh -- write env/versions.txt and env/topology.txt (plan 01 T5/T6).
# Read-only: nvidia-smi queries, version strings, pip freeze.  Never starts GPU work.
#   tools/collect_env.sh [versions|topology|all]   (default all)
set -uo pipefail
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2
source scripts/env.sh
mkdir -p env
what="${1:-all}"

versions() {
    echo "## meta"
    echo "date_utc: $(date -u +%FT%TZ)"; echo "hostname: $(hostname)"; echo "user: $USER"
    echo "git_commit: $(git rev-parse HEAD)"; echo "git_dirty: $(git status --porcelain | wc -l)"
    echo "## os"
    grep PRETTY_NAME /etc/os-release; uname -r; ldd --version | head -1; echo "nproc: $(nproc)"
    lscpu | grep -E 'Model name|Socket\(s\)|NUMA node\(s\)'; free -g | grep Mem
    echo "## python"
    echo "venv: $VENV"; "$PY" -V; uv --version 2>/dev/null
    echo "## key_packages"
    "$PY" -B - <<'EOF'
import importlib.metadata as md
for n in ["vllm","torch","flashinfer-python","triton","transformers","tokenizers","xformers","fastapi",
          "uvicorn","httpx","numpy","scipy","pandas","pyyaml","pytest","matplotlib","huggingface-hub"]:
    try: print(f"{n}=={md.version(n)}")
    except md.PackageNotFoundError: print(f"{n}==(not installed)")
try:
    import torch; print("torch.version.cuda", torch.version.cuda); print("cudnn", torch.backends.cudnn.version())
except Exception as e: print("torch import failed:", e)
EOF
    echo "## cuda_toolkit"
    echo "CUDA_HOME=${CUDA_HOME:-}"; command -v nvcc; nvcc --version 2>/dev/null | grep release
    echo "CPATH=${CPATH:-}"
    echo "## driver"
    nvidia-smi | grep -m1 'Driver Version'
    echo "## gpus"
    nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,vbios_version,memory.total,persistence_mode,compute_mode,ecc.mode.current,power.limit,power.default_limit,power.max_limit,clocks.max.sm,clocks.max.memory,pcie.link.gen.max,pcie.link.width.max --format=csv
    echo "## model"
    local snap; snap=$(ls -d "${HF_HOME:-$HOME/.cache/huggingface}"/hub/models--Qwen--Qwen3-8B/snapshots/* 2>/dev/null | head -1)
    echo "repo: $MODEL"; echo "revision_pinned: $MODEL_REVISION"; echo "snapshot: ${snap:-(not downloaded)}"
    [[ -n "$snap" ]] && du -shL "$snap"
    echo "## vllm_flags"
    cat env/vllm_flags.env
    echo "## pip_freeze"
    uv pip freeze --python "$PY" 2>/dev/null
}

topology() {
    echo "## when"; date -u +%FT%TZ; uptime
    echo "## gpus"; nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,memory.used,memory.total,utilization.gpu --format=csv
    echo "## compute_apps"; nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
    echo "## topo"; nvidia-smi topo -m
    echo "## numa"; lscpu | grep -E 'NUMA|Socket|Core|Thread'; numactl -H 2>/dev/null || echo "numactl not installed"
    echo "## pcie"; nvidia-smi --query-gpu=index,pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max --format=csv
    echo "## selection"
    echo "group_A_gpus: ${GROUP_A_GPUS[*]}"; echo "group_B_gpus: ${GROUP_B_GPUS[*]}"
}

case "$what" in
    versions) versions > env/versions.txt 2>&1 ;;
    topology) topology > env/topology.txt 2>&1 ;;
    all) versions > env/versions.txt 2>&1; topology > env/topology.txt 2>&1 ;;
    *) echo "usage: $0 [versions|topology|all]" >&2; exit 2 ;;
esac
echo "wrote env/versions.txt env/topology.txt ($what)"
