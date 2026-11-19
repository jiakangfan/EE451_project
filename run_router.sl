#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128GB
#SBATCH --time=2:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:l40s:2
#SBATCH --output=router_%j.out
#SBATCH --error=router_%j.err

# 2 L40S, one vllm worker per GPU.
# router.py also implements lt / p2c / hash, but they are not run here: with 2
# workers p2c is identical to ll, and with every prompt the same length lt is
# identical to ll too. They become useful once doc lengths vary.

set -u
cd "$SLURM_SUBMIT_DIR"

MODEL=Qwen/Qwen3-8B
export N_WORKERS=2
export RATE=4.0
POLICIES="rr ll cache ours"

# FlashInfer JIT needs nvcc; loading the cuda module swaps out gcc 13, so add the dir only.
export CUDA_HOME=/apps/spack/2607/pkgs/linux-x86_64_v3/cuda-13.0.3-dafo5ba
export PATH=$CUDA_HOME/bin:$PATH
source ~/ee451/venv/bin/activate

nvidia-smi --query-gpu=index,name,memory.total --format=csv
nvcc --version | tail -1
echo "N_WORKERS=$N_WORKERS  RATE=$RATE  POLICIES=$POLICIES"

PIDS=()

start_workers () {
    PIDS=()
    local g port
    for g in $(seq 0 $((N_WORKERS - 1))); do
        port=$((8001 + g))
        # vLLM 0.31.0: --disable-log-requests is gone; request logging is off by default.
        CUDA_VISIBLE_DEVICES=$g vllm serve $MODEL --port $port --gpu-memory-utilization 0.90 \
            --enable-prefix-caching > vllm$port.log 2>&1 &
        PIDS+=($!)
    done
    for g in $(seq 0 $((N_WORKERS - 1))); do
        wait_up $((8001 + g)) ${PIDS[$g]}
    done
}

wait_up () {
    local port=$1 pid=$2 i
    for i in $(seq 1 240); do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "FATAL: vllm on $port exited during startup; tail of its log:"
            tail -30 vllm$port.log
            exit 1
        fi
        curl -sf "http://localhost:$port/health" >/dev/null && { echo "vllm $port up after $((i*5))s"; return 0; }
        sleep 5
    done
    echo "FATAL: vllm on $port never became healthy"; exit 1
}

stop_workers () {
    kill "${PIDS[@]}" 2>/dev/null
    wait "${PIDS[@]}" 2>/dev/null
    sleep 5
}

# Each policy must start from a cold KV cache, or policy N inherits policy N-1's hits.
reset_caches () {
    local g port code
    for g in $(seq 0 $((N_WORKERS - 1))); do
        port=$((8001 + g))
        code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "http://localhost:$port/reset_prefix_cache")
        if [ "$code" != "200" ]; then
            echo "reset_prefix_cache on $port returned $code -- restarting workers instead"
            stop_workers; start_workers; return
        fi
    done
    echo "prefix caches reset"
}

start_workers

first=1
for P in $POLICIES; do
    [ $first -eq 1 ] || reset_caches
    first=0

    POLICY=$P uvicorn router:app --port 8000 --log-level warning > router_$P.log 2>&1 &
    RP=$!
    for i in $(seq 1 30); do
        kill -0 $RP 2>/dev/null || { echo "FATAL: router died"; tail -20 router_$P.log; exit 1; }
        curl -sf http://localhost:8000/docs >/dev/null 2>&1 && break
        sleep 1
    done

    echo
    echo "=============== POLICY = $P ==============="
    python load_gen.py "$P"
    for g in $(seq 0 $((N_WORKERS - 1))); do
        echo -n "  worker $((8001 + g)) prefix cache: "
        curl -s "http://localhost:$((8001 + g))/metrics" \
            | grep -E '^vllm:(gpu_)?prefix_cache_(queries|hits)_total' | tr '\n' ' '
        echo
    done

    kill $RP 2>/dev/null; wait $RP 2>/dev/null
done

stop_workers
echo
echo "=============== done ==============="
ls -la load_*.csv
