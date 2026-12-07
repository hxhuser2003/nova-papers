#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gpus=a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --account=rashidin_1753
#SBATCH --job-name=qasper-user-sim
#SBATCH --output=user-sim_%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"

# Runs the full eval/user_simulation_questions.jsonl set (140 probes) directly
# through backend.agent_loop.run_episode against a real vLLM server on this
# node -- scripts/run_user_simulation.py -- then classifies every failure into
# a specific, raw-text-backed cause with scripts/analyze_user_simulation.py,
# writing docs/USER_SIMULATION_AUTOMATED.md. Complements the separately
# preserved, complete 2026-11-29 browser pass:
# this gets every round's raw model output, which the browser could not see,
# and isn't subject to Colab's runtime-disconnect risk.
#
# Usage: sbatch scripts/carc_run_user_simulation.sh <checkpoint-dir> <adapter-name> [base-model]
# e.g.:  sbatch scripts/carc_run_user_simulation.sh checkpoints/p1-data1000-step1000 p1-data1000-step1000

CHECKPOINT="${1:?Usage: carc_run_user_simulation.sh <checkpoint-dir> <adapter-name> [base-model]}"
ADAPTER_NAME="${2:?Usage: carc_run_user_simulation.sh <checkpoint-dir> <adapter-name> [base-model]}"
BASE_MODEL="${3:-Qwen/Qwen2.5-3B-Instruct}"
[[ -f "$CHECKPOINT/adapter_config.json" ]] || { echo "FATAL: $CHECKPOINT/adapter_config.json not found" >&2; exit 1; }

module load ver/2607 gcc/15.3.0 cuda/13.0.3
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
command -v nvcc > /dev/null || { echo 'FATAL: nvcc still not on PATH after module load' >&2; exit 1; }
export HF_HOME="${HF_HOME:-/scratch1/${USER}/hf-cache}"

PYTHON="${GRPO_PYTHON:-python3}"
if [[ ! -x .venv-grpo/bin/python ]]; then
    "$PYTHON" -m venv .venv-grpo
fi
source .venv-grpo/bin/activate
python -m pip install -r requirements-training.txt
python -m pip install 'fastapi>=0.115,<1' 'httpx>=0.27,<1' 'pydantic-settings>=2.6,<3' \
    'pymupdf>=1.25,<2' 'rank-bm25>=0.2.2,<0.3'

VLLM_PID=''
cleanup() { [[ -n "$VLLM_PID" ]] && kill "$VLLM_PID" 2>/dev/null || true; }
trap cleanup EXIT

# Same per-job port randomization as the other carc_*.sh scripts -- avoids
# collisions when several of these land on the same shared GPU node.
VLLM_PORT=$((20000 + SLURM_JOB_ID % 20000))

vllm serve "$BASE_MODEL" --host 127.0.0.1 --port "$VLLM_PORT" \
    --dtype bfloat16 --enforce-eager --max-model-len 8192 --gpu-memory-utilization 0.80 \
    --enable-lora --max-lora-rank 16 --lora-modules "${ADAPTER_NAME}=${CHECKPOINT}" \
    > "vllm_${SLURM_JOB_ID}.log" 2>&1 &
VLLM_PID=$!
READY=0
for ((i=0; i<120; i++)); do
    kill -0 "$VLLM_PID" 2>/dev/null || { tail -80 "vllm_${SLURM_JOB_ID}.log"; exit 1; }
    if curl --fail --silent --max-time 2 "http://127.0.0.1:$VLLM_PORT/v1/models" > /dev/null; then READY=1; break; fi
    sleep 5
done
[[ "$READY" == 1 ]] || { echo "FATAL: vLLM did not become ready" >&2; tail -80 "vllm_${SLURM_JOB_ID}.log"; exit 1; }
curl -s "http://127.0.0.1:$VLLM_PORT/v1/models" | grep -q "\"${ADAPTER_NAME}\"" \
    || { echo "FATAL: adapter '${ADAPTER_NAME}' not listed by the server" >&2; exit 1; }

python -m scripts.run_user_simulation --base-url "http://127.0.0.1:${VLLM_PORT}" \
    --model "$ADAPTER_NAME" --checkpoint "$CHECKPOINT" --base-model "$BASE_MODEL"
python -m scripts.analyze_user_simulation

echo "Done. Automated findings: docs/USER_SIMULATION_AUTOMATED.md"
echo "Raw traces: eval/results/user_simulation_full.jsonl"
