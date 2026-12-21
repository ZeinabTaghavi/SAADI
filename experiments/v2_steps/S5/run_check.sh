#!/usr/bin/env bash
# S5 offline check (before any build): the identity question on pending pairs from run 1b, GPUs 0-3. Seed 42.
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export VLLM_CACHE_ROOT="${V2_CACHE}/vllm_cache"
export VLLM_USE_FLASHINFER_SAMPLER=0
D="${V2_REPO}/experiments/v2_steps/S5/scripts"; LOG_DIR="${V2_REPO}/experiments/v2_steps/S5/logs"; mkdir -p "${LOG_DIR}"
MODEL_PATH="$("${PYTHON}" -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-30B-A3B-Instruct-2507', cache_dir='${TRANSFORMERS_CACHE}', local_files_only=True))")"
"${PYTHON}" "${D}/s5_pairs.py" > "${LOG_DIR}/01_pairs.log" 2>&1
"${PYTHON}" "${D}/s5_check.py" --model-path "${MODEL_PATH}" --tp 4 > "${LOG_DIR}/02_check.log" 2>&1
"${PYTHON}" "${D}/s5_gate.py" 2>&1 | tee "${LOG_DIR}/03_gate.log"
