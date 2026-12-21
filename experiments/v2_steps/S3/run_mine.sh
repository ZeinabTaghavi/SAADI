#!/usr/bin/env bash
# S3 part 1 (GPU): alias mining with Qwen3.5-27B on GPUs 0-3, tensor parallel 4. Seed 42.
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export VLLM_CACHE_ROOT="${V2_CACHE}/vllm_cache"
export VLLM_USE_FLASHINFER_SAMPLER=0  # no CUDA toolkit on this server: flashinfer cannot JIT its sampler
MODEL_PATH="$("${PYTHON}" -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3.5-27B', revision='81a287ca484a5e71148f5beb7f367bb5286d70f9', cache_dir='${TRANSFORMERS_CACHE}', local_files_only=True))")"
LOG_DIR="${V2_REPO}/experiments/v2_steps/S3/logs"; mkdir -p "${LOG_DIR}"
"${PYTHON}" "${V2_REPO}/experiments/v2_steps/S3/scripts/mine_aliases.py" --model-path "${MODEL_PATH}" --tp 4 "$@" 2>&1 | tee "${LOG_DIR}/01_mine${1:+_pass2}.log" | grep "^\[S3\|Error\|error" || true
