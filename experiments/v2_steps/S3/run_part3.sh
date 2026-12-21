#!/usr/bin/env bash
# S3 part 3 (GPU 0-3): LLM-written questions from gold sentences with form A + provisional alias labels (Qwen3.5-27B).
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" VLLM_CACHE_ROOT="${V2_CACHE}/vllm_cache" VLLM_USE_FLASHINFER_SAMPLER=0
MODEL_PATH="$("${PYTHON}" -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3.5-27B', revision='81a287ca484a5e71148f5beb7f367bb5286d70f9', cache_dir='${TRANSFORMERS_CACHE}', local_files_only=True))")"
LOG_DIR="${V2_REPO}/experiments/v2_steps/S3/logs"
"${PYTHON}" "${V2_REPO}/experiments/v2_steps/S3/scripts/s3_part3.py" gen --model-path "${MODEL_PATH}" > "${LOG_DIR}/06_part3_gen.log" 2>&1
"${PYTHON}" "${V2_REPO}/experiments/v2_steps/S3/scripts/s3_part3.py" build 2>&1 | tee "${LOG_DIR}/07_part3_build.log" | grep "^\[S3"
