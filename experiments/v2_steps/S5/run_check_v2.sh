#!/usr/bin/env bash
# S5 check v2 (passage evidence, one pair per call) with the indexing model, then provisional labels (Qwen3.5-27B), then the gate for v1 and v2.
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" VLLM_CACHE_ROOT="${V2_CACHE}/vllm_cache" VLLM_USE_FLASHINFER_SAMPLER=0
D="${V2_REPO}/experiments/v2_steps/S5/scripts"; LOG_DIR="${V2_REPO}/experiments/v2_steps/S5/logs"; mkdir -p "${LOG_DIR}"
cd "${D}"
M30="$("${PYTHON}" -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-30B-A3B-Instruct-2507', cache_dir='${TRANSFORMERS_CACHE}', local_files_only=True))")"
M27="$("${PYTHON}" -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3.5-27B', revision='81a287ca484a5e71148f5beb7f367bb5286d70f9', cache_dir='${TRANSFORMERS_CACHE}', local_files_only=True))")"
"${PYTHON}" s5_check.py --model-path "${M30}" --tp 4 --version v2 > "${LOG_DIR}/04_check_v2.log" 2>&1
"${PYTHON}" s5_label_provisional.py --model-path "${M27}" --tp 4 > "${LOG_DIR}/05_labels_provisional.log" 2>&1
"${PYTHON}" s5_gate.py > "${LOG_DIR}/06_gate_v1.log" 2>&1
"${PYTHON}" s5_gate.py v2 > "${LOG_DIR}/07_gate_v2.log" 2>&1
