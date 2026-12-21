#!/usr/bin/env bash
# S5 merge test, GPU part (GPUs 0-3, about 15 minutes): check v3 (Qwen3-30B, causal passage, v2 prompt) and provisional
# labels (Qwen3.5-27B, not the indexing model) on every dev candidate pair; then the CPU merge test (arms A0-A4).
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
export CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_CACHE_ROOT="${V2_CACHE}/vllm_cache" VLLM_USE_FLASHINFER_SAMPLER=0
D="${V2_REPO}/experiments/v2_steps/S5/scripts"; LOG_DIR="${V2_REPO}/experiments/v2_steps/S5/logs"; mkdir -p "${LOG_DIR}"
cd "${D}"
M30="$("${PYTHON}" -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3-30B-A3B-Instruct-2507', cache_dir='${TRANSFORMERS_CACHE}', local_files_only=True))")"
M27="$("${PYTHON}" -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen3.5-27B', revision='81a287ca484a5e71148f5beb7f367bb5286d70f9', cache_dir='${TRANSFORMERS_CACHE}', local_files_only=True))")"
"${PYTHON}" s5_dev_pairs.py > "${LOG_DIR}/08_dev_pairs.log" 2>&1
"${PYTHON}" s5_check.py --model-path "${M30}" --tp 4 --version v3 --pairs dev_pairs.jsonl > "${LOG_DIR}/09_dev_check_v3.log" 2>&1
"${PYTHON}" s5_label_provisional.py --model-path "${M27}" --tp 4 --pairs dev_pairs.jsonl --all > "${LOG_DIR}/10_dev_labels.log" 2>&1
"${PYTHON}" s5_merge.py > "${LOG_DIR}/11_merge_test.log" 2>&1
