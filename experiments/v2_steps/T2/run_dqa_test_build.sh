#!/usr/bin/env bash
# Target 2, idea F2 test build (rebuild 3 of 4, only after the dev gate passed): index the 54 DetectiveQA test novels with the published v1 profile (greedy, seed 42,
# the probe's decoding), GPUs 0-3. Resumable: rerun to continue from the construction cache.
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/v2_steps/env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PORT="${VLLM_PORT:-29564}"
export SADI_OUTPUT_DIR=/mnt/cache/taghavi/saadi_v2/builds
export TMPDIR=/mnt/cache/taghavi/saadi_v2/tmp
mkdir -p experiments/v2_steps/T2/logs
$PYTHON experiments/v2_steps/T2/scripts/dqa_prep_test.py
start=$(date +%s)
export SAADI_USAGE_LOG=/mnt/cache/taghavi/saadi_v2/dqa/usage_test.jsonl   # token ledger
$PYTHON scripts/run_study.py --suite probe_bridge --profile published --datasets detectiveqa_test --retrievers bm25 --stage ingest --tensor-parallel-size 4 ${DRY:+--dry-run} 2>&1 | tee experiments/v2_steps/T2/logs/02_dqa_test_build.log | grep -v -i "warn" | tail -40
echo "{\"seconds\": $(( $(date +%s) - start ))}" > experiments/v2_steps/T2/logs/02_dqa_test_build.time.json
