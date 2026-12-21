#!/usr/bin/env bash
# S6 build (GPUs 0-3): 500-token extraction windows, profile s6_w500 (published + output budget 8192 tokens, see configs/profiles/s6_w500.yaml), greedy seed 42.
# Usage: bash run_build.sh check   (2 dev documents per dataset: the free check)
#        bash run_build.sh test    (all test documents of MuSiQue-32K and QASPER-64K: rebuild 2 of 4)
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
PART="${1:?check or test}"
cd "$(dirname "$0")/../../.."
source experiments/v2_steps/env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_PORT="${VLLM_PORT:-29563}"
export SADI_OUTPUT_DIR=/mnt/cache/taghavi/saadi_v2/builds TMPDIR=/mnt/cache/taghavi/saadi_v2/tmp
$PYTHON experiments/v2_steps/S6/scripts/s6_prep.py
for ds in musique_32k qasper_64k; do
  start=$(date +%s)
  export SAADI_USAGE_LOG=/mnt/cache/taghavi/saadi_v2/s6/usage_${ds}_${PART}.jsonl   # token ledger for the cost model
  $PYTHON scripts/run_study.py --suite probe_bridge --profile s6_w500 --datasets s6_${ds}_w500_${PART} --retrievers bm25 --stage ingest --tensor-parallel-size 4 ${DRY:+--dry-run} \
    > experiments/v2_steps/S6/logs/build_${ds}_${PART}.log 2>&1
  echo "{\"dataset\": \"${ds}\", \"part\": \"${PART}\", \"seconds\": $(( $(date +%s) - start ))}" >> experiments/v2_steps/S6/logs/build_times.jsonl
done
