#!/usr/bin/env bash
# S7 (what the reader receives), one part: contexts, reader (GPUs 0-3, tensor parallel 4, seed 42), scores.
# usage: bash experiments/v2_steps/S7/run_all.sh dev|test   (test needs results/v2_steps/S7/primary_S7.json and the S6 runs)
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/v2_steps/env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_USE_FLASHINFER_SAMPLER=0
PART=${1:-dev}; L=experiments/v2_steps/S7/logs
$PYTHON experiments/v2_steps/S7/scripts/s7_runs.py > $L/00_runs.log 2>&1
[ -f /mnt/cache/taghavi/saadi_v2/S7/contexts_${PART}.jsonl.gz ] || $PYTHON experiments/v2_steps/S7/scripts/s7.py prep --part $PART > $L/01_prep_${PART}.log 2>&1
$PYTHON experiments/v2_steps/S7/scripts/s7.py read --part $PART > $L/02_read_${PART}.log 2>&1
$PYTHON experiments/v2_steps/S7/scripts/s7.py score --part $PART > $L/03_score_${PART}.log 2>&1
