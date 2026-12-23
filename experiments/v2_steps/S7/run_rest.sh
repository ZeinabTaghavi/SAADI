#!/usr/bin/env bash
# S7 after the dev reader: exploratory note controls on dev (dev_x), then the test part, printed once
# (pre-registered conditions + the two exploratory controls, decided before any dev_x answer). GPUs 0-3.
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/v2_steps/env.sh
export CUDA_VISIBLE_DEVICES=0,1,2,3 VLLM_USE_FLASHINFER_SAMPLER=0
L=experiments/v2_steps/S7/logs; S=experiments/v2_steps/S7/scripts/s7.py; C=/mnt/cache/taghavi/saadi_v2/S7
$PYTHON $S read --part dev_x > $L/02_read_dev_x.log 2>&1
while pgrep -f "s7.py prep --part test" > /dev/null; do sleep 30; done
[ -f $C/contexts_test.jsonl.gz ] || $PYTHON $S prep --part test > $L/01_prep_test.log 2>&1
[ -f $C/contexts_test_x.jsonl.gz ] || $PYTHON $S prep --part test_x > $L/01_prep_test_x.log 2>&1
$PYTHON $S read --part test > $L/02_read_test.log 2>&1
$PYTHON $S read --part test_x > $L/02_read_test_x.log 2>&1
