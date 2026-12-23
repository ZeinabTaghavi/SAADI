#!/bin/bash
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
# V1u: v1 states re-parsed without the 5-entity cap (CPU only, no LLM call). Rule: results/v2_steps/V1u/primary_V1u.json
set -e
cd "$(dirname "$0")/../../.."
source experiments/v2_steps/env.sh
export V2_WORKERS=${V2_WORKERS:-8}
for ds in musique_32k qasper_64k novelhopqa loogle; do
  $PYTHON experiments/v2_steps/V1u/scripts/v1u.py validate --ds $ds > experiments/v2_steps/V1u/logs/validate_$ds.log 2>&1
done
for ds in musique_32k qasper_64k novelhopqa loogle; do
  $PYTHON experiments/v2_steps/V1u/scripts/v1u.py extract --ds $ds > experiments/v2_steps/V1u/logs/extract_$ds.log 2>&1 &
done
wait
$PYTHON experiments/v2_steps/V1u/scripts/v1u_score.py --part dev > experiments/v2_steps/V1u/logs/score_dev.log 2>&1
