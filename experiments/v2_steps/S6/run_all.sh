#!/usr/bin/env bash
# S6 (GPUs 0-3): free check on 2 dev documents per dataset, then, only if the gate passes, the test build (rebuild 2 of 4),
# mapping and scoring. Resumable: the build steps continue from the construction cache.
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/v2_steps/env.sh
L=experiments/v2_steps/S6/logs; mkdir -p $L
bash experiments/v2_steps/S6/run_build.sh check
$PYTHON experiments/v2_steps/S6/scripts/s6_map.py --part check > $L/map_check.log 2>&1
$PYTHON experiments/v2_steps/S6/scripts/s6_score.py --part check > $L/score_check.log 2>&1 || { echo "S6 gate failed: see $L/score_check.log"; exit 3; }
bash experiments/v2_steps/S6/run_build.sh test
$PYTHON experiments/v2_steps/S6/scripts/s6_map.py --part test > $L/map_test.log 2>&1
