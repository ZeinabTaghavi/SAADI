#!/usr/bin/env bash
# S6 test build (rebuild 2 of 4; its free check passed, results/v2_steps/S6/gate.json) and mapping. GPUs 0-3.
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
cd "$(dirname "$0")/../../.."
source experiments/v2_steps/env.sh
L=experiments/v2_steps/S6/logs
bash experiments/v2_steps/S6/run_build.sh test
$PYTHON experiments/v2_steps/S6/scripts/s6_map.py --part test > $L/map_test.log 2>&1
