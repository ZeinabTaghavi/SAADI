#!/usr/bin/env bash
# S4: decision numbers from runs already computed (CPU, seconds). Needs S0-S3.
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
"${PYTHON}" "${V2_REPO}/experiments/v2_steps/S4/scripts/s4.py"
"${PYTHON}" "${V2_REPO}/experiments/v2_steps/S4/scripts/s4.py" --s2b
"${PYTHON}" -m v2.report_md
