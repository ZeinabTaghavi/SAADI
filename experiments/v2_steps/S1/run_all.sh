#!/usr/bin/env bash
# S1: per-word field scoring (BM25F) and its controls. CPU only, no GPU, no LLM call, no rebuild. Seed 42.
# Needs S0's states and runs. Usage: bash experiments/v2_steps/S1/run_all.sh
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
S1="${V2_REPO}/experiments/v2_steps/S1/scripts/s1.py"
LOG_DIR="${V2_REPO}/experiments/v2_steps/S1/logs"; mkdir -p "${LOG_DIR}"
export V2_WORKERS="${V2_WORKERS:-10}"

# 1. dev grids (dev queries only)
pids=(); for s in musique_32k qasper_64k novelhopqa loogle; do
  "${PYTHON}" "${S1}" grid --state "$s" > "${LOG_DIR}/01_grid_${s}.log" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done; grep -h "^\[S1" "${LOG_DIR}"/01_grid_*.log
# 2. selection on dev -> primary.json + sha256 (a rerun must reproduce the hashed file)
"${PYTHON}" "${S1}" select 2>&1 | tee "${LOG_DIR}/02_select.log" | grep "^\[S1"
# 3. primary.json goes to GitHub before any test number is computed
if [[ -z "$(git status --porcelain results/v2_steps/primary.json results/v2_steps/primary.json.sha256)" ]]; then
  echo "primary.json already committed"
else
  git add results/v2_steps/primary.json results/v2_steps/primary.json.sha256 results/v2_steps/S1/dev_grid.json
  git commit -q -m "S1: primary.json written and hashed on dev before any test number" && git push -q || echo "WARNING: push of primary.json failed"
fi
# 4. every method at its primary setting, all queries
pids=(); for s in musique_32k qasper_64k novelhopqa loogle probe_v1 probe_p1b; do
  "${PYTHON}" "${S1}" apply --state "$s" > "${LOG_DIR}/03_apply_${s}.log" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done; grep -h "^\[S1" "${LOG_DIR}"/03_apply_*.log
# 5. numbers, table rows, report file
"${PYTHON}" "${S1}" report > "${LOG_DIR}/04_report.log" 2>&1; grep -v -i warn "${LOG_DIR}/04_report.log" | head -20
"${PYTHON}" -m v2.manifest "${V2_CACHE}/runs/S1" "bash experiments/v2_steps/S1/run_all.sh"
"${PYTHON}" -m v2.report_md
