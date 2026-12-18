#!/usr/bin/env bash
# S2: one hop through the memory at query time, on v1 and on S1, with RM3 controls. CPU only, no LLM, no rebuild. Seed 42.
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
D="${V2_REPO}/experiments/v2_steps/S2/scripts"; LOG_DIR="${V2_REPO}/experiments/v2_steps/S2/logs"; mkdir -p "${LOG_DIR}"
export V2_WORKERS="${V2_WORKERS:-10}"
pids=(); for s in musique_32k qasper_64k novelhopqa loogle; do "${PYTHON}" "${D}/s2.py" grid --state "$s" > "${LOG_DIR}/01_grid_${s}.log" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
"${PYTHON}" "${D}/s2.py" select 2>&1 | tee "${LOG_DIR}/02_select.log" | grep "^\[S2"
if [[ -n "$(git status --porcelain results/v2_steps/S2/primary_S2.json results/v2_steps/S2/primary_S2.json.sha256)" ]]; then
  git add results/v2_steps/S2/primary_S2.json results/v2_steps/S2/primary_S2.json.sha256
  git commit -q -m "S2: primary_S2.json written and hashed on dev before any test number" && git push -q || echo "WARNING: push failed"
fi
pids=(); for s in musique_32k qasper_64k novelhopqa loogle probe_v1 probe_p1b; do "${PYTHON}" "${D}/s2.py" apply --state "$s" > "${LOG_DIR}/03_apply_${s}.log" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
"${PYTHON}" "${D}/s2.py" report > "${LOG_DIR}/04_report.log" 2>&1
"${PYTHON}" -m v2.manifest "${V2_CACHE}/runs/S2" "bash experiments/v2_steps/S2/run_all.sh"
"${PYTHON}" -m v2.report_md
