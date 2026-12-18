#!/usr/bin/env bash
# S0: baseline and guards. CPU only, no GPU, no LLM call, no rebuild. Seed 42.
# Usage (from anywhere):  bash experiments/v2_steps/S0/run_all.sh
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
S0="${V2_REPO}/experiments/v2_steps/S0/scripts/s0.py"
LOG_DIR="${V2_REPO}/experiments/v2_steps/S0/logs"; mkdir -p "${LOG_DIR}"
export V2_WORKERS="${V2_WORKERS:-10}"
STATES=(musique_32k qasper_64k novelhopqa loogle probe_v1 probe_p1b)

"${PYTHON}" "${S0}" inputs 2>&1 | tee "${LOG_DIR}/01_inputs.log"
"${PYTHON}" "${S0}" splits 2>&1 | tee "${LOG_DIR}/02_splits.log"
pids=()
for s in "${STATES[@]}"; do
  ( "${PYTHON}" "${S0}" extract --state "$s" && "${PYTHON}" "${S0}" v1 --state "$s" && "${PYTHON}" "${S0}" engine --state "$s" ) > "${LOG_DIR}/03_${s}.log" 2>&1 &
  pids+=($!)
done
fail=0; for p in "${pids[@]}"; do wait "$p" || fail=1; done
grep -h "^\[S0" "${LOG_DIR}"/03_*.log || true
if [[ $fail -ne 0 ]]; then echo "S0: a per-state job failed; see ${LOG_DIR}/03_*.log"; exit 1; fi
"${PYTHON}" "${S0}" report 2>&1 | tee "${LOG_DIR}/04_report.log"
# Cache artifacts of this step go into results/v2_steps/MANIFEST.md.
for s in "${STATES[@]}"; do
  "${PYTHON}" -m v2.manifest "${V2_CACHE}/states/${s}" "bash experiments/v2_steps/S0/run_all.sh (extract --state ${s})"
done
"${PYTHON}" -m v2.manifest "${V2_CACHE}/runs/S0" "bash experiments/v2_steps/S0/run_all.sh (v1, engine)"
"${PYTHON}" -m v2.report_md
