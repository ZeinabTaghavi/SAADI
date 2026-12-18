#!/usr/bin/env bash
# S1b: query-time variants of S1 (CPU only, no GPU, no LLM call, no rebuild). Seed 42. Needs S0 and S1.
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
D="${V2_REPO}/experiments/v2_steps/S1b/scripts"; LOG_DIR="${V2_REPO}/experiments/v2_steps/S1b/logs"; mkdir -p "${LOG_DIR}"
export V2_WORKERS="${V2_WORKERS:-10}"
"${PYTHON}" "${D}/flips.py" novelhopqa > "${LOG_DIR}/00_flips.log" 2>&1
pids=(); for s in musique_32k qasper_64k novelhopqa loogle; do "${PYTHON}" "${D}/s1b.py" grid --state "$s" > "${LOG_DIR}/01_grid_${s}.log" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
"${PYTHON}" "${D}/s1b.py" select 2>&1 | tee "${LOG_DIR}/02_select.log" | grep "^\[S1b"
if [[ -n "$(git status --porcelain results/v2_steps/S1b/primary_S1b.json results/v2_steps/S1b/primary_S1b.json.sha256)" ]]; then
  git add results/v2_steps/S1b/primary_S1b.json results/v2_steps/S1b/primary_S1b.json.sha256
  git commit -q -m "S1b: primary_S1b.json written and hashed on dev before any test number" && git push -q || echo "WARNING: push failed"
fi
pids=(); for s in musique_32k qasper_64k novelhopqa loogle probe_v1 probe_p1b; do "${PYTHON}" "${D}/s1b.py" apply --state "$s" > "${LOG_DIR}/03_apply_${s}.log" 2>&1 & pids+=($!); done
for p in "${pids[@]}"; do wait "$p"; done
"${PYTHON}" "${D}/s1b.py" report > "${LOG_DIR}/04_report.log" 2>&1
"${PYTHON}" "${D}/learned.py" cv > "${LOG_DIR}/10_learned_cv.log" 2>&1
if [[ -n "$(git status --porcelain results/v2_steps/S1b/primary_learned.json)" ]]; then git add results/v2_steps/S1b/primary_learned.json*; git commit -q -m "S1b: primary_learned.json hashed before test" && git push -q || echo "WARNING: push failed"; fi
for s in musique_32k qasper_64k novelhopqa loogle probe_p1b; do "${PYTHON}" "${D}/learned.py" apply --state "$s" >> "${LOG_DIR}/11_learned_apply.log" 2>&1; done
"${PYTHON}" -m v2.manifest "${V2_CACHE}/runs/S1b" "bash experiments/v2_steps/S1b/run_all.sh"
"${PYTHON}" -m v2.report_md
