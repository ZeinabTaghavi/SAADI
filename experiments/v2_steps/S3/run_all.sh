#!/usr/bin/env bash
# S3: alias-swap queries. Part 1 (GPU 0-3): alias mining with Qwen3.5-27B (skipped if the raw replies exist).
# Parts 2-3 and scoring: CPU only, no LLM at query time, settings from the hashed primary files. Seed 42.
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env.sh"
D="${V2_REPO}/experiments/v2_steps/S3/scripts"; LOG_DIR="${V2_REPO}/experiments/v2_steps/S3/logs"; mkdir -p "${LOG_DIR}"
export V2_WORKERS="${V2_WORKERS:-10}"
[[ -s "${V2_CACHE}/S3/alias_raw.jsonl" ]] || bash "${V2_REPO}/experiments/v2_steps/S3/run_mine.sh"
[[ -s "${V2_CACHE}/S3/alias_raw_pass2.jsonl" ]] || bash "${V2_REPO}/experiments/v2_steps/S3/run_mine.sh" --pass2
"${PYTHON}" "${D}/s3.py" verify 2>&1 | tee "${LOG_DIR}/02_verify.log" | grep "^\[S3"
"${PYTHON}" "${D}/s3.py" build 2>&1 | tee "${LOG_DIR}/03_build.log" | grep "^\[S3"
"${PYTHON}" "${D}/s3.py" run > "${LOG_DIR}/04_run.log" 2>&1
"${PYTHON}" "${D}/s3.py" report > "${LOG_DIR}/05_report.log" 2>&1
"${PYTHON}" -m v2.manifest "${V2_CACHE}/S3" "bash experiments/v2_steps/S3/run_mine.sh && bash experiments/v2_steps/S3/run_mine.sh --pass2"
"${PYTHON}" -m v2.manifest "${V2_CACHE}/runs/S3" "bash experiments/v2_steps/S3/run_all.sh"
"${PYTHON}" -m v2.report_md
