#!/usr/bin/env bash
# Environment of the SAADI v2 step run (experiments/v2_steps). Sourced by every
# run_all.sh after the four HF lines. Does NOT source scripts/env.sh, because that
# file points HF_HOME at the repository's .cache; everything large stays under
# /mnt/cache/taghavi (plan, "Environment and storage").
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"

V2_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export V2_REPO
export V2_CACHE="${V2_CACHE:-/mnt/cache/taghavi/saadi_v2}"
export V2_RESULTS="${V2_REPO}/results/v2_steps"
export TMPDIR="${V2_CACHE}/tmp"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/mnt/cache/taghavi/uv_cache}"
export PYTHONPATH="${V2_REPO}/src:${V2_REPO}/experiments/v2_steps/common:${V2_REPO}/experiments/probe_bridge${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export V2_SEED=42
export PYTHON="${PYTHON:-${V2_CACHE}/venv/bin/python}"
mkdir -p "${TMPDIR}" "${V2_CACHE}/states" "${V2_CACHE}/runs"
cd "${V2_REPO}"
