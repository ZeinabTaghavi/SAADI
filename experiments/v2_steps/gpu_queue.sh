#!/usr/bin/env bash
# Sequential GPU queue on GPUs 0-3 (started with nohup; survives the agent's session). Each line of
# $V2_CACHE/gpu_queue.txt is a command; done lines move to gpu_queue.done with their exit code.
export HF_HOME="${HF_HOME:-/mnt/cache/taghavi}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-$HF_HOME/transformers}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
Q=/mnt/cache/taghavi/saadi_v2/gpu_queue.txt; D=/mnt/cache/taghavi/saadi_v2/gpu_queue.done
cd /mnt/data/zeinab/SAADI
while true; do
  cmd="$(head -1 "$Q" 2>/dev/null)"
  if [[ -z "$cmd" ]]; then sleep 30; continue; fi
  sed -i '1d' "$Q"
  echo "$(date '+%F %T') START $cmd" >> "$D"
  bash -c "$cmd"; rc=$?
  echo "$(date '+%F %T') END rc=$rc $cmd" >> "$D"
done
