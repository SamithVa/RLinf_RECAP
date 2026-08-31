#!/usr/bin/env bash

# Cache frozen-Cosmos future latents and values for the 379 expert LIBERO-10
# LeRobot episodes. This cache is intentionally separate from rollout caches.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_PATH}"

DATASET="${DATASET:-${REPO_PATH}/datasets/nvidia--LIBERO_LeRobot_v3/libero_10}"
CACHE_ROOT="${CACHE_ROOT:-${REPO_PATH}/datasets/derived/cosmos_recap/pi05_libero10_expert_future_latent_value_chunk16_v1}"
POLICY_DIR="${POLICY_DIR:-/home/data/world_model_data/models/models--nvidia--Cosmos-Policy-LIBERO-Predict2-2B/snapshots/cb689ec0e3347c13667d70a78a3447388f5c3bb8}"
BASE_MODEL_DIR="${BASE_MODEL_DIR:-/home/data/world_model_data/models/models--nvidia--Cosmos-Predict2-2B-Video2World/snapshots/f50c09f5d8ab133a90cac3f4886a6471e9ba3f18}"
COSMOS_PYTHON="${COSMOS_PYTHON:-/home/data/wanshan/workspace/vla/starVLA_pi05/cosmos-policy/.venv/bin/python}"
GPU_IDS="${GPU_IDS:-0,1,2,3,4,5,6}"
BATCH_SIZE="${BATCH_SIZE:-1}"
SEED="${SEED:-42}"
DENOISING_STEPS="${DENOISING_STEPS:-5}"
LOG_ROOT="${LOG_ROOT:-${REPO_PATH}/logs/cosmos_recap/pi05_libero10_expert_future_latent_value_chunk16_v1}"
DRY_RUN="${DRY_RUN:-0}"

IFS=',' read -r -a gpu_ids <<<"${GPU_IDS}"
NUM_GPUS="${#gpu_ids[@]}"
if ((NUM_GPUS < 1)); then
  echo "GPU_IDS must contain at least one GPU index." >&2
  exit 2
fi
for required in \
  "${DATASET}/meta/info.json" \
  "${POLICY_DIR}" \
  "${BASE_MODEL_DIR}" \
  "${REPO_PATH}/.venv/bin/python" \
  "${COSMOS_PYTHON}"; do
  if [[ ! -e "${required}" ]]; then
    echo "Missing required path: ${required}" >&2
    exit 2
  fi
done

DATASET="${DATASET}" "${REPO_PATH}/.venv/bin/python" - <<'PY'
import os
from pathlib import Path

from rlinf.data.cosmos_recap import (
    lerobot_v3_fingerprint,
    read_lerobot_v3_episodes,
)

dataset = Path(os.environ["DATASET"]).resolve()
episodes = read_lerobot_v3_episodes(dataset)
frames = sum(episode.length for episode in episodes)
if (len(episodes), frames) != (379, 101469):
    raise SystemExit(
        "Unexpected expert LIBERO-10 dataset identity: "
        f"episodes={len(episodes)}, frames={frames}"
    )
print(
    f"Validated expert dataset: episodes={len(episodes)}, frames={frames}, "
    f"fingerprint={lerobot_v3_fingerprint(dataset)}"
)
PY

mkdir -p "${CACHE_ROOT}" "${LOG_ROOT}"
exec 9>"${CACHE_ROOT}/launcher.lock"
if ! flock -n 9; then
  echo "Another cache launcher holds ${CACHE_ROOT}/launcher.lock." >&2
  exit 0
fi
if pgrep -af "${SCRIPT_DIR}/cache_cosmos_lerobot.py" | grep -F -- "--output-dir ${CACHE_ROOT}" >/dev/null; then
  echo "Cache workers are already active for ${CACHE_ROOT}; not launching duplicates." >&2
  exit 0
fi

echo "Expert LIBERO-10 dataset: ${DATASET}"
echo "Cache root: ${CACHE_ROOT}"
echo "Future chunk: 16; GPUs: ${GPU_IDS}; shards: ${NUM_GPUS}; batch/GPU: ${BATCH_SIZE}"

pids=()
for ((shard = 0; shard < NUM_GPUS; shard++)); do
  gpu_id="${gpu_ids[shard]}"
  log_file="${LOG_ROOT}/shard-${shard}-of-${NUM_GPUS}.log"
  manifest="${CACHE_ROOT}/manifest-shard-$(printf '%05d' "${shard}")-of-$(printf '%05d' "${NUM_GPUS}").json"
  worker_args=(
    --dataset "${DATASET}"
    --output-dir "${CACHE_ROOT}"
    --policy-dir "${POLICY_DIR}"
    --base-model-dir "${BASE_MODEL_DIR}"
    --cosmos-python "${COSMOS_PYTHON}"
    --num-shards "${NUM_GPUS}"
    --shard-index "${shard}"
    --gpu-rank "${shard}"
    --batch-size "${BATCH_SIZE}"
    --seed "${SEED}"
    --num-denoising-steps "${DENOISING_STEPS}"
    --direct-subprocess
    --reverse-openpi-horizontal-flip
    --continue-on-error
    --manifest "${manifest}"
  )
  if [[ "${DRY_RUN}" == "1" ]]; then
    worker_args+=(--dry-run)
  fi
  echo "Starting shard=${shard} gpu=${gpu_id} log=${log_file}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" \
    PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}" \
    "${REPO_PATH}/.venv/bin/python" \
      "${SCRIPT_DIR}/cache_cosmos_lerobot.py" \
      "${worker_args[@]}" >"${log_file}" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

if ((status != 0)); then
  echo "At least one cache shard failed; inspect ${LOG_ROOT}." >&2
  exit "${status}"
fi
echo "All expert LIBERO-10 cache shards completed."
