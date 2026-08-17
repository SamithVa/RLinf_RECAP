#!/usr/bin/env bash

# Generate the LeRobot Cosmos cache for the single moka-pot task.
# Each shard is assigned one physical GPU by RLinf placement and can be
# resumed safely.  Do not set CUDA_VISIBLE_DEVICES in the parent process:
# doing so makes every standalone Ray cluster discover the same logical GPU 0
# and causes the seven shard workers to serialize on one device.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_PATH}"

DATASET="${DATASET:-${REPO_PATH}/datasets/LIBERO_LeRobot_v3/libero_10}"
CACHE_ROOT="${CACHE_ROOT:-${REPO_PATH}/datasets/derived/cosmos_recap/cosmos_lerobot_moka_v1}"
COSMOS_PYTHON="${COSMOS_PYTHON:-${REPO_PATH}/.venv/cosmos/bin/python}"
NUM_GPUS="${NUM_GPUS:-7}"
RAY_CPUS_PER_SHARD="${RAY_CPUS_PER_SHARD:-4}"
BATCH_SIZE="${BATCH_SIZE:-1}"
SEED="${SEED:-195}"
DENOISING_STEPS="${DENOISING_STEPS:-5}"
MAX_FRAMES_PER_EPISODE="${MAX_FRAMES_PER_EPISODE:-0}"
LOG_ROOT="${LOG_ROOT:-${REPO_PATH}/logs/cosmos_recap/moka_lerobot_cache}"

if (( NUM_GPUS < 1 )); then
  echo "NUM_GPUS must be positive" >&2
  exit 2
fi
if (( RAY_CPUS_PER_SHARD < 1 )); then
  echo "RAY_CPUS_PER_SHARD must be positive" >&2
  exit 2
fi
if [[ ! -x "${REPO_PATH}/.venv/bin/python" ]]; then
  echo "Missing RLinf interpreter: ${REPO_PATH}/.venv/bin/python" >&2
  exit 2
fi
if [[ ! -x "${COSMOS_PYTHON}" ]]; then
  echo "Missing Cosmos interpreter: ${COSMOS_PYTHON}" >&2
  exit 2
fi

mkdir -p "${CACHE_ROOT}" "${LOG_ROOT}"

mapfile -t EPISODES < <(
  REPO_PATH="${REPO_PATH}" .venv/bin/python - <<'PY'
from pathlib import Path
import os

from rlinf.data.cosmos_recap.contracts import read_lerobot_v3_episodes

root = Path(os.environ["REPO_PATH"]) / "datasets/LIBERO_LeRobot_v3/libero_10"
target = "put both moka pots on the stove"
episodes = [
    episode.episode_index
    for episode in read_lerobot_v3_episodes(root)
    if episode.task_description == target
]
if not episodes:
    raise SystemExit("No LeRobot episodes matched the moka-pot task")
for episode_index in episodes:
    print(episode_index)
PY
)

EPISODE_ARGS=()
for episode_index in "${EPISODES[@]}"; do
  EPISODE_ARGS+=(--episode-index "${episode_index}")
done

echo "Moka LeRobot episodes: ${#EPISODES[@]}"
echo "Cache root: ${CACHE_ROOT}"
echo "Launching ${NUM_GPUS} resumable shards."

pids=()
for (( shard = 0; shard < NUM_GPUS; shard++ )); do
  gpu="${shard}"
  log_file="${LOG_ROOT}/shard-${shard}-of-${NUM_GPUS}.log"
  echo "  shard=${shard} gpu=${gpu} log=${log_file}"
  PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}" \
    RAY_OVERRIDE_RESOURCES="{\"CPU\":${RAY_CPUS_PER_SHARD},\"GPU\":${NUM_GPUS}}" \
    "${REPO_PATH}/.venv/bin/python" \
      "${SCRIPT_DIR}/cache_cosmos_lerobot.py" \
      --dataset "${DATASET}" \
      --output-dir "${CACHE_ROOT}" \
      --policy-dir "${REPO_PATH}/model/Cosmos-Policy-LIBERO-Predict2-2B" \
      --base-model-dir "${REPO_PATH}/model/Cosmos-Predict2-2B-Video2World" \
      --cosmos-python "${COSMOS_PYTHON}" \
      --num-shards "${NUM_GPUS}" \
      --shard-index "${shard}" \
      --gpu-rank "${gpu}" \
      --batch-size "${BATCH_SIZE}" \
      --seed "${SEED}" \
      --num-denoising-steps "${DENOISING_STEPS}" \
      --max-frames-per-episode "${MAX_FRAMES_PER_EPISODE}" \
      --continue-on-error \
      --manifest "${CACHE_ROOT}/manifest-shard-$(printf '%05d' "${shard}")-of-$(printf '%05d' "${NUM_GPUS}").json" \
      "${EPISODE_ARGS[@]}" \
      >"${log_file}" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done

if (( status != 0 )); then
  echo "At least one cache shard failed; inspect ${LOG_ROOT}" >&2
  exit "${status}"
fi

echo "All cache shards completed."
