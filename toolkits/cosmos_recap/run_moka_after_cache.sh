#!/usr/bin/env bash

# Continue the single-task experiment after the resumable Cosmos cache exits.
# The cache is validated before training is started; training then launches the
# three non-baseline arms sequentially and the evaluation watcher starts the
# five-seed sweep as soon as all three final checkpoints exist.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CACHE_SESSION="${CACHE_SESSION:-moka_cache_full}"
TRAIN_SESSION="${TRAIN_SESSION:-moka_single_task_train}"
EVAL_SESSION="${EVAL_SESSION:-moka_eval_watch}"
MAX_STEPS="${MAX_STEPS:-2000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-500}"
OUT_ROOT="${OUT_ROOT:-${REPO_PATH}/results/cosmos_recap_moka_from6000}"
CACHE_DIR="${CACHE_DIR:-${REPO_PATH}/datasets/derived/cosmos_recap/cosmos_lerobot_moka_v1}"
LOG_ROOT="${LOG_ROOT:-${REPO_PATH}/logs/cosmos_recap/moka_single_task_orchestration}"

mkdir -p "${LOG_ROOT}"

echo "Waiting for cache session ${CACHE_SESSION} to finish..."
while tmux has-session -t "${CACHE_SESSION}" 2>/dev/null; do
  sleep 300
done

echo "Cache session ended; validating the complete moka LeRobot cache."
REPO_PATH="${REPO_PATH}" CACHE_DIR="${CACHE_DIR}" \
  "${REPO_PATH}/.venv/bin/python" - <<'PY'
import os
from pathlib import Path

from rlinf.data.cosmos_recap import CosmosLeRobotTrainingDataset

root = Path(os.environ["REPO_PATH"])
dataset = CosmosLeRobotTrainingDataset(
    dataset_dir=root / "datasets/LIBERO_LeRobot_v3/libero_10",
    cache_dir=Path(os.environ["CACHE_DIR"]),
    action_horizon=10,
    task_description="put both moka pots on the stove",
    include_cosmos=True,
    cosmos_value_override=0.5,
    verify_cache=True,
    max_open_files=8,
)
sample = dataset[0]
assert len(dataset.episodes) == 29, len(dataset.episodes)
assert len(dataset) == 11808, len(dataset)
assert tuple(sample["cosmos_future_latent"].shape) == (16, 2, 28, 28)
print(
    f"validated episodes={len(dataset.episodes)} frames={len(dataset)} "
    f"latent_shape={tuple(sample['cosmos_future_latent'].shape)}"
)
dataset.close()
PY

if tmux has-session -t "${TRAIN_SESSION}" 2>/dev/null; then
  echo "Training session ${TRAIN_SESSION} already exists; not starting a duplicate." >&2
else
  echo "Starting three-arm single-task training in ${TRAIN_SESSION}."
  tmux new-session -d -s "${TRAIN_SESSION}" \
    "cd '${REPO_PATH}' && MAX_STEPS='${MAX_STEPS}' SAVE_INTERVAL='${SAVE_INTERVAL}' OUT_ROOT='${OUT_ROOT}' '${SCRIPT_DIR}/run_moka_single_task_ablation.sh' >'${LOG_ROOT}/training.log' 2>&1"
fi

if tmux has-session -t "${EVAL_SESSION}" 2>/dev/null; then
  echo "Evaluation watcher ${EVAL_SESSION} already exists; not starting a duplicate."
else
  echo "Starting evaluation watcher in ${EVAL_SESSION}."
  tmux new-session -d -s "${EVAL_SESSION}" \
    "cd '${REPO_PATH}' && TRAIN_SESSION='${TRAIN_SESSION}' TRAIN_ROOT='${OUT_ROOT}' MAX_STEPS='${MAX_STEPS}' '${SCRIPT_DIR}/run_moka_eval_after_training.sh' >'${LOG_ROOT}/evaluation_watch.log' 2>&1"
fi

echo "Training and evaluation watcher started."
