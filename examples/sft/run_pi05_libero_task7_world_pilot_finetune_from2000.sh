#!/usr/bin/env bash

# Continue task-7 E3 World Pilot fine-tuning from Pi0.5 global_step_2000.
# The run performs 3,000 new optimizer steps and saves at steps 500, 1,000,
# 1,500, 2,000, 2,500, and 3,000.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_path="${REPO_PATH:-$(cd "${script_dir}/../.." && pwd)}"
cd "${repo_path}"

python_bin="${RLINF_PYTHON_BIN:-${repo_path}/.venv/bin/python}"
if [[ ! -x "${python_bin}" ]]; then
  echo "Missing Python interpreter: ${python_bin}" >&2
  exit 1
fi

export REPO_PATH="${repo_path}"
export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${repo_path}/model/openpi-assets/.cache/openpi}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
# Default to the currently idle contiguous GPUs. Override this variable when
# the machine's available GPU set changes.
export RLINF_WORLD_PILOT_TRAIN_ACCELERATORS="${RLINF_WORLD_PILOT_TRAIN_ACCELERATORS:-4-6}"
export RLINF_WORLD_PILOT_CACHE_DIR="${RLINF_WORLD_PILOT_CACHE_DIR:-${repo_path}/datasets/derived/world_pilot/paired_cache_v1/libero_10_task9}"
export RLINF_WORLD_PILOT_FINETUNE_OUTPUT_ROOT="${RLINF_WORLD_PILOT_FINETUNE_OUTPUT_ROOT:-${repo_path}/results/pi05_world_pilot_task7_finetune_from2000}"
export PI05_WORLD_PILOT_START_CHECKPOINT="${PI05_WORLD_PILOT_START_CHECKPOINT:-${repo_path}/model/Pi05_few_shot_libero/global_step_2000}"

tokenizer_path="${OPENPI_DATA_HOME}/big_vision/paligemma_tokenizer.model"
dataset_root="${RLINF_LIBERO_TASK7_DATASET_ROOT:-/private/data/datasets/LIBERO_LeRobot_v3/libero_10}"
if [[ ! -s "${tokenizer_path}" ]]; then
  echo "Missing local OpenPI tokenizer: ${tokenizer_path}" >&2
  exit 1
fi
if [[ ! -d "${dataset_root}" ]]; then
  echo "Missing task-7 LeRobot dataset root: ${dataset_root}" >&2
  exit 1
fi
if [[ ! -d "${RLINF_WORLD_PILOT_CACHE_DIR}" ]]; then
  echo "Missing paired latent/action cache: ${RLINF_WORLD_PILOT_CACHE_DIR}" >&2
  exit 1
fi
if [[ ! -d "${PI05_WORLD_PILOT_START_CHECKPOINT}" ]]; then
  echo "Missing starting checkpoint: ${PI05_WORLD_PILOT_START_CHECKPOINT}" >&2
  exit 1
fi

exec "${python_bin}" examples/sft/train_pi05_libero_world_pilot.py \
  --config-name pi05_libero_task7_world_pilot_finetune_from2000_e3
