#!/usr/bin/env bash

# Train the task-7 PI0.5 World Pilot pilot matrix.
#
# The default run is the required E0-E3 training matrix at seed 42. E4/E5 are
# evaluation-only controls and must not be trained. Set
# RLINF_WORLD_PILOT_TRAIN_SEEDS=42,43,44 for the formal three-seed run and set
# RLINF_WORLD_PILOT_ARMS=e0,e1,e2,e3 to run the complete training matrix. This
# launcher performs only preflight checks; it never selects the old
# Cosmos/RECAP entry point.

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
export RLINF_WORLD_PILOT_EXPERIMENT_ROOT="${RLINF_WORLD_PILOT_EXPERIMENT_ROOT:-${repo_path}/results/pi05_world_pilot_task7_v1}"

if [[ ! -s "${OPENPI_DATA_HOME}/big_vision/paligemma_tokenizer.model" ]]; then
  echo "Missing OpenPI tokenizer under ${OPENPI_DATA_HOME}." >&2
  exit 1
fi

dataset_root="${RLINF_LIBERO_TASK7_DATASET_ROOT:-/private/data/datasets/LIBERO_LeRobot_v3/libero_10}"
checkpoint_root="${PI05_FEWSHOT_CHECKPOINT_DIR:-${repo_path}/model/Pi05_few_shot_libero/global_step_6000}"
if [[ ! -d "${dataset_root}" ]]; then
  echo "Missing task-7 LeRobot dataset root: ${dataset_root}" >&2
  exit 1
fi
if [[ ! -d "${checkpoint_root}" ]]; then
  echo "Missing PI0.5 starting checkpoint: ${checkpoint_root}" >&2
  exit 1
fi

arms_csv="${RLINF_WORLD_PILOT_ARMS:-e0,e1,e2,e3}"
seeds_csv="${RLINF_WORLD_PILOT_TRAIN_SEEDS:-42}"
dry_run=0
for arg in "$@"; do
  case "${arg}" in
    --dry-run) dry_run=1 ;;
    --all-arms) arms_csv="e0,e1,e2,e3" ;;
    *) echo "Usage: $0 [--dry-run] [--all-arms]" >&2; exit 2 ;;
  esac
done

IFS=',' read -r -a arms <<< "${arms_csv}"
IFS=',' read -r -a seeds <<< "${seeds_csv}"
if (( ${#arms[@]} == 0 || ${#seeds[@]} == 0 )); then
  echo "At least one arm and one training seed are required." >&2
  exit 2
fi

for arm in "${arms[@]}"; do
  case "${arm}" in e0|e1|e2|e3) ;; *) echo "${arm} is evaluation-only; train only e0,e1,e2,e3" >&2; exit 2 ;; esac
  if [[ "${arm}" != e0 ]]; then
    paired_cache="${RLINF_WORLD_PILOT_CACHE_DIR:-${repo_path}/datasets/derived/world_pilot/paired_cache_v1/libero_10_task9}"
    if [[ ! -d "${paired_cache}" ]]; then
      echo "${arm} requires paired latent/action cache: ${paired_cache}" >&2
      echo "Generate it with toolkits/cosmos_recap/cache_world_pilot_pairs.py." >&2
      exit 1
    fi
  fi
done

mkdir -p "${RLINF_WORLD_PILOT_EXPERIMENT_ROOT}"
for seed in "${seeds[@]}"; do
  if [[ ! "${seed}" =~ ^[0-9]+$ ]]; then
    echo "Invalid training seed: ${seed}" >&2
    exit 2
  fi
  for arm in "${arms[@]}"; do
    config_name="pi05_libero_task7_world_pilot_${arm}"
    cmd=(
      "${python_bin}" examples/sft/train_pi05_libero_world_pilot.py
      --config-name "${config_name}"
      "experiment.train_seed=${seed}"
      "data.world_pilot.base_seed=${seed}"
    )
    printf 'World Pilot command: '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if (( ! dry_run )); then
      "${cmd[@]}"
    fi
  done
done
