#!/usr/bin/env bash

# Evaluate E0-E5 on all ten LIBERO tasks. E4/E5 are controls implemented by
# online intervention on the E3 checkpoint; they are never trained.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_path="${REPO_PATH:-$(cd "${script_dir}/.." && pwd)}"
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
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export ROBOT_PLATFORM="${ROBOT_PLATFORM:-LIBERO}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export RLINF_WORLD_PILOT_EVAL_ROOT="${RLINF_WORLD_PILOT_EVAL_ROOT:-${repo_path}/results/pi05_world_pilot_libero10_v1_eval}"
export RLINF_WORLD_PILOT_TRAIN_SEED="${RLINF_WORLD_PILOT_TRAIN_SEED:-42}"
export RLINF_WORLD_PILOT_TRAIN_STEP="${RLINF_WORLD_PILOT_TRAIN_STEP:-18115}"

if [[ ! -s "${OPENPI_DATA_HOME}/big_vision/paligemma_tokenizer.model" ]]; then
  echo "Missing OpenPI tokenizer under ${OPENPI_DATA_HOME}." >&2
  exit 1
fi

arms_csv="${RLINF_WORLD_PILOT_EVAL_ARMS:-e0,e1,e2,e3,e4,e5}"
seeds_csv="${RLINF_WORLD_PILOT_EVAL_SEEDS:-195,196,197,198}"
train_root="${RLINF_WORLD_PILOT_TRAIN_ROOT:-${repo_path}/results/pi05_world_pilot_libero10_v1}"
base_model_path="${PI05_FEWSHOT_CHECKPOINT_DIR:-${repo_path}/model/Pi05_few_shot_libero/global_step_6000}"
dry_run=0
for arg in "$@"; do
  case "${arg}" in
    --dry-run) dry_run=1 ;;
    --all-arms) arms_csv="e0,e1,e2,e3,e4,e5" ;;
    *) echo "Usage: $0 [--dry-run] [--all-arms]" >&2; exit 2 ;;
  esac
done

IFS=',' read -r -a arms <<< "${arms_csv}"
IFS=',' read -r -a seeds <<< "${seeds_csv}"

resolve_training_checkpoint() {
  local root="$1"
  local experiment="$2"
  local seed_dir="${root}/${experiment}/seed_${RLINF_WORLD_PILOT_TRAIN_SEED}"
  local direct="${seed_dir}/checkpoints/global_step_${RLINF_WORLD_PILOT_TRAIN_STEP}/actor/model_state_dict/full_weights.pt"
  if [[ -s "${direct}" ]]; then
    printf '%s\n' "${direct}"
    return 0
  fi
  local candidate
  for candidate in "${seed_dir}"/*/checkpoints/global_step_${RLINF_WORLD_PILOT_TRAIN_STEP}/actor/model_state_dict/full_weights.pt; do
    if [[ -s "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

mkdir -p "${RLINF_WORLD_PILOT_EVAL_ROOT}"
for arm in "${arms[@]}"; do
  case "${arm}" in e0|e1|e2|e3|e4|e5) ;; *) echo "Unknown arm: ${arm}" >&2; exit 2 ;; esac
done
for seed in "${seeds[@]}"; do
  if [[ ! "${seed}" =~ ^[0-9]+$ ]]; then
    echo "Invalid evaluation seed: ${seed}" >&2
    exit 2
  fi
  for arm in "${arms[@]}"; do
    if [[ -n "${RLINF_WORLD_PILOT_CHECKPOINT:-}" ]]; then
      checkpoint="${RLINF_WORLD_PILOT_CHECKPOINT}"
    else
      case "${arm}" in
        e0) checkpoint="$(resolve_training_checkpoint "${train_root}" baseline)" || checkpoint="" ;;
        e1) checkpoint="$(resolve_training_checkpoint "${train_root}" latent_steering)" || checkpoint="" ;;
        e2) checkpoint="$(resolve_training_checkpoint "${train_root}" action_steering)" || checkpoint="" ;;
        e3|e4|e5) checkpoint="$(resolve_training_checkpoint "${train_root}" full)" || checkpoint="" ;;
      esac
    fi
    if [[ ! -s "${checkpoint}" ]]; then
      echo "Missing checkpoint for ${arm}, train seed ${RLINF_WORLD_PILOT_TRAIN_SEED}: ${checkpoint}" >&2
      exit 1
    fi
    config_name="pi05_libero10_world_pilot_${arm}"
    cmd=(
      "${python_bin}" evaluations/eval_pi05_libero10_world_pilot.py
      --config-name "${config_name}"
      "runner.eval_seed=${seed}"
      "runner.ckpt_path=${checkpoint}"
      "rollout.model.model_path=${base_model_path}"
      "experiment.output_root=${RLINF_WORLD_PILOT_EVAL_ROOT}"
    )
    printf 'LIBERO-10 World Pilot eval command: '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if (( ! dry_run )); then
      "${cmd[@]}"
    fi
  done
done
