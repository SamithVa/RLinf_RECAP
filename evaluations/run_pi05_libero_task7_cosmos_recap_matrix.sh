#!/usr/bin/env bash
set -euo pipefail

# Four trained arms x four fixed LIBERO seeds = 16 formal evaluations.
# PI05_TASK7_CHECKPOINT_<ARM> may point at each arm's global_step_2000
# full_weights.pt.  The baseline defaults to the original global_step_6000
# checkpoint so the matrix can be smoke-tested before training.

repo_path="${REPO_PATH:?Set REPO_PATH to the RLinf checkout}"
cd "${repo_path}"

export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${repo_path}/model/openpi-assets/.cache/openpi}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export RLINF_TASK7_EXPERIMENT_ROOT="${RLINF_TASK7_EXPERIMENT_ROOT:-${repo_path}/results/pi05_libero_task7_cosmos_recap_openpi_io_v2}"

python_bin="${RLINF_PYTHON_BIN:-${repo_path}/.venv/bin/python}"
if [[ ! -x "${python_bin}" ]]; then
  echo "Missing Python interpreter: ${python_bin}" >&2
  exit 1
fi
if [[ ! -s "${OPENPI_DATA_HOME}/big_vision/paligemma_tokenizer.model" ]]; then
  echo "Missing OpenPI tokenizer under ${OPENPI_DATA_HOME}." >&2
  exit 1
fi
default_checkpoint="${PI05_TASK7_CHECKPOINT:-}"

declare -A arm_configs=(
  [baseline]=pi05_task7_cosmos_recap_baseline
  [cosmos_only]=pi05_task7_cosmos_only
  [recap_only]=pi05_task7_recap_only
  [cosmos_plus_recap]=pi05_task7_cosmos_plus_recap
)

declare -A arm_default_checkpoints=(
  [baseline]="${RLINF_TASK7_EXPERIMENT_ROOT}/task7_baseline/checkpoints/global_step_2000/actor/model_state_dict/full_weights.pt"
  [cosmos_only]="${RLINF_TASK7_EXPERIMENT_ROOT}/task7_cosmos_only/checkpoints/global_step_2000/actor/model_state_dict/full_weights.pt"
  [recap_only]="${RLINF_TASK7_EXPERIMENT_ROOT}/task7_recap_only/checkpoints/global_step_2000/actor/model_state_dict/full_weights.pt"
  [cosmos_plus_recap]="${RLINF_TASK7_EXPERIMENT_ROOT}/task7_cosmos_plus_recap/checkpoints/global_step_2000/actor/model_state_dict/full_weights.pt"
)

for arm in baseline cosmos_only recap_only cosmos_plus_recap; do
  arm_var="PI05_TASK7_CHECKPOINT_${arm^^}"
  checkpoint="${!arm_var:-${default_checkpoint:-${arm_default_checkpoints[${arm}]}}}"
  if [[ ! -s "${checkpoint}" ]]; then
    echo "Missing trained checkpoint for ${arm}: ${checkpoint}" >&2
    exit 1
  fi
  if [[ -n "${checkpoint}" ]]; then
    export PI05_TASK7_CHECKPOINT="${checkpoint}"
  else
    unset PI05_TASK7_CHECKPOINT
  fi
  for seed in 195 196 197 198; do
    result_path="${RLINF_TASK7_EXPERIMENT_ROOT}/${arm}/seed_${seed}/eval_result.json"
    if [[ -s "${result_path}" ]] && grep -q '"status": "passed"' "${result_path}"; then
      echo "[task7-matrix] skip existing passed result: ${arm} seed=${seed}"
      continue
    fi
    "${python_bin}" evaluations/eval_pi05_libero_task7_cosmos_recap.py \
      --config-name "${arm_configs[${arm}]}" \
      runner.eval_seed="${seed}"
  done
done
