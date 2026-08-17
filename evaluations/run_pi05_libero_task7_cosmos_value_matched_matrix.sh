#!/usr/bin/env bash
set -euo pipefail

# Two Cosmos-only value contracts x four fixed policy/Cosmos seeds.
# The environment seed remains zero, so all runs use the same 50 task-7 reset
# states as the original four-arm matrix.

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
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES:-1}"
export RLINF_TASK7_EVAL_ENV_ACCELERATORS="${RLINF_TASK7_EVAL_ENV_ACCELERATORS:-6}"
export RLINF_TASK7_EVAL_ROLLOUT_ACCELERATORS="${RLINF_TASK7_EVAL_ROLLOUT_ACCELERATORS:-0-4}"
export RLINF_TASK7_VALUE_MATCHED_ROOT="${RLINF_TASK7_VALUE_MATCHED_ROOT:-${repo_path}/results/pi05_libero_task7_cosmos_value_matched_openpi_io_v2}"

python_bin="${RLINF_PYTHON_BIN:-${repo_path}/.venv/bin/python}"
if [[ ! -x "${python_bin}" ]]; then
  echo "Missing Python interpreter: ${python_bin}" >&2
  exit 1
fi
if [[ ! -s "${OPENPI_DATA_HOME}/big_vision/paligemma_tokenizer.model" ]]; then
  echo "Missing OpenPI tokenizer under ${OPENPI_DATA_HOME}." >&2
  exit 1
fi

declare -A arm_configs=(
  [cosmos_only_fixed_value]=pi05_task7_cosmos_only_fixed_value
  [cosmos_only_real_value]=pi05_task7_cosmos_only_real_value
)

declare -A arm_checkpoints=(
  [cosmos_only_fixed_value]="${repo_path}/results/pi05_libero_task7_cosmos_recap_openpi_io_v2/task7_cosmos_only/checkpoints/global_step_2000/actor/model_state_dict/full_weights.pt"
  [cosmos_only_real_value]="${RLINF_TASK7_VALUE_MATCHED_ROOT}/task7_cosmos_only_real_value/checkpoints/global_step_2000/actor/model_state_dict/full_weights.pt"
)

for arm in cosmos_only_fixed_value cosmos_only_real_value; do
  checkpoint="${arm_checkpoints[${arm}]}"
  if [[ ! -s "${checkpoint}" ]]; then
    echo "Missing trained checkpoint for ${arm}: ${checkpoint}" >&2
    exit 1
  fi
  export PI05_TASK7_CHECKPOINT="${checkpoint}"
  for seed in 195 196 197 198; do
    result_path="${RLINF_TASK7_VALUE_MATCHED_ROOT}/${arm}/seed_${seed}/eval_result.json"
    if [[ -s "${result_path}" ]] && grep -q '"status": "passed"' "${result_path}"; then
      echo "[task7-value-matched] skip existing passed result: ${arm} seed=${seed}"
      continue
    fi
    "${python_bin}" evaluations/eval_pi05_libero_task7_cosmos_recap.py \
      --config-name "${arm_configs[${arm}]}" \
      runner.eval_seed="${seed}"
  done
done
