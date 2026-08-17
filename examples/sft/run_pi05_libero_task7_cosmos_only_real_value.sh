#!/usr/bin/env bash
set -euo pipefail

# Train the additional Cosmos-only arm whose scalar value is real during both
# training and evaluation. The fixed-value arm reuses the already-complete
# task7_cosmos_only checkpoint from the original four-arm matrix.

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
export RLINF_TASK7_VALUE_MATCHED_ROOT="${RLINF_TASK7_VALUE_MATCHED_ROOT:-${repo_path}/results/pi05_libero_task7_cosmos_value_matched_openpi_io_v2}"

python_bin="${RLINF_PYTHON_BIN:-${repo_path}/.venv/bin/python}"
checkpoint="${RLINF_TASK7_VALUE_MATCHED_ROOT}/task7_cosmos_only_real_value/checkpoints/global_step_2000/actor/model_state_dict/full_weights.pt"

if [[ ! -x "${python_bin}" ]]; then
  echo "Missing Python interpreter: ${python_bin}" >&2
  exit 1
fi
if [[ ! -s "${OPENPI_DATA_HOME}/big_vision/paligemma_tokenizer.model" ]]; then
  echo "Missing OpenPI tokenizer under ${OPENPI_DATA_HOME}." >&2
  exit 1
fi
if [[ -s "${checkpoint}" ]]; then
  echo "[task7-value-matched] skip existing real/real checkpoint: ${checkpoint}"
  exit 0
fi

"${python_bin}" examples/sft/train_pi05_libero_task7_cosmos_recap.py \
  --config-name pi05_libero_task7_cosmos_only_real_value
