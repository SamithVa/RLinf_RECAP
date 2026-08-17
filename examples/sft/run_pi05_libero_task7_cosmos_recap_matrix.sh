#!/usr/bin/env bash
set -euo pipefail

# One run per StarVLA arm, all initialized from the same 6000-step native
# OpenPI few-shot checkpoint.  Evaluation is intentionally a separate command
# because each trained arm is evaluated on four fixed LIBERO reset seeds.

repo_path="${REPO_PATH:?Set REPO_PATH to the RLinf checkout}"
cd "${repo_path}"

# Keep the matrix entry point self-contained.  OpenPI resolves the Paligemma
# tokenizer through OPENPI_DATA_HOME; the repository's downloaded asset is
# under model/openpi-assets/.cache/openpi (override when using another asset
# root).  Ray workers inherit these variables from the driver.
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
mkdir -p "${RLINF_TASK7_EXPERIMENT_ROOT}"

declare -A arm_configs=(
  [baseline]=pi05_libero_task7_cosmos_recap_baseline
  [cosmos_only]=pi05_libero_task7_cosmos_only
  [recap_only]=pi05_libero_task7_recap_only
  [cosmos_plus_recap]=pi05_libero_task7_cosmos_plus_recap
)

for arm in baseline cosmos_only recap_only cosmos_plus_recap; do
  "${python_bin}" examples/sft/train_pi05_libero_task7_cosmos_recap.py \
    --config-name "${arm_configs[${arm}]}" \
    experiment.arm="${arm}"
done
