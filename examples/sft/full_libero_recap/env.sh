#!/usr/bin/env bash
# Source this before any full-LIBERO RECAP stage. Works from any directory.
export REPO_PATH="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)"
if [[ ! -x "${REPO_PATH}/.venv/bin/activate" ]]; then
  echo "Missing ${REPO_PATH}/.venv. Install the RLinf environment first." >&2
  return 1 2>/dev/null || exit 1
fi
# shellcheck disable=SC1091
source "${REPO_PATH}/.venv/bin/activate"
export PYTHONPATH="${REPO_PATH}${PYTHONPATH:+:${PYTHONPATH}}"
export TOKENIZER_DIR="${REPO_PATH}/.assets/.cache/openpi"
export OPENPI_DATA_HOME="${TOKENIZER_DIR}"
export LIBERO_CONFIG_PATH="${REPO_PATH}/.assets/libero_config"
export ROBOT_PLATFORM=LIBERO
export LIBERO_TYPE=standard
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export TOKENIZERS_PARALLELISM=false
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export HYDRA_FULL_ERROR=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PI05_FEWSHOT_DIR="${PI05_FEWSHOT_DIR:-${REPO_PATH}/checkpoints/Pi05_few_shot_libero_16_steering_zv/global_step_20000}"
export FULL_LIBERO_DATA_ROOT="${FULL_LIBERO_DATA_ROOT:-${REPO_PATH}/datasets/derived/full_libero_recap1000}"
