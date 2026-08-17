#!/usr/bin/env bash

# Run the four opt-in PI0.5 ablations from the completed global_step_6000
# LIBERO few-shot checkpoint.  This launcher does not modify RLinf defaults.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export REPO_PATH
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${REPO_PATH}/model/openpi-assets/.cache/openpi}"
export PI05_FEWSHOT_BASELINE_DIR="${PI05_FEWSHOT_BASELINE_DIR:-${REPO_PATH}/model/Pi05_few_shot_libero/global_step_6000}"

# The container's /dev/shm is small.  NCCL still needs a small bootstrap
# segment, so callers should remove stale /dev/shm/nccl-* files after a failed
# run; successful runs release them automatically.
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"

OUT_ROOT="${OUT_ROOT:-${REPO_PATH}/results/cosmos_recap_from6000}"
MAX_STEPS="${MAX_STEPS:-2000}"
SAVE_INTERVAL="${SAVE_INTERVAL:-500}"
RUNNER="${REPO_PATH}/examples/offline_rl/policy_optimization/cfg_rl/run_cfg_rl.sh"

if [[ ! -f "${PI05_FEWSHOT_BASELINE_DIR}/actor/model_state_dict/full_weights.pt" ]]; then
  echo "Missing baseline checkpoint: ${PI05_FEWSHOT_BASELINE_DIR}" >&2
  exit 2
fi

run_arm() {
  local arm="$1"
  local config="$2"
  local out_dir="${OUT_ROOT}/${arm}"

  mkdir -p "${out_dir}"
  echo "===== START ${arm} (${config}) ====="
  bash "${RUNNER}" "${config}" \
    "runner.max_steps=${MAX_STEPS}" \
    "runner.save_interval=${SAVE_INTERVAL}" \
    "runner.logger.log_path=${out_dir}"

  local checkpoint
  checkpoint="$(find "${out_dir}" -type f \
    -path "*/checkpoints/global_step_${MAX_STEPS}/actor/model_state_dict/full_weights.pt" \
    -print -quit)"
  if [[ -z "${checkpoint}" ]]; then
    echo "${arm} did not produce global_step_${MAX_STEPS}; stop before the next arm" >&2
    return 1
  fi
  echo "===== DONE ${arm}: ${checkpoint} ====="
}

# Baseline is the untouched global_step_6000 checkpoint.  It is an evaluation
# arm only and must not be optimized again.
echo "===== BASELINE (no training): ${PI05_FEWSHOT_BASELINE_DIR} ====="
run_arm cosmos_only cosmos_recap_cosmos_only_from6000_openpi
run_arm recap_only cosmos_recap_recap_only_from6000_openpi
run_arm cosmos_recap cosmos_recap_from6000_openpi

echo "All four global_step_${MAX_STEPS} ablations completed under ${OUT_ROOT}."
