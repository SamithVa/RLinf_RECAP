#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TRAIN_SESSION="${TRAIN_SESSION:-moka_single_task_train}"
TRAIN_ROOT="${TRAIN_ROOT:-${REPO_PATH}/results/cosmos_recap_moka_from6000}"
MAX_STEPS="${MAX_STEPS:-2000}"

complete_checkpoint() {
  local arm="$1"
  find "${TRAIN_ROOT}/${arm}" -type f \
    -path "*/checkpoints/global_step_${MAX_STEPS}/actor/model_state_dict/full_weights.pt" \
    -print -quit | grep -q .
}

while :; do
  complete=1
  for arm in cosmos_only recap_only cosmos_recap; do
    if ! complete_checkpoint "${arm}"; then
      complete=0
      break
    fi
  done
  if (( complete )); then
    echo "All three moka checkpoints are complete; starting five-seed evaluation."
    exec env TRAIN_ROOT="${TRAIN_ROOT}" bash "${SCRIPT_DIR}/eval_moka_multiseed.sh"
  fi
  if ! tmux has-session -t "${TRAIN_SESSION}" 2>/dev/null; then
    echo "Training session ${TRAIN_SESSION} ended before all checkpoints were complete." >&2
    exit 1
  fi
  sleep 60
done
