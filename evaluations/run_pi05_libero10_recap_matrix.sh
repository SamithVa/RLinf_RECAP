#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${script_dir}/../env.sh"

cd "${REPO_PATH}"
export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export MUJOCO_GL="osmesa"
export PYOPENGL_PLATFORM="osmesa"
export RLINF_WORLD_PILOT_EVAL_ENV_ACCELERATORS="0-5"
export RLINF_WORLD_PILOT_EVAL_ROLLOUT_ACCELERATORS="0-5"

train_root="${REPO_PATH}/results/pi05_libero10_recap_matrix_q40_bs32_ep3_from6000_v1"
eval_root="${RLINF_WORLD_PILOT_FULL500_EVAL_ROOT:-${train_root}_eval_full500}"
base_model="${PI05_FEWSHOT_CHECKPOINT_DIR}"
seeds="${RLINF_WORLD_PILOT_EVAL_SEEDS:-195}"
dry_run=0
if [[ "${1:-}" == "--dry-run" ]]; then
  dry_run=1
elif [[ $# -gt 0 ]]; then
  echo "Usage: $0 [--dry-run]" >&2
  exit 2
fi

checkpoint_for_arm() {
  local arm="$1"
  local step="$2"
  local root="${train_root}/${arm}/seed_42"
  find "${root}" -path "*/checkpoints/global_step_${step}/actor/model_state_dict/full_weights.pt" -type f -size +1M -print -quit 2>/dev/null
}

for spec in e0:baseline:2376 e1:latent_steering:2376 e2:action_steering:2376 e3:full:2376 e4:recap:3228; do
  IFS=: read -r config arm step <<< "${spec}"
  checkpoint="$(checkpoint_for_arm "${arm}" "${step}" || true)"
  if [[ -z "${checkpoint}" ]]; then
    echo "Skipping ${config}: final ${arm} checkpoint is not ready."
    continue
  fi
  IFS=, read -r -a eval_seeds <<< "${seeds}"
  for seed in "${eval_seeds[@]}"; do
    result="${eval_root}/${arm}/seed_${seed}/eval_result.json"
    if [[ -s "${result}" ]]; then
      echo "Skipping ${config} seed ${seed}: ${result} already exists."
      continue
    fi
    cmd=(
      "${RLINF_PYTHON_BIN}" evaluations/eval_pi05_libero10_world_pilot.py
      --config-name "pi05_libero10_recap/${config}"
      "experiment.output_root=${eval_root}"
      "runner.eval_seed=${seed}"
      "runner.ckpt_path=${checkpoint}"
      "rollout.model.model_path=${base_model}"
      "rollout.model.openpi_data.norm_stats_path=${base_model}/physical-intelligence/libero/norm_stats.json"
    )
    printf 'LIBERO-10 RECAP eval command: '
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if (( ! dry_run )); then
      "${cmd[@]}"
    fi
  done
done
