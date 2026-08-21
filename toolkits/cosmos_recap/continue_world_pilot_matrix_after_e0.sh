#!/usr/bin/env bash

# Continue the task-7 World Pilot matrix after an already-running E0 arm.
# E0 is intentionally not restarted: all arms use the same global_step_6000
# initialization, and only one seven-GPU arm may occupy the Ray cluster.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_path="${REPO_PATH:-$(cd "${script_dir}/../.." && pwd)}"
e0_pid="${RLINF_WORLD_PILOT_E0_PID:-2587399}"
output_root="${RLINF_WORLD_PILOT_EXPERIMENT_ROOT:-${repo_path}/results/pi05_world_pilot_task7_v1}"
monitor_dir="${RLINF_WORLD_PILOT_MONITOR_DIR:-${output_root}/cache_monitor}"
poll_seconds="${RLINF_WORLD_PILOT_MATRIX_POLL_SECONDS:-3600}"
marker="${monitor_dir}/remaining_matrix_started"
log_path="${monitor_dir}/remaining_matrix.log"
checkpoint="${output_root}/baseline/seed_42/pi05_world_pilot_task7_baseline_seed_42/checkpoints/global_step_2050/actor/model_state_dict/full_weights.pt"

mkdir -p "${monitor_dir}"
exec 8>"${monitor_dir}/remaining_matrix.lock"
if ! flock -n 8; then
  exit 0
fi

log() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "${log_path}"
}

if [[ -e "${marker}" ]]; then
  log "remaining E1-E5 matrix was already started"
  exit 0
fi

while kill -0 "${e0_pid}" 2>/dev/null; do
  log "waiting for E0 driver pid=${e0_pid} to finish"
  sleep "${poll_seconds}"
done

if [[ ! -s "${checkpoint}" ]]; then
  log "E0 driver exited without the expected checkpoint: ${checkpoint}"
  exit 1
fi

if pgrep -af 'train_pi05_libero_world_pilot.py' >"${monitor_dir}/remaining_existing_training.txt"; then
  log "another World Pilot training process is still active; not starting E1-E5"
  exit 1
fi

export REPO_PATH="${repo_path}"
export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
export RLINF_WORLD_PILOT_ARMS="e1,e2,e3"
export RLINF_WORLD_PILOT_TRAIN_SEEDS="${RLINF_WORLD_PILOT_TRAIN_SEEDS:-42}"
export RLINF_WORLD_PILOT_CACHE_DIR="${RLINF_WORLD_PILOT_CACHE_DIR:-${repo_path}/datasets/derived/world_pilot/paired_cache_v1/libero_10_task9}"

setsid nohup bash "${repo_path}/examples/sft/run_pi05_libero_task7_world_pilot_matrix.sh" \
  >"${monitor_dir}/remaining_matrix_launcher.log" 2>&1 < /dev/null &
matrix_pid=$!
printf '%s\n' "${matrix_pid}" >"${marker}"
log "launched E1-E5 matrix pid=${matrix_pid}"
