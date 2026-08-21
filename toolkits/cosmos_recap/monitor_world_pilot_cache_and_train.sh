#!/usr/bin/env bash

# Poll the task-7 World Pilot paired cache hourly and start the matched SFT
# matrix only after the complete HDF5 audit passes.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_path="${REPO_PATH:-$(cd "${script_dir}/../.." && pwd)}"
cache_dir="${RLINF_WORLD_PILOT_CACHE_DIR:-${repo_path}/datasets/derived/world_pilot/paired_cache_v1/libero_10_task9}"
dataset_dir="${RLINF_LIBERO_TASK7_DATASET_ROOT:-/private/data/datasets/LIBERO_LeRobot_v3/libero_10}"
monitor_dir="${RLINF_WORLD_PILOT_MONITOR_DIR:-${repo_path}/results/pi05_world_pilot_task7_v1/cache_monitor}"
interval_seconds="${RLINF_WORLD_PILOT_MONITOR_INTERVAL_SECONDS:-3600}"
once=0
for arg in "$@"; do
  case "${arg}" in
    --once) once=1 ;;
    *)
      echo "Usage: $0 [--once]" >&2
      exit 2
      ;;
  esac
done

mkdir -p "${monitor_dir}"
exec 9>"${monitor_dir}/monitor.lock"
if ! flock -n 9; then
  echo "$(date --iso-8601=seconds) another cache monitor is already running" >&2
  exit 0
fi

log_path="${monitor_dir}/monitor.log"
audit_path="${monitor_dir}/cache_audit.json"
train_log="${monitor_dir}/training_matrix.log"
started_marker="${monitor_dir}/training_started"

log() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "${log_path}"
}

count_files() {
  local pattern="$1"
  find "${cache_dir}/libero_10/episodes" -maxdepth 1 -type f -name "${pattern}" 2>/dev/null | wc -l
}

check_and_start() {
  if [[ -e "${started_marker}" ]]; then
    log "training marker already exists; monitor is complete"
    return 0
  fi

  local final_count partial_count
  final_count="$(count_files '*.world-pilot.hdf5')"
  partial_count="$(count_files '*.partial.hdf5')"
  log "paired cache progress: final=${final_count}/43 partial=${partial_count}"
  if [[ "${final_count}" -ne 43 ]]; then
    return 1
  fi

  local audit_tmp
  audit_tmp="${monitor_dir}/cache_audit.json.tmp"
  if ! (
    cd "${repo_path}"
    HDF5_USE_FILE_LOCKING=FALSE \
      "${repo_path}/.venv/bin/python" \
      "${repo_path}/toolkits/cosmos_recap/audit_world_pilot_cache.py" \
      --dataset-dir "${dataset_dir}" \
      --cache-dir "${cache_dir}"
  ) >"${audit_tmp}" 2>"${monitor_dir}/cache_audit.stderr"; then
    log "all final files exist but HDF5 audit failed; training will not start"
    return 2
  fi
  mv "${audit_tmp}" "${audit_path}"
  log "paired cache HDF5 audit passed; starting E0-E5 SFT matrix"

  if pgrep -af 'train_pi05_libero_world_pilot.py' >"${monitor_dir}/existing_training.txt"; then
    log "an existing World Pilot training process was found; not starting a duplicate"
    touch "${started_marker}"
    return 0
  fi

  export REPO_PATH="${repo_path}"
  export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
  export RLINF_WORLD_PILOT_ARMS="${RLINF_WORLD_PILOT_ARMS:-e0,e1,e2,e3,e4,e5}"
  export RLINF_WORLD_PILOT_TRAIN_SEEDS="${RLINF_WORLD_PILOT_TRAIN_SEEDS:-42}"
  export RLINF_WORLD_PILOT_CACHE_DIR="${cache_dir}"
  setsid nohup bash "${repo_path}/examples/sft/run_pi05_libero_task7_world_pilot_matrix.sh" \
    --all-arms >"${train_log}" 2>&1 < /dev/null &
  local train_pid=$!
  printf '%s\n' "${train_pid}" >"${started_marker}"
  log "training matrix launched with pid=${train_pid}; log=${train_log}"
  return 0
}

while true; do
  if check_and_start; then
    status=0
  else
    status=$?
  fi
  if [[ "${status}" -ne 1 || "${once}" -eq 1 ]]; then
    exit "${status}"
  fi
  sleep "${interval_seconds}"
done
