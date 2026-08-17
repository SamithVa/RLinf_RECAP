#!/usr/bin/env bash

# Evaluate baseline plus the three single-task trained arms on simulator task 8
# using the StarVLA README protocol: 50 trials and policy seeds 196--200.
# LIBERO's environment seed remains 0, matching the checkpoint's reference
# evaluation; fixed/ordered reset-state IDs make the trial set reproducible.
#
# The four arms run concurrently for each seed against one explicitly shared
# Ray head.  This keeps evaluation parallel without racing Ray auto-start.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export REPO_PATH
export EMBODIED_PATH="${EMBODIED_PATH:-${REPO_PATH}/examples/embodiment}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${REPO_PATH}/model/openpi-assets/.cache/openpi}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export ROBOT_PLATFORM="${ROBOT_PLATFORM:-LIBERO}"

EVAL_PYTHON="${EVAL_PYTHON:-${REPO_PATH}/.venv/bin/python}"
RAY_BIN="${RAY_BIN:-${REPO_PATH}/.venv/bin/ray}"
RESULT_ROOT="${RESULT_ROOT:-${REPO_PATH}/results/cosmos_recap_moka_from6000_eval_multiseed}"
TRAIN_ROOT="${TRAIN_ROOT:-${REPO_PATH}/results/cosmos_recap_moka_from6000}"
SEEDS="${RLINF_MOKA_EVAL_SEEDS:-196 197 198 199 200}"
GPU_LIST="${RLINF_MOKA_EVAL_GPUS:-0 1 2 3}"
FORCE_RERUN="${FORCE_RERUN:-0}"
RAY_PORT="${RLINF_MOKA_RAY_PORT:-37999}"
RAY_DASHBOARD_PORT="${RLINF_MOKA_RAY_DASHBOARD_PORT:-$((RAY_PORT + 100))}"
RAY_CPUS="${RLINF_MOKA_RAY_CPUS:-64}"
RAY_GPUS="${RLINF_MOKA_RAY_GPUS:-7}"
RAY_ADDRESS="127.0.0.1:${RAY_PORT}"
RAY_TEMP_DIR=""
RAY_HEAD_PID=""

declare -A CONFIG=(
  [baseline]=libero_10_moka_baseline_from6000_cfg_pi05_eval
  [cosmos_only]=libero_10_moka_cosmos_only_from6000_cfg_pi05_eval
  [recap_only]=libero_10_moka_recap_only_from6000_cfg_pi05_eval
  [cosmos_recap]=libero_10_moka_cosmos_recap_from6000_cfg_pi05_eval
)
declare -A TAG_ORDER=(
  [0]=baseline
  [1]=cosmos_only
  [2]=recap_only
  [3]=cosmos_recap
)

BASELINE_CKPT="${PI05_FEWSHOT_BASELINE_CKPT:-${REPO_PATH}/model/Pi05_few_shot_libero/global_step_6000/actor/model_state_dict/full_weights.pt}"

start_shared_ray() {
  if [[ ! -x "${RAY_BIN}" ]]; then
    echo "Missing Ray executable: ${RAY_BIN}" >&2
    exit 2
  fi

  # One head is shared by the four concurrent evaluations.  Without this
  # explicit head, simultaneous ray.init(address=auto) calls can each start a
  # separate local Ray instance and RLinf's failure handler cannot identify the
  # correct instance.
  RAY_TEMP_DIR="$(mktemp -d /tmp/rlinf-moka-ray.XXXXXX)"
  setsid "${RAY_BIN}" start \
    --head \
    --node-ip-address=127.0.0.1 \
    --port="${RAY_PORT}" \
    --dashboard-port="${RAY_DASHBOARD_PORT}" \
    --num-cpus="${RAY_CPUS}" \
    --num-gpus="${RAY_GPUS}" \
    --temp-dir="${RAY_TEMP_DIR}" \
    --disable-usage-stats \
    --block \
    >"${RESULT_ROOT}/ray_head.log" 2>&1 &
  RAY_HEAD_PID="$!"

  for _ in $(seq 1 60); do
    if "${EVAL_PYTHON}" - "${RAY_PORT}" <<'PY'
import socket
import sys

port = int(sys.argv[1])
try:
    with socket.create_connection(("127.0.0.1", port), timeout=0.5):
        raise SystemExit(0)
except OSError:
    raise SystemExit(1)
PY
    then
      echo "Shared Ray head is ready at ${RAY_ADDRESS}."
      return 0
    fi
    if ! kill -0 "${RAY_HEAD_PID}" 2>/dev/null; then
      echo "Shared Ray head exited during startup; inspect ${RESULT_ROOT}/ray_head.log" >&2
      return 1
    fi
    sleep 1
  done
  echo "Timed out waiting for shared Ray head ${RAY_ADDRESS}." >&2
  return 1
}

cleanup_shared_ray() {
  local status=$?
  if [[ -n "${RAY_HEAD_PID}" ]]; then
    # setsid gives the head and its Ray children an isolated process group;
    # terminate only that group, never unrelated Ray instances.
    kill -TERM -- "-${RAY_HEAD_PID}" 2>/dev/null || true
    sleep 2
    kill -KILL -- "-${RAY_HEAD_PID}" 2>/dev/null || true
  fi
  if [[ -n "${RAY_TEMP_DIR}" ]]; then
    rmdir "${RAY_TEMP_DIR}" 2>/dev/null || true
  fi
  return "${status}"
}

find_latest_checkpoint() {
  local root="$1"
  find "${root}" -type f \
    -path '*/checkpoints/global_step_2000/actor/model_state_dict/full_weights.pt' \
    -print -quit
}

declare -A CHECKPOINT=(
  [baseline]="${BASELINE_CKPT}"
  [cosmos_only]="$(find_latest_checkpoint "${TRAIN_ROOT}/cosmos_only" || true)"
  [recap_only]="$(find_latest_checkpoint "${TRAIN_ROOT}/recap_only" || true)"
  [cosmos_recap]="$(find_latest_checkpoint "${TRAIN_ROOT}/cosmos_recap" || true)"
)

for tag in baseline cosmos_only recap_only cosmos_recap; do
  if [[ ! -s "${CHECKPOINT[$tag]}" ]]; then
    echo "Missing complete checkpoint for ${tag}: ${CHECKPOINT[$tag]}" >&2
    exit 2
  fi
done

read -r -a SEED_ARRAY <<< "${SEEDS}"
read -r -a GPU_ARRAY <<< "${GPU_LIST}"
if (( ${#SEED_ARRAY[@]} == 0 || ${#GPU_ARRAY[@]} < 4 )); then
  echo "Need at least one seed and four GPU ids." >&2
  exit 2
fi

run_one() {
  local tag="$1"
  local seed="$2"
  local gpu="$3"
  local output_dir="${RESULT_ROOT}/seed_${seed}/${tag}"
  local result_path="${output_dir}/eval_result.json"
  mkdir -p "${output_dir}"

  if [[ -s "${result_path}" && "${FORCE_RERUN}" != 1 ]]; then
    echo "[skip] ${tag} seed=${seed}: ${result_path}"
    return 0
  fi

  echo "[start] ${tag} seed=${seed} gpu=${gpu}"
  env \
    TORCHINDUCTOR_COMPILE_THREADS="${RLINF_MOKA_TORCHINDUCTOR_COMPILE_THREADS:-1}" \
    RAY_ADDRESS="${RAY_ADDRESS}" \
    MOKA_BASELINE_CKPT="${CHECKPOINT[baseline]}" \
    MOKA_COSMOS_ONLY_CKPT="${CHECKPOINT[cosmos_only]}" \
    MOKA_RECAP_ONLY_CKPT="${CHECKPOINT[recap_only]}" \
    MOKA_COSMOS_RECAP_CKPT="${CHECKPOINT[cosmos_recap]}" \
    RLINF_COSMOS_RECAP_EVAL_ENV_ACCELERATORS="${gpu}" \
    RLINF_COSMOS_RECAP_EVAL_ROLLOUT_ACCELERATORS="${gpu}" \
    "${EVAL_PYTHON}" "${REPO_PATH}/evaluations/eval_cosmos_recap.py" \
      --config-path "${REPO_PATH}/evaluations/libero" \
      --config-name "${CONFIG[$tag]}" \
      runner.eval_seed="${seed}" \
      rollout.online_cosmos.seed="${seed}" \
      runner.logger.log_path="${output_dir}" \
      runner.logger.experiment_name="${tag}_seed_${seed}" \
      runner.result_path="${result_path}" \
      >"${output_dir}/console.log" 2>&1

  [[ -s "${result_path}" ]] || {
    echo "Evaluation did not produce ${result_path}" >&2
    return 1
  }
  echo "[done] ${tag} seed=${seed}: ${result_path}"
}

mkdir -p "${RESULT_ROOT}"
start_shared_ray
trap cleanup_shared_ray EXIT INT TERM
echo "Task: put both moka pots on the stove (simulator task id 8)"
echo "Seeds: ${SEEDS}"
echo "GPUs: ${GPU_LIST} (four concurrent evaluations on one shared Ray head)"
echo "Trials: 50"
echo "Results: ${RESULT_ROOT}"

for seed in "${SEED_ARRAY[@]}"; do
  pids=()
  for index in 0 1 2 3; do
    run_one "${TAG_ORDER[$index]}" "${seed}" "${GPU_ARRAY[$index]}" &
    pids+=("$!")
  done
  failed=0
  for pid in "${pids[@]}"; do
    wait "${pid}" || failed=1
  done
  if (( failed )); then
    echo "At least one evaluation failed for seed=${seed}; stop before next seed." >&2
    exit 1
  fi
done

"${EVAL_PYTHON}" - "${RESULT_ROOT}" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
tags = ["baseline", "cosmos_only", "recap_only", "cosmos_recap"]
rows = []
for result_path in sorted(root.glob("seed_*/*/eval_result.json")):
    payload = json.loads(result_path.read_text())
    metrics = payload.get("metrics", {})
    rows.append(
        {
            "seed": int(result_path.parent.parent.name.removeprefix("seed_")),
            "arm": result_path.parent.name,
            "success_once": metrics.get("success_once"),
            "success_at_end": metrics.get("success_at_end"),
            "num_trajectories": metrics.get("num_trajectories"),
            "wall_seconds": payload.get("wall_seconds"),
            "result_path": str(result_path),
        }
    )
rows.sort(key=lambda row: (row["seed"], tags.index(row["arm"])))
(root / "multiseed_results.json").write_text(json.dumps(rows, indent=2) + "\n")
with (root / "multiseed_results.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(
        handle,
        fieldnames=list(rows[0]) if rows else ["seed", "arm"],
    )
    writer.writeheader()
    writer.writerows(rows)

summary = {tag: {"num_seeds": 0, "mean_success_once": None} for tag in tags}
for tag in tags:
    values = [
        float(row["success_once"])
        for row in rows
        if row["arm"] == tag and row["success_once"] is not None
    ]
    summary[tag]["num_seeds"] = len(values)
    if values:
        summary[tag]["mean_success_once"] = sum(values) / len(values)
(root / "multiseed_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY

echo "Moka multi-seed evaluation complete: ${RESULT_ROOT}"
