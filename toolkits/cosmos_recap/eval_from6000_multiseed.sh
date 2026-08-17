#!/usr/bin/env bash

# Evaluate the untouched global_step_6000 baseline and the three trained arms
# under the same multi-seed LIBERO-10 protocol.  This is intentionally
# separate from the training launcher: Baseline is never retrained here.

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
RESULT_ROOT="${RESULT_ROOT:-${REPO_PATH}/results/cosmos_recap_from6000_eval_multiseed}"
SEEDS="${RLINF_COSMOS_RECAP_EVAL_SEEDS:-196 197 198 199 200}"
GPU_LIST="${RLINF_COSMOS_RECAP_EVAL_GPUS:-0 1 2 3}"

declare -A CONFIG=(
  [baseline]=libero_10_baseline_from6000_cfg_pi05_eval
  [cosmos_only]=libero_10_cosmos_only_from6000_cfg_pi05_eval
  [recap_only]=libero_10_recap_only_from6000_cfg_pi05_eval
  [cosmos_recap]=libero_10_from6000_cfg_pi05_eval
)
declare -A TAG_ORDER=(
  [0]=baseline
  [1]=cosmos_only
  [2]=recap_only
  [3]=cosmos_recap
)

BASELINE_CKPT="${PI05_FEWSHOT_BASELINE_CKPT:-${REPO_PATH}/model/Pi05_few_shot_libero/global_step_6000/actor/model_state_dict/full_weights.pt}"

find_latest_checkpoint() {
  local root="$1"
  find "$root" -type f \
    -path '*/checkpoints/global_step_2000/actor/model_state_dict/full_weights.pt' \
    -print -quit
}

declare -A CHECKPOINT=(
  [baseline]="${BASELINE_CKPT}"
  [cosmos_only]="$(find_latest_checkpoint "${REPO_PATH}/results/cosmos_recap_from6000/cosmos_only" || true)"
  [recap_only]="$(find_latest_checkpoint "${REPO_PATH}/results/cosmos_recap_from6000/recap_only" || true)"
  [cosmos_recap]="$(find_latest_checkpoint "${REPO_PATH}/results/cosmos_recap_from6000/cosmos_recap" || true)"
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

  if [[ -s "${result_path}" && "${FORCE_RERUN:-0}" != 1 ]]; then
    echo "[skip] ${tag} seed=${seed}: ${result_path}"
    return 0
  fi

  echo "[start] ${tag} seed=${seed} gpu=${gpu}"
  env \
    RLINF_COSMOS_RECAP_EVAL_ENV_ACCELERATORS="${gpu}" \
    RLINF_COSMOS_RECAP_EVAL_ROLLOUT_ACCELERATORS="${gpu}" \
    "${EVAL_PYTHON}" "${REPO_PATH}/evaluations/eval_cosmos_recap.py" \
      --config-name "${CONFIG[$tag]}" \
      runner.eval_seed="${seed}" \
      env.eval.seed="${seed}" \
      rollout.online_cosmos.seed="${seed}" \
      runner.logger.log_path="${output_dir}" \
      runner.logger.experiment_name="${tag}_seed_${seed}" \
      runner.ckpt_path="${CHECKPOINT[$tag]}" \
      runner.result_path="${result_path}" \
      >"${output_dir}/console.log" 2>&1

  [[ -s "${result_path}" ]] || {
    echo "Evaluation did not produce ${result_path}" >&2
    return 1
  }
  echo "[done] ${tag} seed=${seed}: ${result_path}"
}

mkdir -p "${RESULT_ROOT}"
echo "Seeds: ${SEEDS}"
echo "GPUs: ${GPU_LIST} (one model/eval process per GPU)"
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
    echo "At least one evaluation failed for seed=${seed}; stop before the next seed." >&2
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
    rows.append({
        "seed": int(result_path.parent.parent.name.removeprefix("seed_")),
        "arm": result_path.parent.name,
        "success_once": metrics.get("success_once"),
        "success_at_end": metrics.get("success_at_end"),
        "num_trajectories": metrics.get("num_trajectories"),
        "wall_seconds": payload.get("wall_seconds"),
        "result_path": str(result_path),
    })
rows.sort(key=lambda row: (row["seed"], tags.index(row["arm"])))
(root / "multiseed_results.json").write_text(json.dumps(rows, indent=2) + "\n")
with (root / "multiseed_results.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["seed", "arm"])
    writer.writeheader()
    writer.writerows(rows)

summary = {tag: {"seeds": [], "mean_success_once": None} for tag in tags}
for tag in tags:
    values = [float(row["success_once"]) for row in rows if row["arm"] == tag and row["success_once"] is not None]
    summary[tag]["seeds"] = [row for row in rows if row["arm"] == tag]
    if values:
        summary[tag]["mean_success_once"] = sum(values) / len(values)
(root / "multiseed_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY

echo "Multi-seed evaluation complete: ${RESULT_ROOT}"
