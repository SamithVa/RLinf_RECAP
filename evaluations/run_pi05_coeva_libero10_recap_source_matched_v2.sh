#!/usr/bin/env bash

# Evaluate matched self-rollout and Cosmos-rollout RECAP checkpoints.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_path="$(dirname "${script_dir}")"
python_bin="${RLINF_PYTHON_BIN:-${repo_path}/.venv/bin/python}"
result_root="${RLINF_RECAP_SOURCE_EVAL_ROOT:-${repo_path}/results/pi05_coeva_libero10_recap_source_matched_v2_eval}"
seeds_csv="${RLINF_RECAP_EVAL_SEEDS:-195,196,197,198}"
arms_csv="${RLINF_RECAP_EVAL_ARMS:-self,cosmos}"

export REPO_PATH="${repo_path}"
export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export RLINF_RECAP_EVAL_ACCELERATORS="${RLINF_RECAP_EVAL_ACCELERATORS:-0-3}"

IFS=',' read -r -a seeds <<<"${seeds_csv}"
IFS=',' read -r -a arms <<<"${arms_csv}"

is_complete() {
  local result_path="$1"
  local require_cosmos="$2"
  "${python_bin}" - "${result_path}" "${require_cosmos}" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(1)
try:
    result = json.loads(path.read_text())
    metrics = result["metrics"]
    valid = result.get("status") == "passed"
    valid &= int(metrics.get("num_trajectories", -1)) == 500
    valid &= all(
        int(metrics.get(f"task_{task_id:02d}/num_trajectories", -1)) == 50
        for task_id in range(10)
    )
    if sys.argv[2] == "1":
        valid &= int(result.get("world_pilot", {}).get("query_samples", 0)) > 0
except (KeyError, TypeError, ValueError, json.JSONDecodeError):
    valid = False
raise SystemExit(0 if valid else 1)
PY
}

run_one() {
  local arm="$1"
  local seed="$2"
  local config="$3"
  local output_dir="${result_root}/${arm}/seed_${seed}"
  local result_path="${output_dir}/eval_result.json"
  local log_path="${output_dir}/run.log"
  if is_complete "${result_path}" 1; then
    echo "[skip] ${arm} seed=${seed}: validated ${result_path}"
    return
  fi
  mkdir -p "${output_dir}"
  echo "[start] ${arm} seed=${seed} $(date --iso-8601=seconds)"
  timeout --signal=TERM --kill-after=60 \
    "${RLINF_RECAP_EVAL_TIMEOUT_SECONDS:-7200}" \
    "${python_bin}" evaluations/eval_pi05_libero10_world_pilot.py \
      --config-name "${config}" \
      "runner.eval_seed=${seed}" \
      "rollout.online_world_pilot.seed=${seed}" \
      "experiment.output_root=${output_dir}" \
      "rollout.group_name=Pi05CoEvaSourceRollout_${arm}_${seed}" \
      "env.group_name=Pi05CoEvaSourceEnv_${arm}_${seed}" \
      2>&1 | tee "${log_path}"
  is_complete "${result_path}" 1 || {
    echo "[error] invalid result: ${result_path}" >&2
    exit 1
  }
  echo "[done] ${arm} seed=${seed} $(date --iso-8601=seconds)"
}

cd "${repo_path}"
for seed in "${seeds[@]}"; do
  [[ "${seed}" =~ ^[0-9]+$ ]] || {
    echo "Invalid evaluation seed: ${seed}" >&2
    exit 2
  }
  for arm in "${arms[@]}"; do
    case "${arm}" in
      self)
        config="${RLINF_RECAP_EVAL_SELF_CONFIG:-pi05_coeva_libero10_recap_source_matched_self}"
        ;;
      cosmos)
        config="${RLINF_RECAP_EVAL_COSMOS_CONFIG:-pi05_coeva_libero10_recap_source_matched_cosmos}"
        ;;
      *)
        echo "Invalid evaluation arm: ${arm}" >&2
        exit 2
        ;;
    esac
    run_one "${arm}" "${seed}" "${config}"
  done
done

"${python_bin}" - "${result_root}" "${seeds_csv}" "${arms_csv}" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
seeds = [int(seed) for seed in sys.argv[2].split(",")]
arms = sys.argv[3].split(",")
rows = []
for seed in seeds:
    for arm in arms:
        result = json.loads((root / arm / f"seed_{seed}" / "eval_result.json").read_text())
        metrics = result["metrics"]
        row = {
            "arm": arm,
            "seed": seed,
            "success_once": float(metrics["success_once"]),
            "num_trajectories": int(metrics["num_trajectories"]),
        }
        for task_id in range(10):
            row[f"task_{task_id:02d}"] = float(
                metrics[f"task_{task_id:02d}/success_once"]
            )
        rows.append(row)

(root / "multiseed_results.json").write_text(json.dumps(rows, indent=2) + "\n")
with (root / "multiseed_results.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary = {}
for arm in arms:
    arm_rows = [row for row in rows if row["arm"] == arm]
    rates = [row["success_once"] for row in arm_rows]
    summary[arm] = {
        "num_seeds": len(rates),
        "mean_success_once": statistics.fmean(rates),
        "std_success_once": statistics.stdev(rates) if len(rates) > 1 else 0.0,
        "per_task_mean": {
            f"task_{task_id:02d}": statistics.fmean(
                row[f"task_{task_id:02d}"] for row in arm_rows
            )
            for task_id in range(10)
        },
    }
if set(arms) == {"self", "cosmos"}:
    paired = []
    for seed in seeds:
        self_rate = next(
            row["success_once"] for row in rows
            if row["arm"] == "self" and row["seed"] == seed
        )
        cosmos_rate = next(
            row["success_once"] for row in rows
            if row["arm"] == "cosmos" and row["seed"] == seed
        )
        paired.append({"seed": seed, "self_minus_cosmos": self_rate - cosmos_rate})
    summary["paired_deltas"] = paired
    summary["mean_self_minus_cosmos"] = statistics.fmean(
        item["self_minus_cosmos"] for item in paired
    )
(root / "multiseed_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY

echo "Matched source evaluation complete: ${result_root}"
