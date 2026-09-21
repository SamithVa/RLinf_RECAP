#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_path="$(dirname "${script_dir}")"
python_bin="${RLINF_PYTHON_BIN:-${repo_path}/.venv/bin/python}"
result_root="${RLINF_RECAP_MULTISEED_ROOT:-${repo_path}/results/pi05_coeva_libero10_self_recap_multiseed}"
seeds_csv="${RLINF_RECAP_EVAL_SEEDS:-195,196,197,198}"

export REPO_PATH="${repo_path}"
export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export RLINF_RECAP_EVAL_ACCELERATORS="${RLINF_RECAP_EVAL_ACCELERATORS:-0-3}"

IFS=',' read -r -a seeds <<< "${seeds_csv}"
if (( ${#seeds[@]} == 0 )); then
  echo "RLINF_RECAP_EVAL_SEEDS must contain at least one seed." >&2
  exit 2
fi

is_complete() {
  local result_path="$1"
  "${python_bin}" - "${result_path}" <<'PY'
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
    for task_id in range(10):
        valid &= int(metrics.get(f"task_{task_id:02d}/num_trajectories", -1)) == 50
except (KeyError, TypeError, ValueError, json.JSONDecodeError):
    valid = False
raise SystemExit(0 if valid else 1)
PY
}

run_one() {
  local arm="$1"
  local seed="$2"
  local config="$3"
  local timeout_seconds
  local output_dir="${result_root}/${arm}/seed_${seed}"
  local result_path="${output_dir}/eval_result.json"
  local log_path="${output_dir}/run.log"

  if [[ "${arm}" == "exact_recap" ]]; then
    timeout_seconds="${RLINF_RECAP_EVAL_TIMEOUT_SECONDS:-7200}"
  else
    timeout_seconds="${RLINF_BASELINE_EVAL_TIMEOUT_SECONDS:-3600}"
  fi

  if is_complete "${result_path}"; then
    echo "[skip] ${arm} seed=${seed}: validated ${result_path}"
    return
  fi

  mkdir -p "${output_dir}"
  echo "[start] ${arm} seed=${seed} $(date --iso-8601=seconds)"
  if ! timeout --signal=TERM --kill-after=60 "${timeout_seconds}" \
    "${python_bin}" evaluations/eval_pi05_libero10_world_pilot.py \
      --config-name "${config}" \
      "runner.eval_seed=${seed}" \
      "rollout.online_world_pilot.seed=${seed}" \
      "experiment.output_root=${output_dir}" \
      "rollout.group_name=Pi05CoEvaRollout_${arm}_${seed}" \
      "env.group_name=Pi05CoEvaEnv_${arm}_${seed}" \
      2>&1 | tee "${log_path}"; then
    echo "[error] ${arm} seed=${seed} failed or exceeded ${timeout_seconds}s." >&2
    exit 1
  fi

  if ! is_complete "${result_path}"; then
    echo "[error] ${arm} seed=${seed} did not produce a valid result." >&2
    exit 1
  fi
  echo "[done] ${arm} seed=${seed} $(date --iso-8601=seconds)"
}

cd "${repo_path}"
for seed in "${seeds[@]}"; do
  if [[ ! "${seed}" =~ ^[0-9]+$ ]]; then
    echo "Invalid evaluation seed: ${seed}" >&2
    exit 2
  fi
  run_one baseline "${seed}" pi05_coeva_libero10_baseline_matched
  run_one exact_recap "${seed}" pi05_coeva_libero10_self_recap_exact
done

"${python_bin}" - "${result_root}" "${seeds_csv}" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
seeds = [int(seed) for seed in sys.argv[2].split(",")]
rows = []
for seed in seeds:
    for arm in ("baseline", "exact_recap"):
        path = root / arm / f"seed_{seed}" / "eval_result.json"
        result = json.loads(path.read_text())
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
for arm in ("baseline", "exact_recap"):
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
paired_deltas = []
for seed in seeds:
    baseline = next(
        row["success_once"]
        for row in rows
        if row["arm"] == "baseline" and row["seed"] == seed
    )
    recap = next(
        row["success_once"]
        for row in rows
        if row["arm"] == "exact_recap" and row["seed"] == seed
    )
    paired_deltas.append({"seed": seed, "delta": recap - baseline})
summary["paired_deltas"] = paired_deltas
summary["mean_paired_delta"] = statistics.fmean(
    item["delta"] for item in paired_deltas
)
(root / "multiseed_summary.json").write_text(
    json.dumps(summary, indent=2) + "\n"
)
print(json.dumps(summary, indent=2))
PY

echo "Multi-seed evaluation complete: ${result_root}"
