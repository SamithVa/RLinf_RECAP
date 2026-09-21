#!/usr/bin/env bash

# Cache and label the matched CoEva self/Cosmos rollout-source experiment.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_path="$(cd -- "${script_dir}/../.." && pwd -P)"
python_bin="${RLINF_PYTHON_BIN:-${repo_path}/.venv/bin/python}"
artifact_root="${RLINF_COEVA_RECAP_SOURCE_DATA_ROOT:-${repo_path}/datasets/derived/pi05_coeva_libero10_recap_source_matched_v2}"
self_source="${repo_path}/datasets/derived/pi05_coeva_libero10_self_recap/source"
self_cache="${repo_path}/datasets/derived/pi05_coeva_libero10_self_recap/cosmos_cache"
cosmos_source="${repo_path}/datasets/nvidia--LIBERO-Cosmos-Policy/all_episodes"
cosmos_cache="${artifact_root}/cosmos_cache"
cohort_manifest="${artifact_root}/cohort_manifest.json"
policy_dir="${COSMOS_POLICY_DIR:-/home/data/wanshan/world_model_data/models/models--nvidia--Cosmos-Policy-LIBERO-Predict2-2B/snapshots/cb689ec0e3347c13667d70a78a3447388f5c3bb8}"
base_model_dir="${COSMOS_BASE_MODEL_DIR:-/home/data/wanshan/world_model_data/models/models--nvidia--Cosmos-Predict2-2B-Video2World/snapshots/f50c09f5d8ab133a90cac3f4886a6471e9ba3f18}"
cosmos_python="${COSMOS_PYTHON:-/home/data/wanshan/workspace/vla/starVLA_pi05/cosmos-policy/.venv/bin/python}"
gpu_ids_csv="${GPU_IDS:-0,1,2,3}"
batch_size="${BATCH_SIZE:-1}"
dry_run="${DRY_RUN:-0}"
log_root="${LOG_ROOT:-${repo_path}/logs/cosmos_recap/pi05_coeva_libero10_recap_source_matched_v2}"

export REPO_PATH="${repo_path}"
export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
mkdir -p "${artifact_root}" "${cosmos_cache}" "${log_root}"

if [[ ! -f "${cohort_manifest}" ]]; then
  "${python_bin}" "${script_dir}/prepare_matched_rollout_sources.py" \
    --self-source-dir "${self_source}" \
    --cosmos-source-dir "${cosmos_source}" \
    --output "${cohort_manifest}" \
    --suite libero_10 \
    --seed 42 \
    --max-failure-fraction 0.2
fi

COHORT_MANIFEST="${cohort_manifest}" "${python_bin}" - <<'PY'
import json
import os
from collections import Counter
from pathlib import Path

manifest = json.loads(Path(os.environ["COHORT_MANIFEST"]).read_text())
expected = {
    0: (37, 5), 1: (29, 4), 2: (23, 10), 3: (30, 2), 4: (29, 8),
    5: (22, 10), 6: (37, 5), 7: (40, 3), 8: (17, 12), 9: (19, 11),
}
assert manifest["summary"] == {
    "episodes_per_source": 353,
    "successes_per_source": 283,
    "failures_per_source": 70,
    "self_frames": 113920,
    "cosmos_frames": 96338,
}, manifest["summary"]
for key in ("self", "cosmos"):
    counts = Counter((int(row["task_id"]), bool(row["success"])) for row in manifest[key])
    actual = {task: (counts[task, True], counts[task, False]) for task in range(10)}
    assert actual == expected, (key, actual)
print("Matched cohort manifest passed.")
PY

IFS=',' read -r -a gpu_ids <<<"${gpu_ids_csv}"
num_gpus="${#gpu_ids[@]}"
if ((num_gpus < 1)); then
  echo "GPU_IDS must contain at least one GPU index." >&2
  exit 2
fi

pids=()
for ((shard = 0; shard < num_gpus; shard++)); do
  gpu_id="${gpu_ids[shard]}"
  log_file="${log_root}/cache-shard-${shard}-of-${num_gpus}.log"
  manifest="${cosmos_cache}/manifest-shard-$(printf '%05d' "${shard}")-of-$(printf '%05d' "${num_gpus}").json"
  args=(
    --dataset "${cosmos_source}"
    --output-dir "${cosmos_cache}"
    --policy-dir "${policy_dir}"
    --base-model-dir "${base_model_dir}"
    --cosmos-python "${cosmos_python}"
    --suite libero_10
    --selection-manifest "${cohort_manifest}"
    --selection-manifest-key cosmos
    --num-shards "${num_gpus}"
    --shard-index "${shard}"
    --gpu-rank 0
    --batch-size "${batch_size}"
    --seed 42
    --num-denoising-steps 5
    --direct-subprocess
    --continue-on-error
    --manifest "${manifest}"
  )
  if [[ "${dry_run}" == "1" ]]; then
    args+=(--dry-run)
  fi
  echo "Starting Cosmos cache shard=${shard} gpu=${gpu_id} log=${log_file}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${python_bin}" \
    "${script_dir}/cache_cosmos_rollouts.py" "${args[@]}" \
    >"${log_file}" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done
if ((status != 0)); then
  echo "At least one cache shard failed; inspect ${log_root}." >&2
  exit "${status}"
fi
if [[ "${dry_run}" == "1" ]]; then
  echo "Matched Cosmos cache dry run completed."
  exit 0
fi

make_advantages() {
  local key="$1"
  local source="$2"
  local cache="$3"
  local output="$4"
  local manifest="${output}/manifest_recap_n16_evo_cfail1_q40_exact_all.json"
  if [[ -f "${manifest}" ]]; then
    echo "Skipping existing advantage manifest: ${manifest}"
    return
  fi
  "${python_bin}" "${script_dir}/compute_recap_advantages.py" \
    --source-dir "${source}" \
    --cache-dir "${cache}" \
    --output-dir "${output}" \
    --tag recap_n16_evo_cfail1_q40_exact_all \
    --suite libero_10 \
    --selection-manifest "${cohort_manifest}" \
    --selection-manifest-key "${key}" \
    --lookahead 16 \
    --target-scheme evo_task_relative \
    --failure-coef 1.0 \
    --positive-fraction 0.4 \
    --label-rule starvla \
    --threshold-tie-policy exact \
    --threshold-population all \
    --validation-fraction 0.2 \
    --seed 42 \
    --manifest "${manifest}"
}

make_advantages self "${self_source}" "${self_cache}" "${artifact_root}/self_advantages"
make_advantages cosmos "${cosmos_source}" "${cosmos_cache}" "${artifact_root}/cosmos_advantages"
echo "Matched Cosmos cache and both advantage sets completed."
