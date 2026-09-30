#!/usr/bin/env bash
# Cache, label, and train the Cycle 2 self-rollout cohort matched to Cosmos.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_path="$(cd -- "${script_dir}/../.." && pwd -P)"
python_bin="${RLINF_PYTHON_BIN:-${repo_path}/.venv/bin/python}"
artifact_root="${repo_path}/datasets/derived/pi05_coevo_cycle2_self_recap_cosmos_matched"
source_dir="${artifact_root}/source"
cache_dir="${artifact_root}/cosmos_cache"
advantage_dir="${artifact_root}/advantages"
log_dir="${repo_path}/logs/cosmos_recap/pi05_coevo_cycle2_self_recap_cosmos_matched"
policy_dir="${COSMOS_POLICY_DIR:-/home/data/wanshan/world_model_data/models/models--nvidia--Cosmos-Policy-LIBERO-Predict2-2B/snapshots/cb689ec0e3347c13667d70a78a3447388f5c3bb8}"
base_model_dir="${COSMOS_BASE_MODEL_DIR:-/home/data/wanshan/world_model_data/models/models--nvidia--Cosmos-Predict2-2B-Video2World/snapshots/f50c09f5d8ab133a90cac3f4886a6471e9ba3f18}"
cosmos_python="${COSMOS_PYTHON:-/home/data/wanshan/workspace/vla/starVLA_pi05/cosmos-policy/.venv/bin/python}"
IFS=',' read -r -a gpu_ids <<<"${CACHE_GPU_IDS:-0,1,2,3}"
num_gpus="${#gpu_ids[@]}"
if ((num_gpus < 1)); then
  echo "CACHE_GPU_IDS must contain at least one GPU." >&2
  exit 2
fi

export REPO_PATH="${repo_path}"
export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
export RLINF_RECAP_TRAIN_ACCELERATORS=0-3
export RAY_TMPDIR=/tmp/c2sm353
mkdir -p "${cache_dir}" "${log_dir}"
cd "${repo_path}"

"${python_bin}" - "${source_dir}/materialization_manifest.json" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

manifest = json.loads(Path(sys.argv[1]).read_text())
cohort = json.loads(Path("datasets/derived/pi05_coeva_libero10_recap_source_matched_v2/cohort_manifest.json").read_text())
expected = {(int(cell["task_id"]), bool(cell["success"])): int(cell["selected_per_source"]) for cell in cohort["cells"]}
actual = Counter((int(row["task_id"]), bool(row["success"])) for row in manifest["selected_episodes"])
assert actual == expected, (actual, expected)
assert manifest["episodes"] == 353
assert manifest["successes"] == 283 and manifest["failures"] == 70
print(f"Matched self-rollout source passed: {manifest['frames']} frames")
PY

pids=()
for shard in "${!gpu_ids[@]}"; do
  gpu_id="${gpu_ids[shard]}"
  log_path="${log_dir}/cache-shard-${shard}-of-${num_gpus}.log"
  manifest_path="${cache_dir}/manifest-shard-$(printf '%05d' "${shard}")-of-$(printf '%05d' "${num_gpus}").json"
  echo "[cache] shard=${shard} GPU=${gpu_id} log=${log_path}"
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${python_bin}" \
    "${script_dir}/cache_cosmos_rollouts.py" \
    --dataset "${source_dir}" \
    --output-dir "${cache_dir}" \
    --policy-dir "${policy_dir}" \
    --base-model-dir "${base_model_dir}" \
    --cosmos-python "${cosmos_python}" \
    --suite libero_10 \
    --num-shards "${num_gpus}" --shard-index "${shard}" --gpu-rank 0 \
    --batch-size 1 --seed 42 --num-denoising-steps 5 \
    --direct-subprocess --manifest "${manifest_path}" \
    >"${log_path}" 2>&1 &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done
if ((status != 0)); then
  echo "[error] A Cosmos cache shard failed; inspect ${log_dir}" >&2
  exit "${status}"
fi

"${python_bin}" - "${cache_dir}" "${num_gpus}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
num_gpus = int(sys.argv[2])
manifests = sorted(root.glob(f"manifest-shard-*-of-{num_gpus:05d}.json"))
assert len(manifests) == num_gpus, len(manifests)
records = [json.loads(path.read_text()) for path in manifests]
assert all(row["status"] == "passed" and not row["rejected_episodes"] for row in records)
assert sum(len(row["episodes"]) for row in records) == 353
assert len(list(root.glob("libero_10/*.cosmos-visual-value.hdf5"))) == 353
print("Matched Cosmos latent/value cache passed: 353 episodes")
PY

advantage_manifest="${advantage_dir}/manifest_recap_n16_evo_cfail1_q40_exact_all.json"
if [[ ! -f "${advantage_manifest}" ]]; then
  echo "[advantages] computing 16-step Evo task-relative RECAP labels"
  "${python_bin}" "${script_dir}/compute_recap_advantages.py" \
    --source-dir "${source_dir}" --cache-dir "${cache_dir}" \
    --output-dir "${advantage_dir}" \
    --tag recap_n16_evo_cfail1_q40_exact_all --suite libero_10 \
    --lookahead 16 --target-scheme evo_task_relative --failure-coef 1.0 \
    --positive-fraction 0.4 --label-rule starvla \
    --threshold-tie-policy exact --threshold-population all \
    --validation-fraction 0.2 --seed 42 --manifest "${advantage_manifest}"
fi

"${python_bin}" - "${advantage_manifest}" <<'PY'
import json
import sys
from pathlib import Path

row = json.loads(Path(sys.argv[1]).read_text())
assert row["status"] == "passed"
assert row["counts"]["episodes"] == 353
assert row["counts"]["success_episodes"] == 283
assert row["counts"]["failure_episodes"] == 70
assert row["parameters"]["lookahead"] == 16
assert row["parameters"]["target_scheme"] == "evo_task_relative"
assert row["parameters"]["threshold_tie_policy"] == "exact"
assert row["parameters"]["threshold_population"] == "all"
print("Matched RECAP advantage labels passed")
PY

while ! nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
  | awk 'NR <= 4 { if ($1 >= 8192) busy = 1; count++ } END { exit !(count == 4 && !busy) }'; do
  echo "[wait] training needs all GPUs 0-3 free; retrying in 60 seconds"
  sleep 60
done
echo "[train] Cycle 2 self-rollout RECAP, 5,340 steps on GPUs 0-3"
"${python_bin}" examples/sft/train_pi05_libero10_recap_matrix.py \
  --config-name pi05_coevo_cycle2_self_recap_cosmos_matched \
  >"${log_dir}/train.log" 2>&1
echo "[done] Matched self-rollout RECAP training completed"
