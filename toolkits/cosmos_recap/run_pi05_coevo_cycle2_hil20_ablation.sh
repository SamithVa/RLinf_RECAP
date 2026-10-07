#!/usr/bin/env bash
# Merge, label, and train the HIL ablation: Self 353 + 20 HIL episodes (B) vs
# Self 353 + 20 student-only successes (C). Both arms train on GPUs 0-3.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_path="$(cd -- "${script_dir}/../.." && pwd -P)"
python_bin="${repo_path}/.venv/bin/python"
derived="${repo_path}/datasets/derived"
self_root="${derived}/pi05_coevo_cycle2_self_recap_cosmos_matched"
export REPO_PATH="${repo_path}"
export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "${repo_path}"

wait_for_cache() {
  local root="$1" expected="$2"
  until [[ "$(find "${root}/cosmos_cache/libero_10" -name '*.cosmos-visual-value.hdf5' \
      ! -name '*.partial.hdf5' 2>/dev/null | wc -l)" -eq "${expected}" ]]; do
    if grep -qsE "Traceback|EXIT=[1-9]" "${root}"/cache*.log; then
      echo "[error] cache failed under ${root}" >&2
      exit 1
    fi
    sleep 60
  done
  echo "[cache] ${root}: ${expected} episodes"
}

prepare_arm() {
  local arm="$1" extra_root="$2" offset="$3"
  local root="${derived}/pi05_coevo_cycle2_self_recap_${arm}"
  if [[ ! -d "${root}/source" ]]; then
    "${python_bin}" "${script_dir}/merge_rollout_sources.py" \
      --part "${self_root}/source" "${self_root}/cosmos_cache" 0 \
      --part "${extra_root}/source" "${extra_root}/cosmos_cache" "${offset}" \
      --output-dir "${root}"
  fi
  local manifest="${root}/advantages/manifest_recap_n16_evo_cfail1_q40_exact_all.json"
  if [[ ! -f "${manifest}" ]]; then
    "${python_bin}" "${script_dir}/compute_recap_advantages.py" \
      --source-dir "${root}/source" --cache-dir "${root}/cosmos_cache" \
      --output-dir "${root}/advantages" \
      --tag recap_n16_evo_cfail1_q40_exact_all --suite libero_10 \
      --lookahead 16 --target-scheme evo_task_relative --failure-coef 1.0 \
      --positive-fraction 0.4 --label-rule starvla \
      --threshold-tie-policy exact --threshold-population all \
      --validation-fraction 0.2 --seed 42 --manifest "${manifest}"
  fi
  local frames
  frames="$("${python_bin}" -c "import json,sys; print(json.load(open(sys.argv[1]))['frames'])" \
    "${root}/merge_manifest.json")"
  sed -i "s/expected_frame_count: .*/expected_frame_count: ${frames}/" \
    "examples/sft/config/pi05_coevo_cycle2_self_recap_${arm}.yaml"
  echo "[ready] ${arm}: 373 episodes, ${frames} frames"
}

wait_for_cache "${derived}/cosmos_takeover_hil20" 20
wait_for_cache "${derived}/cosmos_takeover_control20" 20
prepare_arm hil20 "${derived}/cosmos_takeover_hil20" 20000
prepare_arm ctrl20 "${derived}/cosmos_takeover_control20" 30000

train_arm() {
  local arm="$1" accelerators="$2"
  local log_dir="${repo_path}/logs/cosmos_recap/pi05_coevo_cycle2_self_recap_${arm}"
  mkdir -p "${log_dir}"
  RLINF_RECAP_TRAIN_ACCELERATORS="${accelerators}" RAY_TMPDIR="/tmp/c2${arm}" \
    "${python_bin}" examples/sft/train_pi05_libero10_recap_matrix.py \
    --config-name "pi05_coevo_cycle2_self_recap_${arm}" \
    actor.micro_batch_size=32 \
    >"${log_dir}/train.log" 2>&1
}

echo "[train] hil20 on GPUs 0-1, ctrl20 on GPUs 2-3 $(date --iso-8601=seconds)"
train_arm hil20 0-1 &
pid_b=$!
train_arm ctrl20 2-3 &
pid_c=$!
status=0
wait "${pid_b}" || status=1
wait "${pid_c}" || status=1
echo "[done] training status=${status} $(date --iso-8601=seconds)"
exit "${status}"
