#!/usr/bin/env bash
# Finish the HIL ablation on GPUs 0-3:
#   1. resume the starvla-label evals of hil20 (B) and ctrl20 (C);
#   2. train hil20_pi06 (B') and ctrl20_pi06 (C') with pi*0.6 labels
#      (raw-progress top-30% advantage for every frame, intervention frames
#      forced positive), saving only the final checkpoint;
#   3. evaluate B' and C'.
# Parallel evals start 10 minutes apart and each sweep is retried, because a
# host-RAM spike once killed both evals while they ran side by side. The eval
# wrapper skips seeds that already have a validated result.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_path="$(cd -- "${script_dir}/../.." && pwd -P)"
python_bin="${repo_path}/.venv/bin/python"
export REPO_PATH="${repo_path}"
export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "${repo_path}"

eval_arm() {
  local name="$1" container="$2" accelerators="$3" delay="$4"
  local out="results/pi05_coevo_cycle2_self_recap_${name}_eval"
  mkdir -p "${out}"
  sleep "${delay}"
  for attempt in 1 2 3; do
    echo "[eval] ${name} attempt ${attempt} $(date --iso-8601=seconds)"
    if RLINF_RECAP_EVAL_CONTAINER="${container}" \
      RLINF_RECAP_EVAL_ACCELERATORS="${accelerators}" \
      RLINF_RECAP_EVAL_SEEDS=195,196,197,198 \
      bash "evaluations/run_pi05_coevo_cycle2_self_recap_${name}_eval.sh" \
      >>"${out}/sweep.log" 2>&1; then
      echo "[evaluated] ${name} $(date --iso-8601=seconds)"
      return 0
    fi
    sleep 300
  done
  echo "[error] ${name} eval failed three times" >&2
  return 1
}

train_arm() {
  local name="$1" accelerators="$2"
  local log_dir="${repo_path}/logs/cosmos_recap/pi05_coevo_cycle2_self_recap_${name}"
  mkdir -p "${log_dir}"
  RLINF_RECAP_TRAIN_ACCELERATORS="${accelerators}" RAY_TMPDIR="/tmp/c2${name}" \
    "${python_bin}" examples/sft/train_pi05_libero10_recap_matrix.py \
    --config-name "pi05_coevo_cycle2_self_recap_${name}" \
    actor.micro_batch_size=32 \
    >"${log_dir}/train.log" 2>&1
  echo "[trained] ${name} $(date --iso-8601=seconds)"
}

status=0
echo "[phase 1] resume B/C evals $(date --iso-8601=seconds)"
eval_arm hil20 egl_docker 0-1 0 &
p1=$!
eval_arm ctrl20 pi05_cycle2_self_recap_matched_eval_0123 2-3 600 &
p2=$!
wait "${p1}" || status=1
wait "${p2}" || status=1

echo "[phase 2] train B'/C' $(date --iso-8601=seconds)"
train_arm hil20_pi06 0-1 &
p1=$!
train_arm ctrl20_pi06 2-3 &
p2=$!
wait "${p1}" || status=1
wait "${p2}" || status=1

echo "[phase 3] evaluate B'/C' $(date --iso-8601=seconds)"
eval_arm hil20_pi06 egl_docker 0-1 0 &
p1=$!
eval_arm ctrl20_pi06 pi05_cycle2_self_recap_matched_eval_0123 2-3 600 &
p2=$!
wait "${p1}" || status=1
wait "${p2}" || status=1

echo "[done] status=${status} $(date --iso-8601=seconds)"
exit "${status}"
