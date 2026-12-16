#!/usr/bin/env bash
# One entry point for the four-suite RECAP run.
#   bash examples/sft/full_libero_recap/pipeline.sh
# Stages: collect, inventory, features, label, train, eval, all.
# all runs every stage. Skip eval with FULL_LIBERO_STAGE=train after the
# earlier stages have already completed, or set FULL_LIBERO_SKIP_EVAL=1.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${here}/env.sh"
cd "${REPO_PATH}"
stage="${FULL_LIBERO_STAGE:-all}"
case "${stage}" in
  all|collect|inventory|features|label|train|eval) ;;
  *)
    echo "Unknown FULL_LIBERO_STAGE=${stage}. Use all, collect, inventory, features, label, train, or eval." >&2
    exit 1
    ;;
esac
mkdir -p "${FULL_LIBERO_DATA_ROOT}/logs"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="examples/sft/full_libero_recap:${PYTHONPATH}"
python -c 'from settings import require_checkpoint; require_checkpoint()'

ngpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)"
ngpu="${ngpu// /}"
workers="${FULL_LIBERO_COLLECT_WORKERS:-4}"
if ((workers > ngpu)); then workers="${ngpu}"; fi

run_collect() {
  echo "Collecting missing episodes with ${workers} workers"
  pids=()
  for suite in libero_spatial libero_object libero_goal libero_10; do
    for ((rank = 0; rank < workers; rank++)); do
      COLLECTION_SUITE="${suite}" COLLECTION_RANK="${rank}" COLLECTION_WORLD="${workers}" \
        CUDA_VISIBLE_DEVICES="${rank}" MUJOCO_EGL_DEVICE_ID="${rank}" \
        python -u examples/sft/full_libero_recap/collect.py \
        >>"${FULL_LIBERO_DATA_ROOT}/logs/collect_${suite}_${rank}.log" 2>&1 &
      pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
    if ((failed)); then
      echo "Collection failed for ${suite}. See ${FULL_LIBERO_DATA_ROOT}/logs" >&2
      exit 1
    fi
    pids=()
  done
}

run_inventory() {
  python examples/sft/full_libero_recap/inventory.py | tee "${FULL_LIBERO_DATA_ROOT}/logs/inventory.log"
  if [[ -z "${FULL_LIBERO_FRAMES:-}" ]]; then
    export FULL_LIBERO_FRAMES="$(python -c "import json,os; print(json.load(open(os.environ['FULL_LIBERO_DATA_ROOT']+'/small.json'))['frames'])")"
  fi
}

run_distributed() {
  local script="$1"
  python -m torch.distributed.run --standalone --nproc-per-node="${ngpu}" \
    "examples/sft/full_libero_recap/${script}" \
    >"${FULL_LIBERO_DATA_ROOT}/logs/${script%.py}.log" 2>&1
}

if [[ "${stage}" == "all" || "${stage}" == "collect" ]]; then
  if ! python examples/sft/full_libero_recap/inventory.py; then
    run_collect
  fi
fi
if [[ "${stage}" != "eval" ]]; then
  run_inventory
fi
if [[ "${stage}" == "features" || ( "${stage}" == "all" && ! -f "${FULL_LIBERO_DATA_ROOT}/labels_complete" ) ]]; then
  run_distributed features.py
fi
if [[ "${stage}" == "label" || ( "${stage}" == "all" && ! -f "${FULL_LIBERO_DATA_ROOT}/labels_complete" ) ]]; then
  run_distributed label.py
  touch "${FULL_LIBERO_DATA_ROOT}/labels_complete"
fi
if [[ "${stage}" == "all" || "${stage}" == "train" ]]; then
  if ((ngpu < 8)) && [[ "${FULL_LIBERO_ALLOW_FEWER_GPUS:-0}" != "1" ]]; then
    echo "Training the recorded recipe needs 8 GPUs (found ${ngpu}). Set FULL_LIBERO_ALLOW_FEWER_GPUS=1 to override." >&2
    exit 1
  fi
  export RLINF_RECAP_TRAIN_ACCELERATORS="${RLINF_RECAP_TRAIN_ACCELERATORS:-0-$((ngpu - 1))}"
  export RAY_ADDRESS=local
  export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/full_libero_recap_train}"
  resume_args=()
  if [[ "${FULL_LIBERO_NO_RESUME:-0}" != "1" ]]; then
    if [[ -n "${FULL_LIBERO_RESUME_DIR:-}" ]]; then
      resume_args+=("runner.resume_dir=${FULL_LIBERO_RESUME_DIR}")
    else
      ckpt_root="${FULL_LIBERO_DATA_ROOT}/training/seed_42/full_libero_recap1000_seed_42/checkpoints"
      latest=""
      latest_step=-1
      if [[ -d "${ckpt_root}" ]]; then
        for dir in "${ckpt_root}"/global_step_*; do
          [[ -d "${dir}" ]] || continue
          weights="${dir}/actor/model_state_dict/full_weights.pt"
          meta="${dir}/actor/dcp_checkpoint/.metadata"
          if [[ -f "${weights}" && -f "${meta}" ]]; then
            size="$(stat -c%s "${weights}")"
            step="${dir##*_}"
            if ((size > 8000000000 && step > latest_step)); then
              latest="${dir}"
              latest_step="${step}"
            fi
          fi
        done
      fi
      if [[ -n "${latest}" ]]; then
        echo "Resuming from ${latest}"
        resume_args+=("runner.resume_dir=${latest}")
      fi
    fi
  fi
  python examples/sft/train_pi05_libero10_recap_matrix.py \
    --config-name full_libero_recap1000 \
    "data.world_pilot.expected_frame_count=${FULL_LIBERO_FRAMES}" \
    "hydra.run.dir=${FULL_LIBERO_DATA_ROOT}/logs/train_hydra" \
    "${resume_args[@]}"
fi
if [[ ( "${stage}" == "all" || "${stage}" == "eval" ) && "${FULL_LIBERO_SKIP_EVAL:-0}" != "1" ]]; then
  python examples/sft/full_libero_recap/eval_suites.py
fi
echo "Stage ${stage} finished. Data: ${FULL_LIBERO_DATA_ROOT}"
