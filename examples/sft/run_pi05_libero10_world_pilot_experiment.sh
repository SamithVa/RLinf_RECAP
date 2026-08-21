#!/usr/bin/env bash

# Run the complete LIBERO-10 World Pilot experiment in order:
# paired-cache preflight -> E0-E3 training -> E0-E5 evaluation.
# E4/E5 are evaluation-only controls and reuse the E3 checkpoint.

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_path="${REPO_PATH:-$(cd "${script_dir}/../.." && pwd)}"
cd "${repo_path}"

python_bin="${RLINF_PYTHON_BIN:-${repo_path}/.venv/bin/python}"
dataset_root="${RLINF_LIBERO10_DATASET_ROOT:-/private/data/datasets/LIBERO_LeRobot_v3/libero_10}"
cache_dir="${RLINF_WORLD_PILOT_CACHE_DIR:-${repo_path}/datasets/derived/world_pilot/paired_cache_v1/libero_10_all}"
experiment_root="${RLINF_WORLD_PILOT_EXPERIMENT_ROOT:-${repo_path}/results/pi05_world_pilot_libero10_v1}"
eval_root="${RLINF_WORLD_PILOT_EVAL_ROOT:-${repo_path}/results/pi05_world_pilot_libero10_v1_eval}"
start_checkpoint="${PI05_FEWSHOT_CHECKPOINT_DIR:-${repo_path}/model/Pi05_few_shot_libero/global_step_6000}"
train_seeds="${RLINF_WORLD_PILOT_TRAIN_SEEDS:-42}"
eval_seeds="${RLINF_WORLD_PILOT_EVAL_SEEDS:-195,196,197,198}"
cache_batch_size="${RLINF_WORLD_PILOT_CACHE_BATCH_SIZE:-1}"
# Cosmos is a frozen inference model and each worker owns one GPU.  The
# LIBERO-10 experiment runs on the same seven-GPU allocation as SFT by
# default; override this for a smaller allocation or set explicit ids below.
cache_gpus="${RLINF_WORLD_PILOT_CACHE_GPUS:-7}"
cache_gpu_ids="${RLINF_WORLD_PILOT_CACHE_GPU_IDS:-}"
train_step=18115
generate_cache=0
smoke=0
dry_run=0

usage() {
  cat <<'EOF'
Usage: run_pi05_libero10_world_pilot_experiment.sh [options]

Options:
  --generate-cache  Generate the complete 379-episode paired cache first.
  --smoke           Train/evaluate the one-epoch smoke checkpoint (3623 steps).
  --dry-run         Print the ordered commands without executing them.
  -h, --help        Show this help.

Environment overrides:
  RLINF_WORLD_PILOT_TRAIN_SEEDS, RLINF_WORLD_PILOT_EVAL_SEEDS,
  RLINF_LIBERO10_DATASET_ROOT, RLINF_WORLD_PILOT_CACHE_DIR,
  RLINF_WORLD_PILOT_EXPERIMENT_ROOT, RLINF_WORLD_PILOT_EVAL_ROOT,
  RLINF_WORLD_PILOT_CACHE_GPUS, RLINF_WORLD_PILOT_CACHE_GPU_IDS,
  COSMOS_POLICY_DIR, COSMOS_BASE_MODEL_DIR, COSMOS_PYTHON.
EOF
}

for arg in "$@"; do
  case "${arg}" in
    --generate-cache) generate_cache=1 ;;
    --smoke) smoke=1; train_step=3623 ;;
    --dry-run) dry_run=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: ${arg}" >&2; usage >&2; exit 2 ;;
  esac
done

if (( smoke )); then
  if [[ -z "${RLINF_WORLD_PILOT_EXPERIMENT_ROOT:-}" ]]; then
    experiment_root="${experiment_root}_smoke"
  fi
  if [[ -z "${RLINF_WORLD_PILOT_EVAL_ROOT:-}" ]]; then
    eval_root="${eval_root}_smoke"
  fi
fi

if [[ ! -x "${python_bin}" ]]; then
  echo "Missing Python interpreter: ${python_bin}" >&2
  exit 1
fi
if [[ ! -d "${dataset_root}" ]]; then
  echo "Missing LIBERO-10 dataset: ${dataset_root}" >&2
  exit 1
fi
if [[ ! -d "${start_checkpoint}" ]]; then
  echo "Missing Pi0.5 starting checkpoint: ${start_checkpoint}" >&2
  exit 1
fi

export REPO_PATH="${repo_path}"
export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
export RLINF_LIBERO10_DATASET_ROOT="${dataset_root}"
export RLINF_WORLD_PILOT_CACHE_DIR="${cache_dir}"
export RLINF_WORLD_PILOT_EXPERIMENT_ROOT="${experiment_root}"
# The evaluation matrix resolves trained checkpoints from this root.  Keep it
# tied to the exact root used by the training matrix (including ``--smoke``
# suffixes and user overrides) instead of falling back to its historical
# default directory.
export RLINF_WORLD_PILOT_TRAIN_ROOT="${RLINF_WORLD_PILOT_TRAIN_ROOT:-${experiment_root}}"
export RLINF_WORLD_PILOT_EVAL_ROOT="${eval_root}"
export PI05_FEWSHOT_CHECKPOINT_DIR="${start_checkpoint}"
export RLINF_WORLD_PILOT_TRAIN_SEEDS="${train_seeds}"
export RLINF_WORLD_PILOT_EVAL_SEEDS="${eval_seeds}"
export RLINF_WORLD_PILOT_TRAIN_STEP="${train_step}"

cache_cmd=(
  "${python_bin}" toolkits/cosmos_recap/cache_world_pilot_pairs.py
  --all-tasks
  --dataset-dir "${dataset_root}"
  --cache-dir "${cache_dir}"
  --base-seed 42
  --batch-size "${cache_batch_size}"
  --num-gpus "${cache_gpus}"
  --num-denoising-steps 5
)
if [[ -n "${cache_gpu_ids}" ]]; then
  cache_cmd+=(--gpu-ids "${cache_gpu_ids}")
fi
audit_cmd=(
  "${python_bin}" toolkits/cosmos_recap/audit_world_pilot_libero10_cache.py
  --dataset-dir "${dataset_root}"
  --cache-dir "${cache_dir}"
)
train_cmd=(bash examples/sft/run_pi05_libero10_world_pilot_matrix.sh)
eval_cmd=(bash evaluations/run_pi05_libero10_world_pilot_matrix.sh)
if (( smoke )); then
  train_cmd+=(--smoke)
fi

print_cmd() {
  printf '%q ' "$@"
  printf '\n'
}

echo "[1/4] Dataset contract: 379 episodes, 101469 frames, task ids 0..9"
if (( generate_cache )); then
  echo "[2/4] Generating paired Cosmos cache"
  print_cmd "${cache_cmd[@]}"
  if (( ! dry_run )); then
    "${cache_cmd[@]}"
  fi
else
  echo "[2/4] Using existing paired cache (pass --generate-cache to build it)"
fi

if (( dry_run )); then
  echo "[3/4] Cache audit"
  print_cmd "${audit_cmd[@]}"
  echo "[4/4] Ordered training then evaluation"
  print_cmd "${train_cmd[@]}"
  print_cmd "${eval_cmd[@]}"
  exit 0
fi

if [[ ! -d "${cache_dir}" ]]; then
  echo "Paired cache is missing: ${cache_dir}" >&2
  echo "Run this script with --generate-cache first." >&2
  exit 1
fi
echo "[3/4] Auditing paired cache"
"${audit_cmd[@]}"

echo "[4/4] Training E0-E3, then evaluating E0-E5"
echo "Training command:"
print_cmd "${train_cmd[@]}"
"${train_cmd[@]}"
echo "Evaluation command:"
print_cmd "${eval_cmd[@]}"
"${eval_cmd[@]}"

echo "World Pilot LIBERO-10 experiment completed."
