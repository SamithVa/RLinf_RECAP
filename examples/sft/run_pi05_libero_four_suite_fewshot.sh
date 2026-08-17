#!/usr/bin/env bash

set -euo pipefail

pi05_train_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pi05_train_repo_path="$(cd "${pi05_train_script_dir}/../.." && pwd)"
pi05_train_venv_path="${pi05_train_repo_path}/.venv"
pi05_train_episodes_per_task="${1:-10}"

if [[ "${pi05_train_episodes_per_task}" != "10" ]]; then
    echo "Usage: $0 [10]" >&2
    exit 2
fi
if [[ ! -x "${pi05_train_venv_path}/bin/python" ]]; then
    echo "Missing ${pi05_train_venv_path}/bin/python." >&2
    exit 1
fi

export PYTHONPATH="${PYTHONPATH:-}"
source "${pi05_train_venv_path}/bin/activate"

export REPO_PATH="${pi05_train_repo_path}"
export EMBODIED_PATH="${pi05_train_repo_path}/examples/embodiment"
export PYTHONPATH="${pi05_train_repo_path}:${PYTHONPATH:-}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${pi05_train_repo_path}/datasets/openpi}"
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-131072}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-1}"
export NCCL_CUMEM_ENABLE="${NCCL_CUMEM_ENABLE:-0}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-1}"
export RLINF_NODE_RANK="${RLINF_NODE_RANK:-0}"

pi05_train_sample_key="seed42_k${pi05_train_episodes_per_task}"
pi05_train_run_name="${pi05_train_sample_key}_20000"
pi05_train_asset_dir="${pi05_train_repo_path}/datasets/derived/pi05_libero_four_suite_fewshot/${pi05_train_sample_key}"
pi05_train_result_dir="${pi05_train_repo_path}/results/pi05_libero_four_suite_fewshot/${pi05_train_run_name}"
pi05_train_log_dir="${pi05_train_repo_path}/logs/pi05_libero_four_suite_fewshot"
pi05_train_log_path="${pi05_train_log_dir}/${pi05_train_run_name}.log"
mkdir -p "${pi05_train_log_dir}"

if find "${pi05_train_result_dir}/checkpoints" -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' -print -quit 2>/dev/null | grep -q .; then
    if [[ "${RLINF_PI05_FEWSHOT_ALLOW_EXISTING:-0}" != "1" ]]; then
        echo "Existing checkpoints found under ${pi05_train_result_dir}. Refusing a fresh run." >&2
        exit 1
    fi
fi
if ray status >/dev/null 2>&1; then
    echo "An active Ray cluster already exists. Stop the previous owned job before starting few-shot SFT." >&2
    exit 1
fi
if [[ ! -s "${OPENPI_DATA_HOME}/big_vision/paligemma_tokenizer.model" ]]; then
    echo "Missing local Paligemma tokenizer under ${OPENPI_DATA_HOME}." >&2
    exit 1
fi

pi05_train_ray_temp_dir="$(mktemp -d /tmp/rlinf-pi05-fewshot-train-ray.XXXXXX)"
cleanup_pi05_train_ray() {
    ray stop >/dev/null 2>&1 || true
    if [[ "${pi05_train_ray_temp_dir}" == /tmp/rlinf-pi05-fewshot-train-ray.* ]]; then
        rm -rf -- "${pi05_train_ray_temp_dir}"
    fi
}
trap cleanup_pi05_train_ray EXIT

ray start \
    --head \
    --port="${RLINF_PI05_FEWSHOT_TRAIN_RAY_PORT:-6379}" \
    --object-store-memory="${RLINF_PI05_FEWSHOT_TRAIN_OBJECT_STORE_BYTES:-4294967296}" \
    --temp-dir="${pi05_train_ray_temp_dir}" \
    --include-dashboard=false

pi05_train_cmd=(
    python "${pi05_train_script_dir}/train_pi05_libero_fewshot.py"
    --config-name pi05_libero_four_suite_fewshot
    data.few_shot.seed=42
    "data.few_shot.manifest_path=${pi05_train_asset_dir}/manifest.json"
    "data.few_shot.norm_stats_path=${pi05_train_asset_dir}/norm_stats.json"
    "data.few_shot.suites.libero_spatial.episodes_per_task=${pi05_train_episodes_per_task}"
    "data.few_shot.suites.libero_object.episodes_per_task=${pi05_train_episodes_per_task}"
    "data.few_shot.suites.libero_goal.episodes_per_task=${pi05_train_episodes_per_task}"
    "data.few_shot.suites.libero_10.episodes_per_task=${pi05_train_episodes_per_task}"
    actor.model.openpi.train_expert_only=false
    actor.global_batch_size=28
    actor.micro_batch_size=1
    actor.fsdp_config.sharding_strategy=no_shard
    actor.fsdp_config.use_orig_params=false
    runner.max_steps=20000
    runner.save_interval=2000
    "runner.logger.log_path=${pi05_train_repo_path}/results/pi05_libero_four_suite_fewshot"
    "runner.logger.experiment_name=${pi05_train_run_name}"
)

echo "[$(date --iso-8601=seconds)] Starting ${pi05_train_run_name}"
echo "Manifest: ${pi05_train_asset_dir}/manifest.json"
echo "Norm stats: ${pi05_train_asset_dir}/norm_stats.json"
printf 'Command:'
printf ' %q' "${pi05_train_cmd[@]}"
printf '\n'

mkdir -p "${pi05_train_result_dir}"
rm -f -- "${pi05_train_result_dir}/TRAINING_FAILED" "${pi05_train_result_dir}/TRAINING_COMPLETED"
if "${pi05_train_cmd[@]}" 2>&1 | tee -a "${pi05_train_log_path}"; then
    touch "${pi05_train_result_dir}/TRAINING_COMPLETED"
    echo "[$(date --iso-8601=seconds)] Completed ${pi05_train_run_name}"
else
    pi05_train_status="${PIPESTATUS[0]}"
    touch "${pi05_train_result_dir}/TRAINING_FAILED"
    echo "Training ${pi05_train_run_name} failed with exit ${pi05_train_status}." >&2
    exit "${pi05_train_status}"
fi
