#!/usr/bin/env bash

# Local, resumable PI0.5 LIBERO evaluation.
#
# Usage:
#   bash evaluations/run_pi05_libero_fewshot_eval.sh RUN_NAME [STEPS]
#
# Examples:
#   bash evaluations/run_pi05_libero_fewshot_eval.sh seed42_k10_20000
#   bash evaluations/run_pi05_libero_fewshot_eval.sh seed42_k10_20000 2000
#   RLINF_PI05_FEWSHOT_EVAL_EPISODES_PER_TASK=10 \
#     bash evaluations/run_pi05_libero_fewshot_eval.sh seed42_k10_20000 2000,4000
#   RLINF_PI05_FEWSHOT_EVAL_DRY_RUN=1 \
#     bash evaluations/run_pi05_libero_fewshot_eval.sh seed42_k10_20000
#
# With no STEPS argument, every checkpoint containing a non-empty
# actor/model_state_dict/full_weights.pt is evaluated in ascending step order.

set -euo pipefail

pi05_eval_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pi05_eval_repo_path="$(cd "${pi05_eval_script_dir}/.." && pwd)"
pi05_eval_venv_path="${RLINF_PI05_FEWSHOT_EVAL_VENV:-${pi05_eval_repo_path}/.venv}"
pi05_eval_run_name="${1:-}"
pi05_eval_requested_steps="${2:-${RLINF_PI05_FEWSHOT_EVAL_STEPS:-}}"

usage_pi05_eval() {
    echo "Usage: $0 RUN_NAME [STEP[,STEP...]]" >&2
    echo "Example: $0 seed42_k10_20000 2000,4000" >&2
}

if [[ -z "${pi05_eval_run_name}" || "${pi05_eval_run_name}" == -* ]]; then
    usage_pi05_eval
    exit 2
fi
if (( $# > 2 )); then
    usage_pi05_eval
    exit 2
fi
if [[ ! -x "${pi05_eval_venv_path}/bin/python" ]]; then
    echo "Missing Python environment: ${pi05_eval_venv_path}/bin/python" >&2
    exit 1
fi

source "${pi05_eval_venv_path}/bin/activate"

pi05_eval_egl_env="${RLINF_NVIDIA_EGL_ENV:-}"
if [[ -n "${pi05_eval_egl_env}" && ! -f "${pi05_eval_egl_env}" ]]; then
    echo "Missing NVIDIA EGL environment file: ${pi05_eval_egl_env}" >&2
    exit 1
fi
if [[ -z "${pi05_eval_egl_env}" ]]; then
    for pi05_eval_egl_candidate in /private/nvidia-egl/*/env.sh; do
        if [[ -f "${pi05_eval_egl_candidate}" ]]; then
            pi05_eval_egl_env="${pi05_eval_egl_candidate}"
            break
        fi
    done
fi
# Ray workers inherit EGL/CUDA library paths only when the cluster starts. A
# custom bundle is optional on machines whose system EGL installation works.
if [[ -n "${pi05_eval_egl_env}" ]]; then
    source "${pi05_eval_egl_env}"
fi

export EVALUATIONS_PATH="${pi05_eval_script_dir}"
export REPO_PATH="${pi05_eval_repo_path}"
export EMBODIED_PATH="${pi05_eval_repo_path}/examples/embodiment"
export PYTHONPATH="${pi05_eval_repo_path}:${PYTHONPATH:-}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${pi05_eval_repo_path}/datasets/openpi}"
export HYDRA_FULL_ERROR=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export ROBOT_PLATFORM="${ROBOT_PLATFORM:-LIBERO}"
export USE_TF="${USE_TF:-0}"
export USE_FLAX="${USE_FLAX:-0}"
export TF_CPP_MIN_LOG_LEVEL="${TF_CPP_MIN_LOG_LEVEL:-3}"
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

pi05_eval_sample_key="${pi05_eval_run_name%_*}"
export RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT="${RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT:-${pi05_eval_repo_path}/results/pi05_libero_four_suite_fewshot/${pi05_eval_run_name}/checkpoints}"
export RLINF_PI05_FEWSHOT_NORM_STATS="${RLINF_PI05_FEWSHOT_NORM_STATS:-${pi05_eval_repo_path}/datasets/derived/pi05_libero_four_suite_fewshot/${pi05_eval_sample_key}/norm_stats.json}"

if [[ ! -d "${RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT}" ]]; then
    echo "Missing checkpoint root: ${RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT}" >&2
    exit 1
fi

if [[ -n "${pi05_eval_requested_steps}" ]]; then
    IFS=',' read -r -a pi05_eval_step_candidates <<< "${pi05_eval_requested_steps}"
else
    mapfile -t pi05_eval_discovered_steps < <(
        find "${RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT}" \
            -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' \
            -printf '%f\n' \
            | sed -n 's/^global_step_\([0-9][0-9]*\)$/\1/p' \
            | sort -n
    )
    pi05_eval_step_candidates=()
    for pi05_eval_discovered_step in "${pi05_eval_discovered_steps[@]}"; do
        pi05_eval_discovered_weights="${RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT}/global_step_${pi05_eval_discovered_step}/actor/model_state_dict/full_weights.pt"
        if [[ -s "${pi05_eval_discovered_weights}" ]]; then
            pi05_eval_step_candidates+=("${pi05_eval_discovered_step}")
        else
            echo "Skipping incomplete checkpoint: global_step_${pi05_eval_discovered_step}" >&2
        fi
    done
fi

declare -A pi05_eval_seen_steps=()
pi05_eval_steps=()
for pi05_eval_step_raw in "${pi05_eval_step_candidates[@]}"; do
    pi05_eval_step="${pi05_eval_step_raw//[[:space:]]/}"
    if [[ ! "${pi05_eval_step}" =~ ^[1-9][0-9]*$ ]]; then
        echo "Invalid checkpoint step: ${pi05_eval_step_raw}" >&2
        exit 2
    fi
    if [[ -n "${pi05_eval_seen_steps[${pi05_eval_step}]:-}" ]]; then
        echo "Duplicate checkpoint step: ${pi05_eval_step}" >&2
        exit 2
    fi
    pi05_eval_seen_steps["${pi05_eval_step}"]=1
    pi05_eval_weights="${RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT}/global_step_${pi05_eval_step}/actor/model_state_dict/full_weights.pt"
    if [[ ! -s "${pi05_eval_weights}" ]]; then
        echo "Incomplete checkpoint: ${pi05_eval_weights}" >&2
        exit 1
    fi
    pi05_eval_steps+=("${pi05_eval_step}")
done
if (( ${#pi05_eval_steps[@]} == 0 )); then
    echo "No complete full-weight checkpoints found under ${RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT}." >&2
    exit 1
fi
export RLINF_PI05_FEWSHOT_EVAL_STEPS="$(IFS=,; echo "${pi05_eval_steps[*]}")"

# Full-weight inference is independent of the training DCP world size. Set
# RLINF_PI05_FEWSHOT_CHECKPOINT_SHARDS explicitly only for an optional DCP audit.
export RLINF_PI05_FEWSHOT_CHECKPOINT_SHARDS="${RLINF_PI05_FEWSHOT_CHECKPOINT_SHARDS:-}"

pi05_eval_visible_gpu_count="$(
    USE_TF=0 USE_FLAX=0 python -c 'import torch; print(torch.cuda.device_count())'
)"
if [[ ! "${pi05_eval_visible_gpu_count}" =~ ^[1-9][0-9]*$ ]]; then
    echo "No CUDA GPU is visible to the active Python environment." >&2
    exit 1
fi
if [[ -z "${RLINF_PI05_FEWSHOT_EVAL_GPU_IDS:-}" ]]; then
    pi05_eval_detected_gpu_ids=()
    for ((pi05_eval_gpu_rank = 0; pi05_eval_gpu_rank < pi05_eval_visible_gpu_count; pi05_eval_gpu_rank++)); do
        pi05_eval_detected_gpu_ids+=("${pi05_eval_gpu_rank}")
    done
    export RLINF_PI05_FEWSHOT_EVAL_GPU_IDS="$(IFS=,; echo "${pi05_eval_detected_gpu_ids[*]}")"
fi

IFS=',' read -r -a pi05_eval_gpu_ids <<< "${RLINF_PI05_FEWSHOT_EVAL_GPU_IDS}"
pi05_eval_gpu_count="${#pi05_eval_gpu_ids[@]}"
declare -A pi05_eval_seen_gpu_ids=()
for pi05_eval_gpu_id_raw in "${pi05_eval_gpu_ids[@]}"; do
    pi05_eval_gpu_id="${pi05_eval_gpu_id_raw//[[:space:]]/}"
    if [[ ! "${pi05_eval_gpu_id}" =~ ^[0-9]+$ ]]; then
        echo "Invalid GPU id: ${pi05_eval_gpu_id_raw}" >&2
        exit 2
    fi
    if (( pi05_eval_gpu_id >= pi05_eval_visible_gpu_count )); then
        echo "GPU id ${pi05_eval_gpu_id} is outside visible logical ranks 0-$(( pi05_eval_visible_gpu_count - 1 ))." >&2
        exit 2
    fi
    if [[ -n "${pi05_eval_seen_gpu_ids[${pi05_eval_gpu_id}]:-}" ]]; then
        echo "Duplicate GPU id: ${pi05_eval_gpu_id}" >&2
        exit 2
    fi
    pi05_eval_seen_gpu_ids["${pi05_eval_gpu_id}"]=1
done
pi05_eval_accelerators="$(IFS=,; echo "${pi05_eval_gpu_ids[*]}")"
export RLINF_PI05_FEWSHOT_EVAL_ENV_ACCELERATORS="${RLINF_PI05_FEWSHOT_EVAL_ENV_ACCELERATORS:-${pi05_eval_accelerators}}"
export RLINF_PI05_FEWSHOT_EVAL_ROLLOUT_ACCELERATORS="${RLINF_PI05_FEWSHOT_EVAL_ROLLOUT_ACCELERATORS:-${pi05_eval_accelerators}}"

pi05_eval_episodes_per_task="${RLINF_PI05_FEWSHOT_EVAL_EPISODES_PER_TASK:-50}"
pi05_eval_envs_per_gpu="${RLINF_PI05_FEWSHOT_EVAL_ENVS_PER_GPU:-8}"
if [[ ! "${pi05_eval_episodes_per_task}" =~ ^[1-9][0-9]*$ ]]; then
    echo "RLINF_PI05_FEWSHOT_EVAL_EPISODES_PER_TASK must be positive." >&2
    exit 2
fi
if [[ ! "${pi05_eval_envs_per_gpu}" =~ ^[1-9][0-9]*$ ]]; then
    echo "RLINF_PI05_FEWSHOT_EVAL_ENVS_PER_GPU must be positive." >&2
    exit 2
fi
pi05_eval_expected_trajectories="$(( 10 * pi05_eval_episodes_per_task ))"
pi05_eval_default_total_envs="$(( pi05_eval_gpu_count * pi05_eval_envs_per_gpu ))"
if (( pi05_eval_default_total_envs > pi05_eval_expected_trajectories )); then
    pi05_eval_default_total_envs="$((
        (pi05_eval_expected_trajectories / pi05_eval_gpu_count) * pi05_eval_gpu_count
    ))"
fi
if (( pi05_eval_default_total_envs == 0 )); then
    echo "The selected ${pi05_eval_gpu_count} GPUs exceed the ${pi05_eval_expected_trajectories} requested trajectories; select fewer GPUs." >&2
    exit 2
fi
pi05_eval_total_envs="${RLINF_PI05_FEWSHOT_EVAL_TOTAL_ENVS:-${pi05_eval_default_total_envs}}"
if [[ ! "${pi05_eval_total_envs}" =~ ^[1-9][0-9]*$ ]]; then
    echo "RLINF_PI05_FEWSHOT_EVAL_TOTAL_ENVS must be positive." >&2
    exit 2
fi
if (( pi05_eval_total_envs > pi05_eval_expected_trajectories )); then
    echo "Total envs (${pi05_eval_total_envs}) cannot exceed trajectories (${pi05_eval_expected_trajectories})." >&2
    exit 2
fi
if (( pi05_eval_total_envs % pi05_eval_gpu_count != 0 )); then
    echo "Total envs (${pi05_eval_total_envs}) must be divisible by GPU count (${pi05_eval_gpu_count})." >&2
    exit 2
fi

export RLINF_PI05_FEWSHOT_INITIAL_MODEL_PATH="${RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT}/global_step_${pi05_eval_steps[0]}/actor"

pi05_eval_suite_csv="${RLINF_PI05_FEWSHOT_EVAL_SUITES:-libero_spatial,libero_object,libero_goal,libero_10}"
IFS=',' read -r -a pi05_eval_suite_candidates <<< "${pi05_eval_suite_csv}"
declare -A pi05_eval_seen_suites=()
pi05_eval_suites=()
for pi05_eval_suite_raw in "${pi05_eval_suite_candidates[@]}"; do
    pi05_eval_suite="${pi05_eval_suite_raw//[[:space:]]/}"
    case "${pi05_eval_suite}" in
        libero_spatial|libero_object|libero_goal|libero_10) ;;
        *)
            echo "Unsupported suite: ${pi05_eval_suite_raw}" >&2
            exit 2
            ;;
    esac
    if [[ -n "${pi05_eval_seen_suites[${pi05_eval_suite}]:-}" ]]; then
        echo "Duplicate suite: ${pi05_eval_suite}" >&2
        exit 2
    fi
    pi05_eval_seen_suites["${pi05_eval_suite}"]=1
    pi05_eval_suites+=("${pi05_eval_suite}")
done
if (( ${#pi05_eval_suites[@]} == 0 )); then
    echo "At least one LIBERO suite is required." >&2
    exit 2
fi
export RLINF_PI05_FEWSHOT_EVAL_SUITES="$(IFS=,; echo "${pi05_eval_suites[*]}")"

pi05_eval_root="${RLINF_PI05_FEWSHOT_EVAL_ROOT:-${pi05_eval_repo_path}/results/pi05_libero_four_suite_fewshot_eval/${pi05_eval_run_name}}"
mkdir -p "${pi05_eval_root}"
exec > >(tee -a "${pi05_eval_root}/controller.log") 2>&1

echo "PI0.5 local LIBERO evaluation: ${pi05_eval_run_name}"
echo "Checkpoint root: ${RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT}"
echo "Checkpoint steps: ${RLINF_PI05_FEWSHOT_EVAL_STEPS}"
echo "Norm stats: ${RLINF_PI05_FEWSHOT_NORM_STATS}"
echo "Suites: ${RLINF_PI05_FEWSHOT_EVAL_SUITES}"
echo "GPUs: ${RLINF_PI05_FEWSHOT_EVAL_GPU_IDS}"
echo "EGL environment: ${pi05_eval_egl_env:-system default}"
echo "Placement: env=${RLINF_PI05_FEWSHOT_EVAL_ENV_ACCELERATORS}; rollout=${RLINF_PI05_FEWSHOT_EVAL_ROLLOUT_ACCELERATORS}"
echo "Balanced protocol: ${pi05_eval_episodes_per_task} episodes/task, ${pi05_eval_expected_trajectories} trajectories/suite, ${pi05_eval_total_envs} parallel envs"
echo "Evaluation root: ${pi05_eval_root}"

if [[ ! -s "${RLINF_PI05_FEWSHOT_NORM_STATS}" ]]; then
    echo "Missing norm statistics: ${RLINF_PI05_FEWSHOT_NORM_STATS}" >&2
    exit 1
fi
if [[ ! -s "${OPENPI_DATA_HOME}/big_vision/paligemma_tokenizer.model" ]]; then
    echo "Missing local Paligemma tokenizer under ${OPENPI_DATA_HOME}." >&2
    exit 1
fi

pi05_eval_dry_run="${RLINF_PI05_FEWSHOT_EVAL_DRY_RUN:-0}"
if [[ "${pi05_eval_dry_run}" != 0 && "${pi05_eval_dry_run}" != 1 ]]; then
    echo "RLINF_PI05_FEWSHOT_EVAL_DRY_RUN must be 0 or 1." >&2
    exit 2
fi
if [[ "${pi05_eval_dry_run}" == 1 ]]; then
    echo "Dry-run preflight passed; Ray and evaluation workers were not started."
    exit 0
fi
rm -f -- "${pi05_eval_root}/RUN_COMPLETED"

# Each suite gets a fresh Ray runtime. The prior implementation reused one
# runtime across suites, while in-flight Env workers from the previous suite
# could remain alive for minutes and collide with the next suite's collective
# groups. Unique group names provide an additional boundary within a runtime.
pi05_eval_ray_temp_dir=""
pi05_eval_ray_running=0
stop_pi05_eval_ray() {
    if [[ "${pi05_eval_ray_running}" == 1 ]]; then
        ray stop >/dev/null 2>&1 || true
        if ray status >/dev/null 2>&1; then
            ray stop --force >/dev/null 2>&1 || true
        fi
        pi05_eval_ray_running=0
    fi
    if [[ "${pi05_eval_ray_temp_dir}" == /tmp/rlinf-pi05-local-eval-ray.* ]]; then
        rm -rf -- "${pi05_eval_ray_temp_dir}"
    fi
    pi05_eval_ray_temp_dir=""
    if ray status >/dev/null 2>&1; then
        echo "Ray runtime is still active after suite cleanup." >&2
        return 1
    fi
}
cleanup_pi05_eval_ray() {
    stop_pi05_eval_ray || true
}
start_pi05_eval_ray() {
    if ray status >/dev/null 2>&1; then
        echo "An active Ray cluster already exists. Stop the previous owned job before evaluation." >&2
        return 1
    fi
    pi05_eval_ray_temp_dir="$(mktemp -d /tmp/rlinf-pi05-local-eval-ray.XXXXXX)"
    pi05_eval_ray_running=1
    ray start \
        --head \
        --port="${RLINF_PI05_FEWSHOT_EVAL_RAY_PORT:-6379}" \
        --object-store-memory="${RLINF_PI05_FEWSHOT_EVAL_OBJECT_STORE_BYTES:-4294967296}" \
        --temp-dir="${pi05_eval_ray_temp_dir}" \
        --include-dashboard=false
}
trap cleanup_pi05_eval_ray EXIT

pi05_eval_group_run="${pi05_eval_run_name//[^[:alnum:]_]/_}"
for pi05_eval_suite in "${pi05_eval_suites[@]}"; do
    export RLINF_PI05_FEWSHOT_EVAL_SUITE="${pi05_eval_suite}"
    export RLINF_PI05_FEWSHOT_EVAL_SUITE_DIR="${pi05_eval_root}/${pi05_eval_suite}"
    mkdir -p "${RLINF_PI05_FEWSHOT_EVAL_SUITE_DIR}"
    pi05_eval_group_suffix="${pi05_eval_group_run}_${pi05_eval_suite}_$$"
    start_pi05_eval_ray

    echo "[$(date --iso-8601=seconds)] Starting or resuming suite ${pi05_eval_suite}"
    pi05_eval_cmd=(
        python "${pi05_eval_script_dir}/eval_pi05_fewshot_sweep.py"
        --config-path "${pi05_eval_script_dir}/libero/pi05_fewshot_eval"
        --config-name "${pi05_eval_suite}"
        "env.eval.episodes_per_task=${pi05_eval_episodes_per_task}"
        "env.eval.total_num_envs=${pi05_eval_total_envs}"
        "env.group_name=Pi05FewShotEvalEnvGroup_${pi05_eval_group_suffix}"
        "rollout.group_name=Pi05FewShotEvalRolloutGroup_${pi05_eval_group_suffix}"
    )
    printf 'Command:'
    printf ' %q' "${pi05_eval_cmd[@]}"
    printf '\n'
    if "${pi05_eval_cmd[@]}" 2>&1 | tee -a "${RLINF_PI05_FEWSHOT_EVAL_SUITE_DIR}/sweep.log"; then
        stop_pi05_eval_ray
        echo "[$(date --iso-8601=seconds)] Completed suite ${pi05_eval_suite}"
    else
        pi05_eval_status="${PIPESTATUS[0]}"
        stop_pi05_eval_ray || true
        python "${pi05_eval_script_dir}/summarize_pi05_fewshot_eval.py" "${pi05_eval_root}" || true
        echo "Suite ${pi05_eval_suite} failed with exit ${pi05_eval_status}." >&2
        exit "${pi05_eval_status}"
    fi
    python "${pi05_eval_script_dir}/summarize_pi05_fewshot_eval.py" "${pi05_eval_root}"
done

python "${pi05_eval_script_dir}/summarize_pi05_fewshot_eval.py" "${pi05_eval_root}"
pi05_eval_expected_count="$(( ${#pi05_eval_steps[@]} * ${#pi05_eval_suites[@]} ))"
pi05_eval_completed_count=0
for pi05_eval_suite in "${pi05_eval_suites[@]}"; do
    for pi05_eval_step in "${pi05_eval_steps[@]}"; do
        pi05_eval_target_dir="${pi05_eval_root}/${pi05_eval_suite}/global_step_${pi05_eval_step}"
        if [[ ! -f "${pi05_eval_target_dir}/COMPLETED" ]]; then
            echo "Missing completion marker: ${pi05_eval_target_dir}/COMPLETED" >&2
            continue
        fi
        if [[ ! -s "${pi05_eval_target_dir}/task_success_rates.csv" ]]; then
            echo "Missing per-task report: ${pi05_eval_target_dir}/task_success_rates.csv" >&2
            continue
        fi
        pi05_eval_task_row_count="$(
            sed -n '2,$p' "${pi05_eval_target_dir}/task_success_rates.csv" | wc -l
        )"
        if [[ "${pi05_eval_task_row_count}" -ne 10 ]]; then
            echo "Expected 10 task rows in ${pi05_eval_target_dir}/task_success_rates.csv, found ${pi05_eval_task_row_count}." >&2
            continue
        fi
        pi05_eval_completed_count="$(( pi05_eval_completed_count + 1 ))"
    done
done
if [[ "${pi05_eval_completed_count}" -ne "${pi05_eval_expected_count}" ]]; then
    echo "Expected ${pi05_eval_expected_count} completed evaluations, found ${pi05_eval_completed_count}." >&2
    exit 1
fi
echo "All ${pi05_eval_expected_count} selected evaluations completed."

mapfile -t pi05_eval_all_steps < <(
    find "${RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT}" \
        -mindepth 1 -maxdepth 1 -type d -name 'global_step_*' \
        -printf '%f\n' \
        | sed -n 's/^global_step_\([0-9][0-9]*\)$/\1/p' \
        | sort -n
)
pi05_eval_all_suites=(libero_spatial libero_object libero_goal libero_10)
pi05_eval_full_expected_count="$(( ${#pi05_eval_all_steps[@]} * ${#pi05_eval_all_suites[@]} ))"
pi05_eval_full_completed_count=0
for pi05_eval_suite in "${pi05_eval_all_suites[@]}"; do
    for pi05_eval_step in "${pi05_eval_all_steps[@]}"; do
        pi05_eval_target_dir="${pi05_eval_root}/${pi05_eval_suite}/global_step_${pi05_eval_step}"
        if [[ -f "${pi05_eval_target_dir}/COMPLETED" && -s "${pi05_eval_target_dir}/task_success_rates.csv" ]]; then
            pi05_eval_task_row_count="$(
                sed -n '2,$p' "${pi05_eval_target_dir}/task_success_rates.csv" | wc -l
            )"
            if [[ "${pi05_eval_task_row_count}" -eq 10 ]]; then
                pi05_eval_full_completed_count="$(( pi05_eval_full_completed_count + 1 ))"
            fi
        fi
    done
done
if [[ "${pi05_eval_full_completed_count}" -eq "${pi05_eval_full_expected_count}" ]]; then
    touch "${pi05_eval_root}/RUN_COMPLETED"
    echo "Full run complete: ${pi05_eval_full_completed_count}/${pi05_eval_full_expected_count}."
else
    rm -f -- "${pi05_eval_root}/RUN_COMPLETED"
    echo "Full run remains incomplete: ${pi05_eval_full_completed_count}/${pi05_eval_full_expected_count}."
fi
echo "Suite summary: ${pi05_eval_root}/summary.csv"
echo "Per-task report: ${pi05_eval_root}/task_success_rates.csv"
