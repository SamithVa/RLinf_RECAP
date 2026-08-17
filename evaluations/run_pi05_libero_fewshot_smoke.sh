#!/usr/bin/env bash

set -euo pipefail

"$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/../.venv/bin/python" - <<'PY'
import sys

if sys.version_info < (3, 11):
    raise SystemExit("PI0.5 smoke evaluation requires Python 3.11+")
PY

smoke_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
smoke_repo_path="$(cd "${smoke_script_dir}/.." && pwd)"
smoke_venv_path="${smoke_repo_path}/.venv"
source "${smoke_venv_path}/bin/activate"

smoke_egl_env="${RLINF_NVIDIA_EGL_ENV:-/private/nvidia-egl/570.172.08/env.sh}"
if [[ ! -f "${smoke_egl_env}" ]]; then
    echo "Missing NVIDIA EGL environment file: ${smoke_egl_env}" >&2
    exit 1
fi
source "${smoke_egl_env}"

export EVALUATIONS_PATH="${smoke_script_dir}"
export REPO_PATH="${smoke_repo_path}"
export EMBODIED_PATH="${smoke_repo_path}/examples/embodiment"
export PYTHONPATH="${smoke_repo_path}:${PYTHONPATH:-}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${smoke_repo_path}/datasets/openpi}"
export HYDRA_FULL_ERROR=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export ROBOT_PLATFORM="${ROBOT_PLATFORM:-LIBERO}"
export USE_TF="${USE_TF:-0}"
export USE_FLAX="${USE_FLAX:-0}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-1}"
export RLINF_NODE_RANK="${RLINF_NODE_RANK:-0}"

export RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT="${RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT:-${smoke_repo_path}/results/pi05_libero_four_suite_fewshot/seed42_k10_10000/checkpoints}"
export RLINF_PI05_FEWSHOT_NORM_STATS="${RLINF_PI05_FEWSHOT_NORM_STATS:-${smoke_repo_path}/datasets/derived/pi05_libero_four_suite_fewshot/seed42_k10/norm_stats.json}"
export RLINF_PI05_FEWSHOT_INITIAL_MODEL_PATH="${RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT}/global_step_2000/actor"
export RLINF_PI05_FEWSHOT_EVAL_STEPS="${RLINF_PI05_FEWSHOT_EVAL_STEPS:-2000,4000,6000,8000,10000}"
export RLINF_PI05_FEWSHOT_CHECKPOINT_SHARDS="${RLINF_PI05_FEWSHOT_CHECKPOINT_SHARDS:-7}"
export RLINF_PI05_FEWSHOT_EVAL_SUITE="libero_spatial"
export RLINF_PI05_FEWSHOT_EVAL_SUITE_DIR="${RLINF_PI05_FEWSHOT_EVAL_SUITE_DIR:-${smoke_repo_path}/results/pi05_libero_four_suite_fewshot_eval/seed42_k10_10000_smoke/libero_spatial}"
mkdir -p "${RLINF_PI05_FEWSHOT_EVAL_SUITE_DIR}"
exec > >(tee -a "${RLINF_PI05_FEWSHOT_EVAL_SUITE_DIR}/smoke.log") 2>&1

if [[ ! -s "${OPENPI_DATA_HOME}/big_vision/paligemma_tokenizer.model" ]]; then
    echo "Missing local Paligemma tokenizer under ${OPENPI_DATA_HOME}." >&2
    exit 1
fi

if ray status >/dev/null 2>&1; then
    echo "An active Ray cluster already exists; refusing to attach." >&2
    exit 1
fi

smoke_ray_temp_dir="$(mktemp -d /tmp/rlinf-pi05-fewshot-smoke-ray.XXXXXX)"
cleanup_smoke_ray() {
    ray stop >/dev/null 2>&1 || true
    if [[ "${smoke_ray_temp_dir}" == /tmp/rlinf-pi05-fewshot-smoke-ray.* ]]; then
        rm -rf -- "${smoke_ray_temp_dir}"
    fi
}
trap cleanup_smoke_ray EXIT

ray start \
    --head \
    --port="${RLINF_PI05_FEWSHOT_EVAL_RAY_PORT:-6379}" \
    --object-store-memory="${RLINF_PI05_FEWSHOT_EVAL_OBJECT_STORE_BYTES:-4294967296}" \
    --temp-dir="${smoke_ray_temp_dir}" \
    --include-dashboard=false

python "${smoke_script_dir}/eval_pi05_fewshot_sweep.py" \
    --config-path "${smoke_script_dir}/libero/pi05_fewshot_eval" \
    --config-name libero_spatial \
    runner.expected_num_trajectories=7 \
    env.eval.total_num_envs=7 \
    env.eval.max_episode_steps=1 \
    env.eval.max_steps_per_rollout_epoch=5
