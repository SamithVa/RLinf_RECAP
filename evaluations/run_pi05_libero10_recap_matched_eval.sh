#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${script_dir}/../env.sh"

cd "${REPO_PATH}"
export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export RLINF_TEACHER_EVAL_ACCELERATORS="${RLINF_TEACHER_EVAL_ACCELERATORS:-0-3}"
export RAY_TMPDIR="/tmp/recap_eval_${BASHPID}"

for config in \
  pi05_libero10_recap_matched_cosmos \
  pi05_libero10_recap_matched_self; do
  "${RLINF_PYTHON_BIN}" evaluations/eval_pi05_libero10_world_pilot.py \
    --config-name "${config}" \
    env.eval.total_num_envs=16 \
    env.eval.max_steps_per_rollout_epoch=17168
done
