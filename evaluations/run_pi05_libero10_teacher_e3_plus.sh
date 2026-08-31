#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${script_dir}/../env.sh"

cd "${REPO_PATH}"
export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export MUJOCO_GL="egl"
export PYOPENGL_PLATFORM="egl"
export RLINF_TEACHER_EVAL_ACCELERATORS="${RLINF_TEACHER_EVAL_ACCELERATORS:-0-7}"

exec "${RLINF_PYTHON_BIN}" evaluations/eval_pi05_libero10_world_pilot.py \
  --config-name pi05_libero10_teacher_e3_plus "$@"
