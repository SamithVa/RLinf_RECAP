#!/usr/bin/env bash
# Evaluate the Cycle 2 self-rollout RECAP run with pi*0.6 labels: Self 353 plus 20 student-only successes on tasks 8-9 (control for the HIL arm).
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_path="$(dirname "${script_dir}")"
checkpoint="${repo_path}/results/pi05_coevo_cycle2_self_recap_ctrl20_pi06/cycle2_self_rollout_recap_ctrl20_pi06/seed_42/pi05_coeva_libero10_cycle2_self_rollout_recap_ctrl20_pi06_seed_42/checkpoints/global_step_5340/actor/model_state_dict/full_weights.pt"
# egl_docker is bound to host GPUs 0-3 (ranks 0-3).
container="${RLINF_RECAP_EVAL_CONTAINER:-egl_docker}"
accelerators="${RLINF_RECAP_EVAL_ACCELERATORS:-0-1}"

if [[ ! -s "${checkpoint}" ]]; then
  echo "[error] missing final checkpoint: ${checkpoint}" >&2
  exit 1
fi
if [[ "$(docker inspect -f '{{.State.Running}}' "${container}")" != true ]]; then
  echo "[error] ${container} is not running" >&2
  exit 1
fi

# The EGL image needs the Cosmos venv CUDA libraries in the linker cache.
docker exec -u root "${container}" bash -lc '
  find /home/data/wanshan/workspace/vla/starVLA_pi05/cosmos-policy/.venv/lib/python3.10/site-packages/nvidia \
    -mindepth 2 -maxdepth 2 -type d -name lib -print0 | xargs -0 ldconfig
'

# All 32 environments are split across the selected ranks (16 each on two GPUs).
docker exec -u 1022:1022 -w "${repo_path}" \
  -e "RLINF_RECAP_EVAL_SELF_CONFIG=pi05_coevo_cycle2_self_recap_ctrl20_pi06" \
  -e "RLINF_RECAP_EVAL_ARMS=self" \
  -e "RLINF_RECAP_EVAL_SEEDS=${RLINF_RECAP_EVAL_SEEDS:-195,196,197,198}" \
  -e "RLINF_RECAP_EVAL_ACCELERATORS=${accelerators}" \
  -e "RLINF_RECAP_EVAL_TIMEOUT_SECONDS=14400" \
  -e "RLINF_RECAP_SOURCE_EVAL_ROOT=${repo_path}/results/pi05_coevo_cycle2_self_recap_ctrl20_pi06_eval" \
  -e "COSMOS_POLICY_DIR=/home/data/wanshan/world_model_data/models/models--nvidia--Cosmos-Policy-LIBERO-Predict2-2B/snapshots/cb689ec0e3347c13667d70a78a3447388f5c3bb8" \
  -e "COSMOS_BASE_MODEL_DIR=/home/data/wanshan/world_model_data/models/models--nvidia--Cosmos-Predict2-2B-Video2World/snapshots/f50c09f5d8ab133a90cac3f4886a6471e9ba3f18" \
  -e "COSMOS_PYTHON=/home/data/wanshan/workspace/vla/starVLA_pi05/cosmos-policy/.venv/bin/python" \
  -e "RAY_TMPDIR=${RAY_TMPDIR:-/tmp/c2ctrl20_pi06eval}" \
  "${container}" bash evaluations/run_pi05_coeva_libero10_recap_source_matched_v2.sh
