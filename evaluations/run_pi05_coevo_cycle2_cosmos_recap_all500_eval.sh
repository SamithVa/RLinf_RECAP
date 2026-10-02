#!/usr/bin/env bash
# Wait for the full-500 Cycle 2 checkpoint, then evaluate it on LIBERO-10.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_path="$(dirname "${script_dir}")"
checkpoint="${repo_path}/results/pi05_coevo_cycle2_cosmos_recap_all500/cosmos_all500_recap/seed_42/pi05_coeva_libero10_cosmos_all500_recap_seed_42/checkpoints/global_step_5340/actor/model_state_dict/full_weights.pt"
container="egl_docker"

while tmux has-session -t '=c2all500' 2>/dev/null; do
  echo "[wait] full-500 training is still running"
  sleep 60
done
if [[ ! -s "${checkpoint}" ]]; then
  echo "[error] training ended without the final checkpoint: ${checkpoint}" >&2
  exit 1
fi

while ! nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
  | awk 'NR <= 4 { if ($1 >= 8192) busy = 1; count++ } END { exit !(count == 4 && !busy) }'; do
  echo "[wait] evaluation needs GPUs 0-3 free"
  sleep 60
done

if [[ "$(docker inspect -f '{{.State.Running}}' "${container}")" != true ]]; then
  echo "[error] ${container} is not running" >&2
  exit 1
fi

# The EGL image needs the Cosmos venv CUDA libraries in the linker cache.
docker exec -u root "${container}" bash -lc '
  find /home/data/wanshan/workspace/vla/starVLA_pi05/cosmos-policy/.venv/lib/python3.10/site-packages/nvidia \
    -mindepth 2 -maxdepth 2 -type d -name lib -print0 | xargs -0 ldconfig
'
docker exec -u 1022:1022 "${container}" \
  /home/data/wanshan/workspace/vla/starVLA_pi05/cosmos-policy/.venv/bin/python \
  -c 'import transformer_engine; print("transformer_engine import OK")'

docker exec -u 1022:1022 -w "${repo_path}" \
  -e "RLINF_RECAP_EVAL_COSMOS_CONFIG=pi05_coevo_cycle2_cosmos_recap_all500" \
  -e "RLINF_RECAP_EVAL_ARMS=cosmos" \
  -e "RLINF_RECAP_EVAL_SEEDS=195,196,197,198" \
  -e "RLINF_RECAP_EVAL_ACCELERATORS=0-3" \
  -e "RLINF_RECAP_SOURCE_EVAL_ROOT=${repo_path}/results/pi05_coevo_cycle2_cosmos_recap_all500_eval" \
  -e "COSMOS_POLICY_DIR=/home/data/wanshan/world_model_data/models/models--nvidia--Cosmos-Policy-LIBERO-Predict2-2B/snapshots/cb689ec0e3347c13667d70a78a3447388f5c3bb8" \
  -e "COSMOS_BASE_MODEL_DIR=/home/data/wanshan/world_model_data/models/models--nvidia--Cosmos-Predict2-2B-Video2World/snapshots/f50c09f5d8ab133a90cac3f4886a6471e9ba3f18" \
  -e "COSMOS_PYTHON=/home/data/wanshan/workspace/vla/starVLA_pi05/cosmos-policy/.venv/bin/python" \
  -e "RAY_TMPDIR=/tmp/c2ca500eval" \
  "${container}" bash evaluations/run_pi05_coeva_libero10_recap_source_matched_v2.sh
