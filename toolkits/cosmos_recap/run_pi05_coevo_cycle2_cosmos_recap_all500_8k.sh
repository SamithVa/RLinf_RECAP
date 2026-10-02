#!/usr/bin/env bash
# Continue the validated full-500 Cycle 2 RECAP checkpoint to step 8,000.
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_path="$(cd -- "${script_dir}/../.." && pwd -P)"
checkpoint="${repo_path}/results/pi05_coevo_cycle2_cosmos_recap_all500/cosmos_all500_recap/seed_42/pi05_coeva_libero10_cosmos_all500_recap_seed_42/checkpoints/global_step_5340"
log_dir="${repo_path}/logs/cosmos_recap/pi05_coevo_cycle2_cosmos_recap_all500_8k"
mkdir -p "${log_dir}"

while tmux has-session -t '=c2all500' 2>/dev/null; do
  echo "[wait] step-5,340 training is still running"
  sleep 60
done
if [[ ! -s "${checkpoint}/actor/model_state_dict/full_weights.pt" ]] || \
   [[ ! -d "${checkpoint}/actor/dcp_checkpoint" ]]; then
  echo "[error] step-5,340 resume checkpoint is incomplete: ${checkpoint}" >&2
  exit 1
fi

while ! nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
  | awk 'NR >= 5 && NR <= 8 { if ($1 >= 8192) busy = 1; count++ } END { exit !(count == 4 && !busy) }'; do
  echo "[wait] 8,000-step extension needs GPUs 4-7 free"
  sleep 60
done

free_gib="$(df -BG --output=avail "${repo_path}" | awk 'NR == 2 { print $1 + 0 }')"
if ((free_gib < 40)); then
  echo "[error] Need at least 40 GiB free for the final checkpoint; found ${free_gib} GiB" >&2
  exit 1
fi

export REPO_PATH="${repo_path}"
export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
export RLINF_RECAP_TRAIN_ACCELERATORS=4-7
export RAY_TMPDIR=/tmp/c2ca5008k
cd "${repo_path}"
echo "[train] extending step 5,340 to 8,000 on GPUs 4-7"
"${repo_path}/.venv/bin/python" examples/sft/train_pi05_libero10_recap_matrix.py \
  --config-name pi05_coevo_cycle2_cosmos_recap_all500_8k \
  >"${log_dir}/train.log" 2>&1
echo "[done] step-8,000 checkpoint saved"
