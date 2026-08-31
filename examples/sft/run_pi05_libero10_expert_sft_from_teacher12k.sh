#!/usr/bin/env bash

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_path="$(cd -- "${script_dir}/../.." && pwd -P)"
cd "${repo_path}"

export REPO_PATH="${repo_path}"
export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
export OPENPI_DATA_HOME="${OPENPI_DATA_HOME:-${repo_path}/model/openpi-assets/.cache/openpi}"
export RLINF_EXPERT_SFT_ACCELERATORS="${RLINF_EXPERT_SFT_ACCELERATORS:-0-3}"
export RAY_TMPDIR="/tmp/pi05_expert_sft_${BASHPID}"
export HYDRA_FULL_ERROR=1
export TOKENIZERS_PARALLELISM=false
export NCCL_SHM_DISABLE=1
export NCCL_CUMEM_ENABLE=0
export PYTHONUNBUFFERED=1
export RAY_ADDRESS=local

dataset="${RLINF_LIBERO10_EXPERT_DATASET:-${repo_path}/datasets/nvidia--LIBERO_LeRobot_v3/libero_10}"
checkpoint="${PI05_EXPERT_SFT_START_CHECKPOINT:-/home/data/wanshan/workspace/vla/starVLA_pi05/checkpoints/pi05_few_shot_teacher_12k}"
norm_stats="${repo_path}/datasets/derived/pi05_libero10_expert_sft/norm_stats.json"
cache="${RLINF_LIBERO10_EXPERT_CACHE:-${repo_path}/datasets/derived/cosmos_recap/pi05_libero10_expert_future_latent_value_chunk16_v1}"

for required in \
  "${dataset}/meta/info.json" \
  "${checkpoint}/full_weights.pt" \
  "${norm_stats}" \
  "${cache}/libero_10/episodes/episode-000000.cosmos-visual-value.hdf5"; do
  if [[ ! -s "${required}" ]]; then
    echo "Missing required expert-SFT input: ${required}" >&2
    exit 1
  fi
done

exec "${repo_path}/.venv/bin/python" \
  examples/sft/train_pi05_libero10_recap_matrix.py \
  --config-name pi05_libero10_expert_sft_from_teacher12k
