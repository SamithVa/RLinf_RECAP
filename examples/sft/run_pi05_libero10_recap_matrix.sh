#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${script_dir}/../../env.sh"

cd "${REPO_PATH}"
export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"

output_root="${REPO_PATH}/results/pi05_libero10_recap_matrix_q40_bs32_ep3_from6000_v1"
for arm in e0 e1 e2 e3 e4; do
  "${RLINF_PYTHON_BIN}" examples/sft/train_pi05_libero10_recap_matrix.py \
    --config-name "pi05_libero10_recap_${arm}" \
    "experiment.output_root=${output_root}"
done
