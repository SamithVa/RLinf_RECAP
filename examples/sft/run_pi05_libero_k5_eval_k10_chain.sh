#!/usr/bin/env bash

set -euo pipefail

pi05_chain_script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pi05_chain_repo_path="$(cd "${pi05_chain_script_dir}/../.." && pwd)"
pi05_chain_log_dir="${pi05_chain_repo_path}/logs/pi05_libero_four_suite_fewshot"
pi05_chain_state_dir="${pi05_chain_repo_path}/results/pi05_libero_four_suite_fewshot_eval"
mkdir -p "${pi05_chain_log_dir}" "${pi05_chain_state_dir}"

exec > >(tee -a "${pi05_chain_log_dir}/k10_10000_train_eval_chain.log") 2>&1

echo "[$(date --iso-8601=seconds)] Starting K10/10k training -> evaluation chain"
rm -f -- "${pi05_chain_state_dir}/K10_10000_CHAIN_FAILED" "${pi05_chain_state_dir}/K10_10000_CHAIN_COMPLETED"

on_pi05_chain_error() {
    pi05_chain_status="$?"
    touch "${pi05_chain_state_dir}/K10_10000_CHAIN_FAILED"
    echo "[$(date --iso-8601=seconds)] Chain failed with exit ${pi05_chain_status}." >&2
    exit "${pi05_chain_status}"
}
trap on_pi05_chain_error ERR

"${pi05_chain_script_dir}/run_pi05_libero_four_suite_fewshot.sh" 10
"${pi05_chain_repo_path}/evaluations/run_pi05_libero_fewshot_eval.sh" seed42_k10_10000

trap - ERR
touch "${pi05_chain_state_dir}/K10_10000_CHAIN_COMPLETED"
echo "[$(date --iso-8601=seconds)] K10/10k chain completed"
