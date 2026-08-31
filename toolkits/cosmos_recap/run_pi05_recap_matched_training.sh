#!/usr/bin/env bash

# Run after all matched teacher cache shards complete. The two arms train
# sequentially so each receives the same eight GPUs and system resources.

set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd -P)"
cd "${REPO_PATH}"

export REPO_PATH
export PYTHONPATH="${REPO_PATH}:${PYTHONPATH:-}"
export RLINF_RECAP_TRAIN_ACCELERATORS=0-7

SOURCE="${REPO_PATH}/datasets/derived/pi05_libero10_recap_matched_v1/teacher_source"
CACHE="${REPO_PATH}/datasets/derived/pi05_libero10_recap_matched_v1/teacher_cache"
ADVANTAGES="${REPO_PATH}/datasets/derived/pi05_libero10_recap_matched_v1/teacher_advantages"
ADVANTAGE_MANIFEST="${ADVANTAGES}/recap_n5_q40_fail300_manifest.json"

if [[ ! -f "${ADVANTAGE_MANIFEST}" ]]; then
  "${REPO_PATH}/.venv/bin/python" \
    toolkits/cosmos_recap/compute_recap_advantages.py \
    --source-dir "${SOURCE}" \
    --cache-dir "${CACHE}" \
    --output-dir "${ADVANTAGES}" \
    --tag recap_n5_q40_fail300 \
    --suite libero_10 \
    --lookahead 5 \
    --failure-reward -300 \
    --positive-fraction 0.4 \
    --label-rule starvla \
    --seed 42 \
    --manifest "${ADVANTAGE_MANIFEST}"
fi

ADVANTAGE_MANIFEST="${ADVANTAGE_MANIFEST}" "${REPO_PATH}/.venv/bin/python" - <<'PY'
import json
import os
from pathlib import Path

manifest = json.loads(Path(os.environ["ADVANTAGE_MANIFEST"]).read_text())
expected = {"episodes": 320, "success_episodes": 205, "failure_episodes": 115}
if manifest.get("status") != "passed":
    raise SystemExit(f"Teacher RECAP labels did not pass: {manifest.get('status')}")
for key, value in expected.items():
    if manifest["counts"].get(key) != value:
        raise SystemExit(
            f"Teacher RECAP label count {key}={manifest['counts'].get(key)}; "
            f"expected {value}"
        )
print("Teacher RECAP label manifest passed.")
PY

export RAY_TMPDIR=/tmp/ray_pi05_recap_self_matched
  "${REPO_PATH}/.venv/bin/python" \
    examples/sft/train_pi05_libero10_recap_matrix.py \
  --config-name pi05_libero10_recap_matched_self

export RAY_TMPDIR=/tmp/ray_pi05_recap_cosmos_matched
  "${REPO_PATH}/.venv/bin/python" \
    examples/sft/train_pi05_libero10_recap_matrix.py \
  --config-name pi05_libero10_recap_matched_cosmos
