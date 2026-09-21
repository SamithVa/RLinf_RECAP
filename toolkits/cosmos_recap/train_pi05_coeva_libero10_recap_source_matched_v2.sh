#!/usr/bin/env bash

# Train matched self-rollout and Cosmos-rollout RECAP arms sequentially.

set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_path="$(cd -- "${script_dir}/../.." && pwd -P)"
python_bin="${RLINF_PYTHON_BIN:-${repo_path}/.venv/bin/python}"
artifact_root="${RLINF_COEVA_RECAP_SOURCE_DATA_ROOT:-${repo_path}/datasets/derived/pi05_coeva_libero10_recap_source_matched_v2}"

export REPO_PATH="${repo_path}"
export PYTHONPATH="${repo_path}:${PYTHONPATH:-}"
export RLINF_RECAP_TRAIN_ACCELERATORS="${RLINF_RECAP_TRAIN_ACCELERATORS:-0-3}"

ARTIFACT_ROOT="${artifact_root}" "${python_bin}" - <<'PY'
import json
import math
import os
from collections import defaultdict
from pathlib import Path

root = Path(os.environ["ARTIFACT_ROOT"])
for source, frames in (("self", 113920), ("cosmos", 96338)):
    path = root / f"{source}_advantages/manifest_recap_n16_evo_cfail1_q40_exact_all.json"
    manifest = json.loads(path.read_text())
    assert manifest["status"] == "passed", (source, manifest.get("status"))
    assert manifest["counts"]["episodes"] == 353
    assert manifest["counts"]["success_episodes"] == 283
    assert manifest["counts"]["failure_episodes"] == 70
    assert manifest["counts"]["frames"] == frames
    params = manifest["parameters"]
    assert params["lookahead"] == 16
    assert params["target_scheme"] == "evo_task_relative"
    assert params["threshold_tie_policy"] == "exact"
    assert params["threshold_population"] == "all"
    failed_frames = defaultdict(int)
    failed_positive = defaultdict(int)
    for episode in manifest["episodes"]:
        if episode["success"]:
            assert episode["positive_frames"] == episode["frames"]
            continue
        task_id = int(episode["task_id"])
        failed_frames[task_id] += int(episode["frames"])
        failed_positive[task_id] += int(episode["positive_frames"])
    for task_id in range(10):
        expected = math.ceil(0.4 * failed_frames[task_id])
        assert failed_positive[task_id] == expected, (
            source, task_id, failed_positive[task_id], expected
        )
print("Matched RECAP advantage manifests passed.")
PY

cd "${repo_path}"
for arm in self cosmos; do
  export RAY_TMPDIR="/tmp/ray_pi05_coeva_recap_source_${arm}"
  "${python_bin}" examples/sft/train_pi05_libero10_recap_matrix.py \
    --config-name "pi05_coeva_libero10_recap_source_matched_${arm}"
done
