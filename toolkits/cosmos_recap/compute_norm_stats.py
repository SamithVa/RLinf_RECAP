#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Compute OpenPI normalization statistics from a local LeRobot v3 suite."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from rlinf.data.cosmos_recap import compute_lerobot_v3_norm_stats


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/LIBERO_LeRobot_v3/libero_10"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/derived/cosmos_recap/libero_10/norm_stats.json"),
        help="OpenPI asset file; the filename must remain norm_stats.json.",
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        help="Full provenance output (defaults beside --output).",
    )
    parser.add_argument("--task-indices", type=int, nargs="+")
    return parser.parse_args()


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def main() -> None:
    """Compute and atomically write normalization statistics."""

    args = parse_args()
    statistics = compute_lerobot_v3_norm_stats(
        args.dataset,
        task_indices=args.task_indices,
    )
    manifest_output = args.manifest_output or args.output.with_name(
        "norm_stats.manifest.json"
    )
    _atomic_write_json(args.output, {"norm_stats": statistics["norm_stats"]})
    _atomic_write_json(manifest_output, statistics)
    print(
        f"Wrote {statistics['num_transitions']} transitions from "
        f"{statistics['num_trajectories']} episodes to {args.output}; "
        f"provenance={manifest_output}"
    )


if __name__ == "__main__":
    main()
