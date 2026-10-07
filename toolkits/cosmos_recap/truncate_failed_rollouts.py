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

"""Truncate failed rollouts to reference failure lengths, reusing Cosmos caches.

Self-rollout failures run to the environment timeout, so they are much longer
than the failures in the Cosmos-Policy dataset. This tool writes a new source
and cache pair in which every failed episode keeps only its first ``L_t``
frames, where ``L_t`` is the median failure length of task ``t`` in a reference
advantage manifest. Successful episodes are symlinked unchanged.

Cosmos values and latents are computed per frame, so truncated caches are exact
prefixes of the original caches. Every cache is rewritten because its
``dataset_fingerprint`` attribute depends on all source file sizes.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from rlinf.data.cosmos_recap import (  # noqa: E402
    cosmos_rollout_cache_path,
    cosmos_rollout_fingerprint,
    read_cosmos_rollout_episodes,
    validate_cosmos_rollout_cache,
)

FRAME_DATASETS = ("actions", "primary_images_jpeg", "proprio", "wrist_images_jpeg")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument(
        "--reference-manifest",
        type=Path,
        required=True,
        help="Advantage manifest whose per-task median failure length is the target.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite", default="libero_10")
    return parser.parse_args()


def target_lengths(reference_manifest: Path) -> dict[int, int]:
    """Return the median failed-episode length for each reference task."""

    lengths: dict[int, list[int]] = collections.defaultdict(list)
    for row in json.loads(reference_manifest.read_text())["episodes"]:
        if not row["success"]:
            lengths[int(row["task_id"])].append(int(row["num_frames"]))
    return {task: int(np.median(values)) for task, values in lengths.items()}


def copy_prefix(source: Path, destination: Path, num_frames: int) -> None:
    """Write the first ``num_frames`` frames of one rollout HDF5 file."""

    with h5py.File(source, "r") as src, h5py.File(destination, "w") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        for key in src.keys():
            if key not in FRAME_DATASETS:
                raise ValueError(f"Unexpected rollout dataset {key!r}: {source}")
            data = src[key][:num_frames]
            dst.create_dataset(key, data=data, dtype=src[key].dtype)
        dst.attrs["truncated_from_frames"] = len(src["actions"])


def write_cache(
    source_cache: Path,
    destination: Path,
    *,
    num_frames: int,
    source_episode: Path,
    fingerprint: str,
) -> None:
    """Write a cache prefix with attributes pointing at the new source."""

    with h5py.File(source_cache, "r") as src, h5py.File(destination, "w") as dst:
        for key, value in src.attrs.items():
            dst.attrs[key] = value
        for key in src.keys():
            dst.create_dataset(key, data=src[key][:num_frames], dtype=src[key].dtype)
        dst.attrs["num_frames"] = num_frames
        dst.attrs["source_episode_path"] = str(source_episode)
        dst.attrs["source_episode_size"] = source_episode.stat().st_size
        dst.attrs["dataset_fingerprint"] = fingerprint


def main() -> None:
    args = parse_args()
    source_out = args.output_dir / "source"
    cache_out = args.output_dir / "cosmos_cache"
    if source_out.exists() or cache_out.exists():
        raise FileExistsError(f"Output already exists: {args.output_dir}")
    source_out.mkdir(parents=True)
    targets = target_lengths(args.reference_manifest)
    episodes = read_cosmos_rollout_episodes(args.source_dir, suites={args.suite})

    lengths: dict[str, int] = {}
    rows = []
    for episode in episodes:
        destination = source_out / episode.path.name
        if episode.success:
            os.symlink(episode.path.resolve(), destination)
            num_frames = episode.num_frames
        else:
            num_frames = min(episode.num_frames, targets[episode.task_id])
            copy_prefix(episode.path, destination, num_frames)
        lengths[episode.path.name] = num_frames
        rows.append(
            {
                "episode": episode.path.name,
                "task_id": episode.task_id,
                "success": episode.success,
                "original_frames": episode.num_frames,
                "frames": num_frames,
            }
        )

    fingerprint = cosmos_rollout_fingerprint(source_out)
    for episode in read_cosmos_rollout_episodes(source_out, suites={args.suite}):
        original = next(e for e in episodes if e.path.name == episode.path.name)
        source_cache = cosmos_rollout_cache_path(args.cache_dir, original.path)
        destination = cosmos_rollout_cache_path(cache_out, episode.path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        write_cache(
            source_cache,
            destination,
            num_frames=lengths[episode.path.name],
            source_episode=episode.path,
            fingerprint=fingerprint,
        )
        validate_cosmos_rollout_cache(
            destination, episode=episode, dataset_fingerprint=fingerprint
        )

    failures = [row for row in rows if not row["success"]]
    manifest = {
        "suite": args.suite,
        "source_dir": str(args.source_dir),
        "cache_dir": str(args.cache_dir),
        "reference_manifest": str(args.reference_manifest),
        "target_failure_frames_per_task": {
            str(k): v for k, v in sorted(targets.items())
        },
        "dataset_fingerprint": fingerprint,
        "episodes": len(rows),
        "successes": len(rows) - len(failures),
        "failures": len(failures),
        "frames": sum(row["frames"] for row in rows),
        "original_frames": sum(row["original_frames"] for row in rows),
        "failure_frames": sum(row["frames"] for row in failures),
        "original_failure_frames": sum(row["original_frames"] for row in failures),
        "rows": rows,
    }
    (args.output_dir / "truncation_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    summary = {k: v for k, v in manifest.items() if k != "rows"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
