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

"""Merge cached rollout sources into one RECAP source/cache pair.

Each ``--part SOURCE_DIR CACHE_DIR EPISODE_OFFSET`` contributes every episode
of an already-cached source. Episodes are symlinked into ``<output>/source``
under a filename whose episode id is shifted by ``EPISODE_OFFSET`` (use 0 to
keep it), so parts with overlapping ids can be combined. Every cache is copied
with its identity and ``dataset_fingerprint`` rewritten for the merged source,
then validated.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import h5py

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from rlinf.data.cosmos_recap import (  # noqa: E402
    cosmos_rollout_cache_path,
    cosmos_rollout_fingerprint,
    read_cosmos_rollout_episodes,
    validate_cosmos_rollout_cache,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--part",
        nargs=3,
        action="append",
        required=True,
        metavar=("SOURCE_DIR", "CACHE_DIR", "EPISODE_OFFSET"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite", default="libero_10")
    return parser.parse_args()


def renamed(name: str, offset: int) -> str:
    """Shift the ``--ep=<id>`` field of a rollout filename."""

    match = re.search(r"--ep=(\d+)--", name)
    if match is None:
        raise ValueError(f"Rollout filename has no episode id: {name}")
    new_id = int(match.group(1)) + offset
    return f"{name[: match.start()]}--ep={new_id}--{name[match.end() :]}"


def main() -> None:
    args = parse_args()
    source_out = args.output_dir / "source"
    cache_out = args.output_dir / "cosmos_cache"
    if source_out.exists() or cache_out.exists():
        raise FileExistsError(f"Output already exists: {args.output_dir}")
    source_out.mkdir(parents=True)

    origin: dict[str, tuple[Path, Path]] = {}
    rows = []
    for source_dir, cache_dir, offset in args.part:
        source_dir, cache_dir = Path(source_dir), Path(cache_dir)
        for episode in read_cosmos_rollout_episodes(source_dir, suites={args.suite}):
            name = renamed(episode.path.name, int(offset))
            if name in origin:
                raise ValueError(f"Duplicate merged episode name: {name}")
            os.symlink(episode.path.resolve(), source_out / name)
            origin[name] = (
                episode.path,
                cosmos_rollout_cache_path(cache_dir, episode.path),
            )
            rows.append(
                {
                    "episode": name,
                    "source": str(episode.path.resolve()),
                    "task_id": episode.task_id,
                    "success": episode.success,
                    "frames": episode.num_frames,
                }
            )

    fingerprint = cosmos_rollout_fingerprint(source_out)
    for episode in read_cosmos_rollout_episodes(source_out, suites={args.suite}):
        _, source_cache = origin[episode.path.name]
        destination = cosmos_rollout_cache_path(cache_out, episode.path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(source_cache, "r") as src, h5py.File(destination, "w") as dst:
            for key, value in src.attrs.items():
                dst.attrs[key] = value
            for key in src.keys():
                src.copy(src[key], dst, name=key)
            dst.attrs["source_episode"] = episode.path.name
            dst.attrs["episode_id"] = episode.episode_id
            dst.attrs["source_episode_path"] = str(episode.path)
            dst.attrs["source_episode_size"] = episode.path.stat().st_size
            dst.attrs["dataset_fingerprint"] = fingerprint
        validate_cosmos_rollout_cache(
            destination, episode=episode, dataset_fingerprint=fingerprint
        )

    manifest = {
        "suite": args.suite,
        "parts": [
            {"source_dir": s, "cache_dir": c, "episode_offset": int(o)}
            for s, c, o in args.part
        ],
        "dataset_fingerprint": fingerprint,
        "episodes": len(rows),
        "successes": sum(row["success"] for row in rows),
        "failures": sum(not row["success"] for row in rows),
        "frames": sum(row["frames"] for row in rows),
        "rows": rows,
    }
    (args.output_dir / "merge_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
