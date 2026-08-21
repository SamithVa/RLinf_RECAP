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

"""Audit a task-7 World Pilot paired cache against the locked data contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rlinf.data.cosmos_recap.contracts import (
    normalize_task_description,
    read_lerobot_v3_episodes,
)

SCHEMA = "rlinf.cosmos-world-pilot-libero.v1"
TASK_DESCRIPTION = "put both the alphabet soup and the cream cheese box in the basket"
EPISODE_IDS = (
    7,
    9,
    25,
    29,
    30,
    41,
    63,
    74,
    82,
    83,
    96,
    98,
    124,
    135,
    148,
    160,
    161,
    163,
    171,
    174,
    188,
    195,
    196,
    205,
    208,
    221,
    222,
    223,
    237,
    246,
    250,
    256,
    265,
    266,
    275,
    281,
    286,
    289,
    293,
    297,
    318,
    331,
    373,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    return parser.parse_args()


def _cache_path(cache_dir: Path, episode_id: int) -> Path:
    return (
        cache_dir
        / "libero_10"
        / "episodes"
        / f"episode-{episode_id:06d}.world-pilot.hdf5"
    )


def main() -> None:
    args = _parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    episodes = read_lerobot_v3_episodes(dataset_dir)
    selected = {
        episode.episode_index: episode
        for episode in episodes
        if normalize_task_description(episode.task_description)
        == normalize_task_description(TASK_DESCRIPTION)
    }
    if tuple(sorted(selected)) != EPISODE_IDS:
        raise ValueError(
            "Dataset task selection does not match the 43-episode contract"
        )

    try:
        import h5py
    except ImportError as error:  # pragma: no cover - environment dependency
        raise RuntimeError("h5py is required to audit the World Pilot cache") from error

    reports = []
    for episode_id in EPISODE_IDS:
        episode = selected[episode_id]
        path = _cache_path(cache_dir, episode_id)
        if not path.is_file():
            raise FileNotFoundError(f"Missing paired cache file: {path}")
        with h5py.File(path, "r") as cache:
            if str(cache.attrs.get("schema_version", "")) != SCHEMA:
                raise ValueError(f"{path}: schema_version is not {SCHEMA!r}")
            forbidden = sorted(
                key for key in ("value", "raw_value", "cosmos_value") if key in cache
            )
            if forbidden:
                raise ValueError(
                    f"{path}: World Pilot paired cache must not contain value fields: {forbidden}"
                )
            expected_attrs = {
                "benchmark_task_id": 7,
                "dataset_task_index": 9,
                "episode_index": episode_id,
                "task_description": TASK_DESCRIPTION,
                "cosmos_action_horizon": 16,
                "cosmos_denoising_steps": 5,
            }
            for key, expected in expected_attrs.items():
                actual = cache.attrs.get(key)
                if actual != expected:
                    raise ValueError(f"{path}: {key}={actual!r}; expected {expected!r}")
            expected_shapes = {
                "future_visual_latent": (episode.length, 16, 2, 28, 28),
                "anticipated_action_raw": (episode.length, 16, 7),
                "sample_seed": (episode.length,),
                "frame_index": (episode.length,),
                "completed": (episode.length,),
            }
            for key, shape in expected_shapes.items():
                if key not in cache or tuple(cache[key].shape) != shape:
                    actual = tuple(cache[key].shape) if key in cache else None
                    raise ValueError(f"{path}: {key} shape {actual}; expected {shape}")
            completed = np.asarray(cache["completed"], dtype=np.bool_)
            if not completed.all():
                raise ValueError(f"{path}: incomplete paired outputs")
            if not np.array_equal(cache["frame_index"], np.arange(episode.length)):
                raise ValueError(f"{path}: frame_index is not contiguous")
            if not np.isfinite(cache["future_visual_latent"][:]).all():
                raise ValueError(
                    f"{path}: future_visual_latent contains non-finite values"
                )
            if not np.isfinite(cache["anticipated_action_raw"][:]).all():
                raise ValueError(
                    f"{path}: anticipated_action_raw contains non-finite values"
                )
        reports.append(
            {"episode_id": episode_id, "frames": episode.length, "path": str(path)}
        )

    print(
        json.dumps(
            {
                "schema_version": SCHEMA,
                "episode_count": len(reports),
                "frame_count": sum(item["frames"] for item in reports),
                "episodes": reports,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
