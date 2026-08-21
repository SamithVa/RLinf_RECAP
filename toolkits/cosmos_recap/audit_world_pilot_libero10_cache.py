#!/usr/bin/env python3

# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Audit a complete LIBERO-10 World Pilot paired cache."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rlinf.data.cosmos_recap.contracts import (
    libero10_benchmark_task_id,
    read_lerobot_v3_episodes,
)

SCHEMA = "rlinf.cosmos-world-pilot-libero.v1"
EXPECTED_EPISODES = 379
EXPECTED_FRAMES = 101_469


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    return parser.parse_args()


def _cache_path(cache_dir: Path, episode) -> Path:
    return (
        cache_dir
        / episode.suite
        / "episodes"
        / f"episode-{episode.episode_index:06d}.world-pilot.hdf5"
    )


def main() -> None:
    args = _parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve()
    episodes = sorted(
        read_lerobot_v3_episodes(dataset_dir), key=lambda episode: episode.episode_index
    )
    if len(episodes) != EXPECTED_EPISODES:
        raise ValueError(f"episode count={len(episodes)}; expected {EXPECTED_EPISODES}")
    frame_count = sum(episode.length for episode in episodes)
    if frame_count != EXPECTED_FRAMES:
        raise ValueError(f"frame count={frame_count}; expected {EXPECTED_FRAMES}")
    if {int(episode.task_id) for episode in episodes} != set(range(10)):
        raise ValueError("cache audit requires dataset task indices 0..9")

    try:
        import h5py
    except ImportError as error:  # pragma: no cover - runtime dependency
        raise RuntimeError("h5py is required to audit World Pilot cache") from error

    reports = []
    for episode in episodes:
        path = _cache_path(cache_dir, episode)
        if not path.is_file():
            raise FileNotFoundError(path)
        with h5py.File(path, "r") as cache:
            if str(cache.attrs.get("schema_version", "")) != SCHEMA:
                raise ValueError(f"{path}: wrong schema")
            if any(key in cache for key in ("value", "raw_value", "cosmos_value")):
                raise ValueError(f"{path}: value field is forbidden")
            expected_attrs = {
                "suite": episode.suite,
                "episode_index": int(episode.episode_index),
                "num_frames": int(episode.length),
                "task_description": episode.task_description,
                "benchmark_task_id": libero10_benchmark_task_id(
                    episode.task_description
                ),
                "dataset_task_index": int(episode.task_id),
                "cosmos_denoising_steps": 5,
                "cosmos_action_horizon": 16,
                "cosmos_action_dim": 7,
                "cosmos_action_representation": "minmax_normalized_minus1_plus1",
                "cosmos_action_frequency_hz": 20.0,
                "camera_view_order": "wrist,primary",
            }
            for key, expected in expected_attrs.items():
                if cache.attrs.get(key) != expected:
                    raise ValueError(
                        f"{path}: {key}={cache.attrs.get(key)!r}; expected {expected!r}"
                    )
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
                    raise ValueError(f"{path}: {key} shape={actual}; expected {shape}")
            if not np.asarray(cache["completed"], dtype=np.bool_).all():
                raise ValueError(f"{path}: cache is incomplete")
            if not np.array_equal(
                np.asarray(cache["frame_index"], dtype=np.int64),
                np.arange(episode.length, dtype=np.int64),
            ):
                raise ValueError(f"{path}: frame_index is not contiguous")
            if not np.isfinite(cache["future_visual_latent"][:]).all():
                raise ValueError(f"{path}: latent contains non-finite values")
            if not np.isfinite(cache["anticipated_action_raw"][:]).all():
                raise ValueError(f"{path}: action contains non-finite values")
        reports.append({"episode_id": episode.episode_index, "frames": episode.length})

    print(
        json.dumps(
            {
                "schema_version": SCHEMA,
                "episode_count": len(reports),
                "frame_count": sum(item["frames"] for item in reports),
                "task_ids": list(range(10)),
                "cache_dir": str(cache_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
