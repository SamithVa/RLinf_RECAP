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

"""Offline paired World Pilot cache generation using the old Cosmos IPC path."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .cache import stable_sample_seed
from .contracts import LeRobotV3Episode, libero10_benchmark_task_id
from .cosmos_subprocess import CosmosValueSubprocessClient
from .lerobot_io import PackedLeRobotV3FrameReader, read_openpi_episode_states
from .libero import cosmos_proprio_from_openpi_state

SCHEMA = "rlinf.cosmos-world-pilot-libero.v1"


def _cache_path(cache_dir: Path, episode: LeRobotV3Episode, *, partial: bool) -> Path:
    suffix = ".partial.hdf5" if partial else ".world-pilot.hdf5"
    return (
        cache_dir
        / episode.suite
        / "episodes"
        / f"episode-{episode.episode_index:06d}{suffix}"
    )


def _cosmos_config(
    cosmos_checkpoint: Path | None, num_denoising_steps: int
) -> dict[str, Any]:
    repo_root = (
        Path(os.environ.get("REPO_PATH", str(Path(__file__).resolve().parents[3])))
        .expanduser()
        .resolve()
    )
    policy_dir = os.environ.get(
        "COSMOS_POLICY_DIR",
        str(repo_root / "model/Cosmos-Policy-LIBERO-Predict2-2B"),
    )
    if cosmos_checkpoint is not None:
        candidate = cosmos_checkpoint.expanduser().resolve()
        policy_dir = str(candidate if candidate.is_dir() else candidate.parent)
    config = {
        "policy_dir": policy_dir,
        "base_model_dir": os.environ.get(
            "COSMOS_BASE_MODEL_DIR",
            str(repo_root / "model/Cosmos-Predict2-2B-Video2World"),
        ),
        "python_interpreter_path": os.environ.get(
            "COSMOS_PYTHON", str(repo_root / ".venv/cosmos/bin/python")
        ),
        "num_denoising_steps": int(num_denoising_steps),
        "deterministic_tokenizer": True,
        "startup_timeout_seconds": float(
            os.environ.get("COSMOS_STARTUP_TIMEOUT_SECONDS", "240")
        ),
        "request_timeout_seconds": float(
            os.environ.get("COSMOS_REQUEST_TIMEOUT_SECONDS", "600")
        ),
    }
    missing = [
        key
        for key in ("policy_dir", "base_model_dir", "python_interpreter_path")
        if not config[key]
    ]
    if missing:
        raise ValueError(
            "World Pilot cache generation needs Cosmos assets; missing "
            + ", ".join(missing)
            + ". Set COSMOS_POLICY_DIR/COSMOS_BASE_MODEL_DIR/COSMOS_PYTHON."
        )
    return config


def _create_or_open_cache(
    path: Path,
    *,
    episode: LeRobotV3Episode,
    task_description: str,
    benchmark_task_id: int,
    dataset_task_index: int,
    cosmos_denoising_steps: int,
):
    import h5py

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        cache = h5py.File(path, "r+")
        if str(cache.attrs.get("schema_version", "")) != SCHEMA:
            cache.close()
            raise ValueError(
                f"Existing World Pilot partial cache has wrong schema: {path}"
            )
        expected_attrs = {
            "suite": episode.suite,
            "episode_index": int(episode.episode_index),
            "num_frames": int(episode.length),
            "task_description": str(task_description),
            "benchmark_task_id": int(benchmark_task_id),
            "dataset_task_index": int(dataset_task_index),
            "cosmos_denoising_steps": int(cosmos_denoising_steps),
            "cosmos_action_horizon": 16,
        }
        for key, expected in expected_attrs.items():
            if cache.attrs.get(key) != expected:
                actual = cache.attrs.get(key)
                cache.close()
                raise ValueError(
                    f"Existing World Pilot partial cache has {key}={actual!r}; "
                    f"expected {expected!r}: {path}"
                )
        return cache
    cache = h5py.File(path, "w")
    cache.attrs.update(
        {
            "schema_version": SCHEMA,
            "suite": episode.suite,
            "episode_index": int(episode.episode_index),
            "num_frames": int(episode.length),
            "task_description": str(task_description),
            "benchmark_task_id": int(benchmark_task_id),
            "dataset_task_index": int(dataset_task_index),
            "cosmos_denoising_steps": int(cosmos_denoising_steps),
            "cosmos_action_horizon": 16,
            "cosmos_action_dim": 7,
            "cosmos_action_representation": "minmax_normalized_minus1_plus1",
            "cosmos_action_frequency_hz": 20.0,
            "camera_view_order": "wrist,primary",
            "value": "disabled: not decoded, cached, transported, or consumed",
            "image_orientation": "online_cosmos_contract (OpenPI horizontal flip reversed)",
        }
    )
    cache.create_dataset(
        "future_visual_latent",
        shape=(episode.length, 16, 2, 28, 28),
        dtype="float16",
        chunks=(1, 16, 2, 28, 28),
    )
    cache.create_dataset(
        "anticipated_action_raw",
        shape=(episode.length, 16, 7),
        dtype="float32",
        chunks=(1, 16, 7),
    )
    cache.create_dataset("sample_seed", shape=(episode.length,), dtype="int64")
    cache.create_dataset("frame_index", shape=(episode.length,), dtype="int32")
    cache.create_dataset("completed", shape=(episode.length,), dtype="bool")
    cache["frame_index"][:] = np.arange(episode.length, dtype=np.int32)
    cache["completed"][:] = False
    cache.flush()
    return cache


def build_world_pilot_paired_cache(
    *,
    dataset_dir: str | Path,
    cache_dir: str | Path,
    episodes: Iterable[LeRobotV3Episode],
    task_description: str | None,
    benchmark_task_id: int | None,
    dataset_task_index: int | None,
    base_seed: int,
    cosmos_checkpoint: Path | None = None,
    batch_size: int = 1,
    num_denoising_steps: int = 5,
) -> dict[str, Any]:
    """Generate/resume paired latent/action files for every selected episode."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    episode_list = tuple(episodes)
    if not episode_list:
        raise ValueError("No episodes were supplied for World Pilot cache generation")
    cache_root = Path(cache_dir).expanduser().resolve()
    dataset_root = Path(dataset_dir).expanduser().resolve()
    client = CosmosValueSubprocessClient(
        _cosmos_config(cosmos_checkpoint, num_denoising_steps)
    )
    readers: dict[str, PackedLeRobotV3FrameReader] = {}

    def reader_for_episode(episode: LeRobotV3Episode) -> PackedLeRobotV3FrameReader:
        """Return the frame reader for a suite-root or multi-suite dataset."""

        suite_root = dataset_root / episode.suite
        reader_root = (
            suite_root
            if (suite_root / "meta" / "info.json").is_file()
            else dataset_root
        )
        key = str(reader_root)
        if key not in readers:
            readers[key] = PackedLeRobotV3FrameReader(reader_root, max_open_files=2)
        return readers[key]

    total_frames = 0
    completed_frames = 0
    try:
        client.initialize()
        for episode in episode_list:
            reader = reader_for_episode(episode)
            partial = _cache_path(cache_root, episode, partial=True)
            final = _cache_path(cache_root, episode, partial=False)
            # A single-task run supplies an explicit description/id.  The
            # LIBERO-10 run passes ``None`` and derives identity from each
            # LeRobot episode, preserving the exact prompt used by Cosmos.
            episode_task_description = (
                str(task_description)
                if task_description is not None
                else episode.task_description
            )
            episode_benchmark_task_id = (
                int(benchmark_task_id)
                if benchmark_task_id is not None
                else (
                    libero10_benchmark_task_id(episode.task_description)
                    if episode.suite == "libero_10"
                    else int(episode.task_id)
                )
            )
            episode_dataset_task_index = (
                int(dataset_task_index)
                if dataset_task_index is not None
                else int(episode.task_id)
            )
            cache = _create_or_open_cache(
                partial,
                episode=episode,
                task_description=episode_task_description,
                benchmark_task_id=episode_benchmark_task_id,
                dataset_task_index=episode_dataset_task_index,
                cosmos_denoising_steps=num_denoising_steps,
            )
            try:
                states = read_openpi_episode_states(episode)
                completed = np.asarray(cache["completed"], dtype=np.bool_)
                pending = np.flatnonzero(~completed)
                for start in range(0, len(pending), batch_size):
                    frame_indices = pending[start : start + batch_size]
                    primary_images = []
                    wrist_images = []
                    proprios = []
                    tasks = []
                    seeds = []
                    for frame_index in frame_indices:
                        primary = reader.read(episode, int(frame_index), "primary")
                        wrist = reader.read(episode, int(frame_index), "wrist")
                        # LeRobot/OpenPI camera input includes the horizontal
                        # flip required by the few-shot policy.  Cosmos gets
                        # the inverse transform; latent/action outputs are
                        # never spatially flipped.
                        primary_images.append(np.ascontiguousarray(primary[:, ::-1]))
                        wrist_images.append(np.ascontiguousarray(wrist[:, ::-1]))
                        proprios.append(
                            cosmos_proprio_from_openpi_state(states[frame_index])
                        )
                        tasks.append(episode_task_description)
                        seeds.append(
                            stable_sample_seed(
                                base_seed,
                                f"{episode.suite}/episode-{episode.episode_index}",
                                int(frame_index),
                            )
                        )
                    response = client.predict_world_pilot_batch(
                        primary_images=np.stack(primary_images),
                        wrist_images=np.stack(wrist_images),
                        proprios=np.stack(proprios),
                        task_descriptions=tasks,
                        seeds=np.asarray(seeds, dtype=np.int64),
                    )
                    latents = np.asarray(
                        response.get("future_visual_latents"), dtype=np.float32
                    )
                    actions = np.asarray(response.get("actions"), dtype=np.float32)
                    expected_latent_shape = (len(frame_indices), 16, 2, 28, 28)
                    expected_action_shape = (len(frame_indices), 16, 7)
                    if (
                        latents.shape != expected_latent_shape
                        or actions.shape != expected_action_shape
                    ):
                        raise ValueError(
                            "World Pilot Cosmos response shape mismatch: "
                            f"latent={latents.shape}, action={actions.shape}"
                        )
                    response_seeds = np.asarray(response.get("seeds"), dtype=np.int64)
                    if not np.array_equal(
                        response_seeds, np.asarray(seeds, dtype=np.int64)
                    ):
                        raise ValueError(
                            "World Pilot Cosmos response seeds do not match request"
                        )
                    if not np.isfinite(latents).all() or not np.isfinite(actions).all():
                        raise ValueError(
                            "World Pilot Cosmos response contains non-finite values"
                        )
                    cache["future_visual_latent"][frame_indices] = latents.astype(
                        np.float16
                    )
                    cache["anticipated_action_raw"][frame_indices] = actions
                    cache["sample_seed"][frame_indices] = np.asarray(
                        seeds, dtype=np.int64
                    )
                    cache.flush()
                    cache["completed"][frame_indices] = True
                    cache.flush()
                completed = np.asarray(cache["completed"], dtype=np.bool_)
                if not completed.all():
                    raise RuntimeError(
                        f"World Pilot cache remains incomplete: {partial}"
                    )
                cache.close()
                os.replace(partial, final)
                total_frames += episode.length
                completed_frames += episode.length
            except Exception:
                cache.close()
                raise
    finally:
        for reader in readers.values():
            reader.close()
        client.close(graceful=True)
    return {
        "schema_version": SCHEMA,
        "episode_count": len(episode_list),
        "frame_count": total_frames,
        "completed_frames": completed_frames,
        "cache_dir": str(cache_root),
        "value": "disabled",
    }


__all__ = ["SCHEMA", "build_world_pilot_paired_cache"]
