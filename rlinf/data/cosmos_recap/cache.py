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

"""Stable cache identity and validation for frozen Cosmos LIBERO outputs."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

COSMOS_CACHE_SCHEMA_VERSION = "rlinf.cosmos-lerobot-libero.v1"
COMPATIBLE_COSMOS_CACHE_SCHEMAS = frozenset(
    {
        COSMOS_CACHE_SCHEMA_VERSION,
        "starvla.cosmos-lerobot-libero.v1",
    }
)


def make_action_chunk(
    actions: np.ndarray,
    frame_index: int,
    *,
    chunk_size: int = 16,
) -> tuple[np.ndarray, int]:
    """Extract a physical-action chunk and edge-pad episode boundaries."""

    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2:
        raise ValueError(f"Expected actions with shape [T, D], got {actions.shape}")
    if not 0 <= frame_index < len(actions):
        raise IndexError(
            f"frame_index={frame_index} is outside episode length {len(actions)}"
        )
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    chunk = actions[frame_index : frame_index + chunk_size]
    valid_steps = len(chunk)
    if valid_steps < chunk_size:
        chunk = np.pad(chunk, ((0, chunk_size - valid_steps), (0, 0)), mode="edge")
    return np.ascontiguousarray(chunk, dtype=np.float32), valid_steps


def stable_sample_seed(base_seed: int, identity: str, frame_index: int) -> int:
    """Derive a reproducible per-frame seed independent of worker sharding."""

    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    sample_key = f"{identity}:{frame_index}".encode()
    digest = hashlib.sha256(sample_key).digest()
    offset = int.from_bytes(digest[:4], byteorder="little", signed=False)
    return (int(base_seed) + offset) % (2**31 - 1)


def cosmos_cache_path(
    cache_dir: str | Path,
    suite: str,
    episode_index: int,
    *,
    partial: bool = False,
) -> Path:
    """Return a suite-partitioned cache path for a LeRobot v3 episode."""

    suffix = ".partial.hdf5" if partial else ".cosmos-visual-value.hdf5"
    return (
        Path(cache_dir)
        / str(suite)
        / "episodes"
        / f"episode-{int(episode_index):06d}{suffix}"
    )


def select_pending_cache_frames(
    completed: np.ndarray,
    *,
    max_frames: int = 0,
) -> np.ndarray:
    """Select incomplete prefix frames under a total-frame target.

    ``max_frames=0`` selects the full episode. A positive limit denotes the
    desired total cached prefix length, rather than work to add per invocation,
    which makes repeated cache jobs idempotent.
    """

    markers = np.asarray(completed, dtype=np.bool_)
    if markers.ndim != 1 or len(markers) < 1:
        raise ValueError(f"completed must be a non-empty vector, got {markers.shape}")
    if max_frames < 0:
        raise ValueError("max_frames must be non-negative")
    target = len(markers) if max_frames == 0 else min(max_frames, len(markers))
    return np.flatnonzero(~markers[:target]).astype(np.int64, copy=False)


def commit_cosmos_cache_batch(
    cache: Any,
    *,
    frame_indices: np.ndarray,
    future_visual_latents: np.ndarray,
    values: np.ndarray,
    sample_seeds: np.ndarray,
    raw_values: np.ndarray | None = None,
) -> None:
    """Durably commit one validated batch before setting completion markers."""

    indices = np.asarray(frame_indices, dtype=np.int64)
    latents = np.asarray(future_visual_latents, dtype=np.float32)
    value_batch = np.asarray(values, dtype=np.float32)
    seeds = np.asarray(sample_seeds, dtype=np.int64)
    if indices.ndim != 1 or len(indices) < 1:
        raise ValueError("frame_indices must be a non-empty vector")
    if len(np.unique(indices)) != len(indices):
        raise ValueError("frame_indices must be unique")
    batch_size = len(indices)
    expected_latent_shape = (batch_size, 16, 2, 28, 28)
    if latents.shape != expected_latent_shape:
        raise ValueError(
            f"future_visual_latents has shape {latents.shape}; "
            f"expected {expected_latent_shape}"
        )
    if value_batch.shape != (batch_size,) or seeds.shape != (batch_size,):
        raise ValueError("values and sample_seeds must align with frame_indices")
    if raw_values is not None and np.asarray(raw_values).shape != (batch_size,):
        raise ValueError("raw_values must align with frame_indices")
    if not np.isfinite(latents).all() or not np.isfinite(value_batch).all():
        raise ValueError("Cosmos cache batch contains non-finite outputs")
    if not np.logical_and(value_batch >= 0.0, value_batch <= 1.0).all():
        raise ValueError("Normalized Cosmos values must be within [0, 1]")
    num_frames = int(cache.attrs["num_frames"])
    if (indices < 0).any() or (indices >= num_frames).any():
        raise IndexError("Cosmos cache frame index is outside the episode")
    if np.asarray(cache["completed"][indices], dtype=np.bool_).any():
        raise ValueError("Refusing to overwrite completed Cosmos cache frames")

    cache["future_visual_latent"][indices] = latents.astype(np.float16)
    cache["value"][indices] = value_batch
    cache["sample_seed"][indices] = seeds
    if raw_values is not None and "raw_value" in cache:
        cache["raw_value"][indices] = np.asarray(raw_values, dtype=np.float32)
    # Flush payloads before publishing completion markers. A crash can at worst
    # leave an unmarked frame, which is safe to recompute on resume.
    cache.flush()
    cache["completed"][indices] = True
    cache.flush()


def validate_cosmos_cache(
    path: str | Path,
    *,
    dataset_fingerprint: str,
    suite: str,
    episode_index: int,
    num_frames: int,
    require_complete: bool = True,
) -> dict[str, Any]:
    """Validate identity, completion, and tensor shapes of one Cosmos cache."""

    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - dependency error is explicit
        raise ImportError("h5py is required to validate Cosmos caches") from exc

    cache_path = Path(path).expanduser().resolve()
    with h5py.File(cache_path, "r") as cache:
        schema = str(cache.attrs.get("schema_version", ""))
        if schema not in COMPATIBLE_COSMOS_CACHE_SCHEMAS:
            raise ValueError(
                f"Unsupported Cosmos cache schema in {cache_path}: {schema}"
            )
        expected_attrs = {
            "dataset_fingerprint": dataset_fingerprint,
            "suite": suite,
            "episode_index": int(episode_index),
            "num_frames": int(num_frames),
        }
        for key, expected in expected_attrs.items():
            actual = cache.attrs.get(key)
            if actual != expected:
                raise ValueError(
                    f"Cosmos cache identity mismatch in {cache_path}: "
                    f"{key}={actual!r}, expected {expected!r}"
                )
        shapes = {
            "future_visual_latent": (num_frames, 16, 2, 28, 28),
            "value": (num_frames,),
            "sample_seed": (num_frames,),
            "episode_index": (num_frames,),
            "frame_index": (num_frames,),
            "completed": (num_frames,),
        }
        for key, expected_shape in shapes.items():
            if key not in cache or cache[key].shape != expected_shape:
                actual_shape = cache[key].shape if key in cache else None
                raise ValueError(
                    f"Cosmos cache field {key!r} has shape {actual_shape}; "
                    f"expected {expected_shape}: {cache_path}"
                )
        if not np.array_equal(
            np.asarray(cache["episode_index"], dtype=np.int64),
            np.full(num_frames, episode_index, dtype=np.int64),
        ):
            raise ValueError(f"Cosmos cache episode indices are invalid: {cache_path}")
        if not np.array_equal(
            np.asarray(cache["frame_index"], dtype=np.int64),
            np.arange(num_frames, dtype=np.int64),
        ):
            raise ValueError(f"Cosmos cache frame indices are invalid: {cache_path}")
        completed = np.asarray(cache["completed"], dtype=np.bool_)
        if require_complete and not completed.all():
            raise ValueError(f"Cosmos cache is incomplete: {cache_path}")
        values = np.asarray(cache["value"], dtype=np.float32)
        completed_values = values[completed]
        if not np.isfinite(completed_values).all():
            raise ValueError(f"Cosmos cache contains non-finite values: {cache_path}")
        completed_latents = np.asarray(
            cache["future_visual_latent"][completed],
            dtype=np.float32,
        )
        if not np.isfinite(completed_latents).all():
            raise ValueError(f"Cosmos cache contains non-finite latents: {cache_path}")
        return {
            "path": str(cache_path),
            "schema_version": schema,
            "num_frames": num_frames,
            "completed_frames": int(completed.sum()),
            "value_min": (
                float(completed_values.min()) if len(completed_values) else None
            ),
            "value_max": (
                float(completed_values.max()) if len(completed_values) else None
            ),
        }


__all__ = [
    "COMPATIBLE_COSMOS_CACHE_SCHEMAS",
    "COSMOS_CACHE_SCHEMA_VERSION",
    "commit_cosmos_cache_batch",
    "cosmos_cache_path",
    "make_action_chunk",
    "select_pending_cache_frames",
    "stable_sample_seed",
    "validate_cosmos_cache",
]
