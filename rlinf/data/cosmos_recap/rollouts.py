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

"""Contracts for success/failure Cosmos Policy rollouts used by RECAP."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import CosmosEpisodeIdentity, parse_cosmos_episode_filename

COSMOS_ROLLOUT_CACHE_SCHEMA_VERSION = "rlinf.cosmos-libero-rollout-cache.v1"
STARVLA_COSMOS_POLICY_CACHE_SCHEMA_VERSION = "starvla.cosmos-libero-visual-value.v3"
COMPATIBLE_COSMOS_ROLLOUT_CACHE_SCHEMAS = frozenset(
    {
        COSMOS_ROLLOUT_CACHE_SCHEMA_VERSION,
        "starvla.cosmos-libero-visual-value.v2",
        STARVLA_COSMOS_POLICY_CACHE_SCHEMA_VERSION,
    }
)
COSMOS_ADVANTAGE_SCHEMA_VERSION = "rlinf.cosmos-libero-advantage.v1"
COMPATIBLE_COSMOS_ADVANTAGE_SCHEMAS = frozenset(
    {
        COSMOS_ADVANTAGE_SCHEMA_VERSION,
        "starvla.cosmos-libero-advantage.v1",
    }
)


@dataclass(frozen=True)
class CosmosRolloutEpisode:
    """One downloaded success/failure rollout and its immutable identity."""

    path: Path
    identity: CosmosEpisodeIdentity
    num_frames: int
    task_description: str

    @property
    def suite(self) -> str:
        return self.identity.suite

    @property
    def task_id(self) -> int:
        return self.identity.task_id

    @property
    def episode_id(self) -> int:
        return self.identity.episode_id

    @property
    def success(self) -> bool:
        return self.identity.success

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable episode provenance."""

        return {
            "path": str(self.path),
            "suite": self.suite,
            "task_id": self.task_id,
            "episode_id": self.episode_id,
            "success": self.success,
            "num_frames": self.num_frames,
            "task_description": self.task_description,
        }


def _episode_dir(dataset_dir: str | Path) -> Path:
    root = Path(dataset_dir).expanduser().resolve()
    episode_dir = root / "all_episodes" if (root / "all_episodes").is_dir() else root
    if not episode_dir.is_dir():
        raise FileNotFoundError(f"Cosmos rollout directory is missing: {episode_dir}")
    return episode_dir


def cosmos_rollout_fingerprint(dataset_dir: str | Path) -> str:
    """Hash rollout filenames and sizes without reading large JPEG payloads."""

    episode_dir = _episode_dir(dataset_dir)
    paths = sorted(episode_dir.glob("*.hdf5"))
    if not paths:
        raise FileNotFoundError(f"No Cosmos rollouts found below {episode_dir}")
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(str(path.stat().st_size).encode("ascii"))
    return digest.hexdigest()


def read_cosmos_rollout_episodes(
    dataset_dir: str | Path,
    *,
    suites: set[str] | None = None,
    task_ids: set[int] | None = None,
    episode_ids: set[int] | None = None,
    outcomes: set[bool] | None = None,
    source_names: set[str] | None = None,
    continue_on_error: bool = False,
    rejected_episodes: list[dict[str, object]] | None = None,
) -> list[CosmosRolloutEpisode]:
    """Read selected Cosmos Policy rollout headers.

    Filename-derived filters are applied before opening HDF5 files so small
    smoke jobs do not scan every large rollout container.

    Args:
        dataset_dir: Released Cosmos rollout root or its ``all_episodes`` folder.
        suites: Optional suite allow-list.
        task_ids: Optional source task-id allow-list.
        episode_ids: Optional source episode-id allow-list.
        outcomes: Optional success/failure allow-list.
        source_names: Optional exact filename allow-list.
        continue_on_error: When true, reject malformed individual HDF5 episodes
            and continue reading the remaining files. The default remains
            fail-fast for strict callers.
        rejected_episodes: Optional list populated with rejection records.
    """

    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - explicit runtime dependency
        raise ImportError("h5py is required to read Cosmos rollouts") from exc

    episodes = []
    issues = rejected_episodes if rejected_episodes is not None else []
    for path in sorted(_episode_dir(dataset_dir).glob("*.hdf5")):
        try:
            identity = parse_cosmos_episode_filename(path)
            if suites is not None and identity.suite not in suites:
                continue
            if task_ids is not None and identity.task_id not in task_ids:
                continue
            if episode_ids is not None and identity.episode_id not in episode_ids:
                continue
            if outcomes is not None and identity.success not in outcomes:
                continue
            if source_names is not None and path.name not in source_names:
                continue
            with h5py.File(path, "r") as source:
                if "task_description" not in source.attrs:
                    raise ValueError(f"Cosmos rollout has no task description: {path}")
                raw_task = source.attrs["task_description"]
                if isinstance(raw_task, bytes):
                    raw_task = raw_task.decode("utf-8")
                task = str(raw_task).strip()
                if not task:
                    raise ValueError(f"Cosmos rollout task is empty: {path}")
                num_frames = int(source["actions"].shape[0])
                expected_shapes = {
                    "actions": (num_frames, 7),
                    "proprio": (num_frames, 9),
                    "primary_images_jpeg": (num_frames,),
                    "wrist_images_jpeg": (num_frames,),
                }
                for name, expected_shape in expected_shapes.items():
                    if name not in source or source[name].shape != expected_shape:
                        actual = source[name].shape if name in source else None
                        raise ValueError(
                            f"Cosmos rollout {name} has shape {actual}; "
                            f"expected {expected_shape}: {path}"
                        )
                if (
                    bool(source.attrs.get("success", identity.success))
                    != identity.success
                ):
                    raise ValueError(
                        f"Cosmos rollout outcome disagrees with filename: {path}"
                    )
            episodes.append(CosmosRolloutEpisode(path, identity, num_frames, task))
        except Exception as exc:  # noqa: BLE001
            if not continue_on_error:
                raise
            issues.append(
                {
                    "path": str(path),
                    "stage": "rollout_episode",
                    "status": "isolated",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
    if not episodes:
        raise FileNotFoundError("No selected Cosmos rollout episodes were found")
    return episodes


def decode_cosmos_rollout_jpeg(value: Any) -> np.ndarray:
    """Decode one variable-length HDF5 JPEG payload as contiguous RGB uint8."""

    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - explicit runtime dependency
        raise ImportError("Pillow is required to decode Cosmos rollout JPEGs") from exc
    payload = value.tobytes() if hasattr(value, "tobytes") else bytes(value)
    with Image.open(io.BytesIO(payload)) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return np.ascontiguousarray(rgb)


def cosmos_rollout_cache_path(
    cache_dir: str | Path,
    episode_path: str | Path,
    *,
    partial: bool = False,
) -> Path:
    """Return a suite-partitioned cache path retaining source filename identity."""

    source = Path(episode_path)
    identity = parse_cosmos_episode_filename(source)
    suffix = (
        ".cosmos-visual-value.partial.hdf5" if partial else ".cosmos-visual-value.hdf5"
    )
    return Path(cache_dir) / identity.suite / f"{source.stem}{suffix}"


def cosmos_advantage_sidecar_path(
    output_dir: str | Path,
    tag: str,
    episode_path: str | Path,
) -> Path:
    """Return the immutable frame-aligned RECAP sidecar path."""

    if not tag or "/" in tag:
        raise ValueError("Advantage tag must be a non-empty path component")
    source = Path(episode_path)
    identity = parse_cosmos_episode_filename(source)
    return (
        Path(output_dir) / tag / identity.suite / f"{source.stem}.cosmos-advantage.hdf5"
    )


def validate_cosmos_rollout_cache(
    path: str | Path,
    *,
    episode: CosmosRolloutEpisode,
    dataset_fingerprint: str,
    require_complete: bool = True,
) -> dict[str, Any]:
    """Validate one source-bound rollout value/visual cache."""

    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - explicit runtime dependency
        raise ImportError("h5py is required to validate Cosmos caches") from exc
    cache_path = Path(path).expanduser().resolve()
    with h5py.File(cache_path, "r") as cache:
        schema = str(cache.attrs.get("schema_version", ""))
        if schema not in COMPATIBLE_COSMOS_ROLLOUT_CACHE_SCHEMAS:
            raise ValueError(f"Unsupported rollout cache schema: {schema}")
        expected_attrs = {
            "source_episode": episode.path.name,
            "suite": episode.suite,
            "task_id": episode.task_id,
            "episode_id": episode.episode_id,
            "success": episode.success,
            "task_description": episode.task_description,
            "num_frames": episode.num_frames,
        }
        if schema != STARVLA_COSMOS_POLICY_CACHE_SCHEMA_VERSION:
            expected_attrs["dataset_fingerprint"] = dataset_fingerprint
        for name, expected in expected_attrs.items():
            actual = cache.attrs.get(name)
            if actual != expected:
                raise ValueError(
                    f"Rollout cache identity mismatch: {name}={actual!r}, "
                    f"expected {expected!r}: {cache_path}"
                )
        expected_shapes = {
            "future_visual_latent": (episode.num_frames, 16, 2, 28, 28),
            "value": (episode.num_frames,),
            "sample_seed": (episode.num_frames,),
            "completed": (episode.num_frames,),
        }
        if schema == STARVLA_COSMOS_POLICY_CACHE_SCHEMA_VERSION:
            expected_shapes["predicted_action"] = (episode.num_frames, 16, 7)
        else:
            expected_shapes["raw_value"] = (episode.num_frames,)
            expected_shapes["frame_index"] = (episode.num_frames,)
        for name, expected_shape in expected_shapes.items():
            actual = cache[name].shape if name in cache else None
            if actual != expected_shape:
                raise ValueError(
                    f"Rollout cache {name} has shape {actual}; "
                    f"expected {expected_shape}: {cache_path}"
                )
        if "frame_index" in cache:
            if not np.array_equal(
                np.asarray(cache["frame_index"], dtype=np.int64),
                np.arange(episode.num_frames, dtype=np.int64),
            ):
                raise ValueError(
                    f"Rollout cache frame identity is invalid: {cache_path}"
                )
        completed = np.asarray(cache["completed"], dtype=np.bool_)
        if require_complete and not completed.all():
            raise ValueError(f"Rollout cache is incomplete: {cache_path}")
        values = np.asarray(cache["value"][completed], dtype=np.float32)
        raw_values = (
            np.asarray(cache["raw_value"][completed], dtype=np.float32)
            if "raw_value" in cache
            else None
        )
        latents = np.asarray(
            cache["future_visual_latent"][completed],
            dtype=np.float32,
        )
        if not (
            np.isfinite(values).all()
            and (raw_values is None or np.isfinite(raw_values).all())
            and np.isfinite(latents).all()
        ):
            raise ValueError(f"Rollout cache contains non-finite data: {cache_path}")
        if not np.logical_and(values >= 0.0, values <= 1.0).all():
            raise ValueError(f"Rollout cache values leave [0, 1]: {cache_path}")
        return {
            "path": str(cache_path),
            "schema_version": schema,
            "num_frames": episode.num_frames,
            "completed_frames": int(completed.sum()),
            "value_min": float(values.min()) if len(values) else None,
            "value_max": float(values.max()) if len(values) else None,
        }


__all__ = [
    "COMPATIBLE_COSMOS_ADVANTAGE_SCHEMAS",
    "COMPATIBLE_COSMOS_ROLLOUT_CACHE_SCHEMAS",
    "COSMOS_ADVANTAGE_SCHEMA_VERSION",
    "COSMOS_ROLLOUT_CACHE_SCHEMA_VERSION",
    "CosmosRolloutEpisode",
    "cosmos_advantage_sidecar_path",
    "cosmos_rollout_cache_path",
    "cosmos_rollout_fingerprint",
    "decode_cosmos_rollout_jpeg",
    "read_cosmos_rollout_episodes",
    "validate_cosmos_rollout_cache",
]
