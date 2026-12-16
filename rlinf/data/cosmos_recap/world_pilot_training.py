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

"""LeRobot data loader for paired World Pilot outputs."""

from __future__ import annotations

import bisect
import dataclasses
import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from .cache import (
    COSMOS_CACHE_SCHEMA_VERSION,
    cosmos_cache_path,
    validate_cosmos_cache,
)
from .contracts import (
    LeRobotV3Episode,
    libero10_benchmark_task_id,
    normalize_task_description,
    read_lerobot_v3_episodes,
)
from .lerobot_io import PackedLeRobotV3FrameReader, read_openpi_episode_states
from .lerobot_training import _read_openpi_episode_actions
from .libero import (
    openpi_actions_from_cosmos_rollout,
    openpi_images_from_cosmos_rollout,
    openpi_state_from_cosmos_proprio,
    openpi_world_pilot_actions_from_cosmos_rollout,
)
from .normalization import lerobot_v3_fingerprint
from .rollouts import (
    CosmosRolloutEpisode,
    cosmos_advantage_sidecar_path,
    cosmos_rollout_cache_path,
    decode_cosmos_rollout_jpeg,
    read_cosmos_rollout_episodes,
)

# Cache schemas that the Cosmos-style World Pilot training path can consume.
# The older StarVLA cache also has an action prior; the RLinf rollout cache has
# future latent and value only.
COMPATIBLE_COSMOS_POLICY_CACHE_SCHEMAS = frozenset(
    {
        "starvla.cosmos-libero-visual-value.v3",
        "rlinf.cosmos-libero-rollout-cache.v1",
    }
)


def _world_pilot_cache_path(cache_dir: Path, episode: LeRobotV3Episode) -> Path:
    return (
        cache_dir
        / episode.suite
        / "episodes"
        / f"episode-{episode.episode_index:06d}.world-pilot.hdf5"
    )


def _lerobot_conditioning_cache_path(
    cache_dir: Path,
    episode: LeRobotV3Episode,
    *,
    include_action: bool,
) -> Path:
    """Resolve the paired-action or latent/value cache for one demo episode."""

    if include_action:
        return _world_pilot_cache_path(cache_dir, episode)
    return cosmos_cache_path(cache_dir, episode.suite, episode.episode_index)


def _align_action_prior_numpy(
    actions: np.ndarray,
    target_horizon: int,
    *,
    source_frequency_hz: float = 1.0,
    target_frequency_hz: float = 1.0,
) -> np.ndarray:
    """Convert signed Cosmos actions and align them by physical time."""

    source = openpi_world_pilot_actions_from_cosmos_rollout(actions)
    if source.ndim != 2 or source.shape[1] != 7:
        raise ValueError(f"Expected Cosmos action prior [H,7], got {source.shape}")
    if source_frequency_hz <= 0 or target_frequency_hz <= 0:
        raise ValueError("Action frequencies must be positive")
    positions = (
        np.arange(target_horizon, dtype=np.float32)
        * float(source_frequency_hz)
        / float(target_frequency_hz)
    )
    continuous = np.stack(
        [
            np.interp(
                positions,
                np.arange(source.shape[0], dtype=np.float32),
                source[:, dim],
            )
            for dim in range(6)
        ],
        axis=-1,
    )
    indices = np.rint(positions).astype(np.int64).clip(0, source.shape[0] - 1)
    gripper = source[indices, -1]
    return np.ascontiguousarray(
        np.concatenate([continuous, gripper[:, None]], axis=-1),
        dtype=np.float32,
    )


class WorldPilotLeRobotTrainingDataset:
    """Read selected LeRobot frames and optionally join paired cache data.

    When ``task_description`` is provided, selection is made by normalized task
    text.  Passing ``None`` selects the complete dataset, which is the mode
    used by the LIBERO-10 World Pilot experiment.  Numeric task ids remain
    assertions only; they are never used as a cross-dataset benchmark join.
    """

    def __init__(
        self,
        *,
        dataset_dir: str | Path,
        paired_cache_dir: str | Path | None,
        task_description: str | None,
        expected_episode_ids: list[int] | tuple[int, ...] | None,
        expected_dataset_task_index: int | None,
        expected_frame_count: int | None,
        action_horizon: int,
        include_wam: bool,
        include_action: bool = True,
        include_value: bool = False,
        shuffle_pair: bool = False,
        shuffle_seed: int = 0,
        verify_cache: bool = True,
        max_open_files: int = 4,
    ) -> None:
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        self.paired_cache_dir = (
            Path(paired_cache_dir).expanduser().resolve()
            if paired_cache_dir is not None
            else None
        )
        self.task_description = (
            normalize_task_description(task_description)
            if task_description is not None
            else None
        )
        self.action_horizon = int(action_horizon)
        self.source_frequency_hz = 1.0
        self.target_frequency_hz = 1.0
        self.include_wam = bool(include_wam)
        self.include_action = bool(include_action)
        self.include_value = bool(include_value)
        self.shuffle_pair = bool(shuffle_pair)
        self.shuffle_seed = int(shuffle_seed)
        self.max_open_files = int(max_open_files)
        if self.action_horizon < 1:
            raise ValueError("action_horizon must be positive")
        if self.include_wam and self.paired_cache_dir is None:
            raise ValueError("paired_cache_dir is required when include_wam=true")
        if (self.include_action or self.include_value) and not self.include_wam:
            raise ValueError("action/value conditioning requires include_wam=true")
        if self.max_open_files < 1:
            raise ValueError("max_open_files must be positive")

        episodes = read_lerobot_v3_episodes(self.dataset_dir)
        if self.task_description is not None:
            episodes = [
                episode
                for episode in episodes
                if normalize_task_description(episode.task_description)
                == self.task_description
            ]
        if not episodes:
            if task_description is None:
                raise ValueError("The LeRobot dataset contains no episodes")
            raise ValueError(f"No LeRobot episodes matched task {task_description!r}")
        episode_ids = tuple(sorted(episode.episode_index for episode in episodes))
        if expected_episode_ids is not None:
            expected = tuple(int(value) for value in expected_episode_ids)
            if episode_ids != expected:
                raise ValueError(
                    "World Pilot task-text selection does not match configured episode ids: "
                    f"{episode_ids!r} != {expected!r}"
                )
        if expected_dataset_task_index is not None:
            task_ids = {int(episode.task_id) for episode in episodes}
            if task_ids != {int(expected_dataset_task_index)}:
                raise ValueError(
                    "World Pilot task text maps to unexpected LeRobot task index: "
                    f"{task_ids!r} != {{{expected_dataset_task_index}}}"
                )
        total_frames = sum(episode.length for episode in episodes)
        if expected_frame_count is not None and total_frames != int(
            expected_frame_count
        ):
            raise ValueError(
                f"World Pilot frame count is {total_frames}; expected {expected_frame_count}"
            )
        self.episodes = tuple(episodes)
        self._cumulative_frames = np.cumsum(
            [episode.length for episode in self.episodes], dtype=np.int64
        )
        if self.shuffle_pair and not self.include_wam:
            raise ValueError("shuffle_pair requires include_wam=true")
        self._pair_indices = (
            np.random.default_rng(self.shuffle_seed)
            .permutation(len(self))
            .astype(np.int64)
            if self.shuffle_pair
            else None
        )
        self._arrays: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._cache_files: OrderedDict[Path, Any] = OrderedDict()
        self._frame_reader = PackedLeRobotV3FrameReader(
            self.dataset_dir,
            max_open_files=self.max_open_files,
        )
        if self.include_wam and verify_cache:
            self.validate_paired_cache()

    def __len__(self) -> int:
        return int(self._cumulative_frames[-1])

    def _resolve_index(self, index: int) -> tuple[LeRobotV3Episode, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        position = bisect.bisect_right(self._cumulative_frames, index)
        start = 0 if position == 0 else int(self._cumulative_frames[position - 1])
        return self.episodes[position], index - start

    def _arrays_for(self, episode: LeRobotV3Episode) -> tuple[np.ndarray, np.ndarray]:
        arrays = self._arrays.pop(episode.episode_index, None)
        if arrays is None:
            arrays = (
                read_openpi_episode_states(episode),
                _read_openpi_episode_actions(episode),
            )
        self._arrays[episode.episode_index] = arrays
        while len(self._arrays) > self.max_open_files:
            self._arrays.popitem(last=False)
        return arrays

    def _cache_file(self, episode: LeRobotV3Episode):
        assert self.paired_cache_dir is not None
        path = _lerobot_conditioning_cache_path(
            self.paired_cache_dir,
            episode,
            include_action=self.include_action,
        )
        handle = self._cache_files.pop(path, None)
        if handle is None:
            import h5py

            handle = h5py.File(path, "r")
        self._cache_files[path] = handle
        while len(self._cache_files) > self.max_open_files:
            _, old_handle = self._cache_files.popitem(last=False)
            old_handle.close()
        return handle

    def _cache_frame(self, global_index: int) -> tuple[LeRobotV3Episode, int]:
        """Resolve the paired cache frame, optionally through a joint shuffle."""

        if self._pair_indices is not None:
            global_index = int(self._pair_indices[global_index])
        return self._resolve_index(global_index)

    def validate_paired_cache(self) -> None:
        """Validate every selected paired HDF5 file before training starts."""

        assert self.paired_cache_dir is not None
        if not self.include_action:
            fingerprint = lerobot_v3_fingerprint(self.dataset_dir)
            for episode in self.episodes:
                path = _lerobot_conditioning_cache_path(
                    self.paired_cache_dir,
                    episode,
                    include_action=False,
                )
                validate_cosmos_cache(
                    path,
                    dataset_fingerprint=fingerprint,
                    suite=episode.suite,
                    episode_index=episode.episode_index,
                    num_frames=episode.length,
                )
                import h5py

                with h5py.File(path, "r") as cache:
                    if (
                        str(cache.attrs.get("schema_version", ""))
                        != COSMOS_CACHE_SCHEMA_VERSION
                    ):
                        raise ValueError(f"{path}: unexpected schema_version")
                    if not bool(
                        cache.attrs.get("reverse_openpi_horizontal_flip", False)
                    ):
                        raise ValueError(
                            f"{path}: cache does not match the online image orientation"
                        )
                    if self.include_value and "value" not in cache:
                        raise ValueError(f"{path}: value field is missing")
            return

        expected_schema = "rlinf.cosmos-world-pilot-libero.v1"
        for episode in self.episodes:
            path = _lerobot_conditioning_cache_path(
                self.paired_cache_dir,
                episode,
                include_action=True,
            )
            if not path.is_file():
                raise FileNotFoundError(f"Missing World Pilot paired cache: {path}")
            import h5py

            with h5py.File(path, "r") as cache:
                if str(cache.attrs.get("schema_version", "")) != expected_schema:
                    raise ValueError(f"{path}: unexpected schema_version")
                forbidden = sorted(
                    key
                    for key in ("value", "raw_value", "cosmos_value")
                    if key in cache
                )
                if forbidden:
                    raise ValueError(
                        f"{path}: paired World Pilot cache contains value fields {forbidden}"
                    )
                expected_attrs = {
                    "suite": episode.suite,
                    "episode_index": episode.episode_index,
                    "num_frames": episode.length,
                    "task_description": episode.task_description,
                    "benchmark_task_id": libero10_benchmark_task_id(
                        episode.task_description
                    ),
                    "dataset_task_index": episode.task_id,
                    "cosmos_denoising_steps": 5,
                    "cosmos_action_horizon": 16,
                    "cosmos_action_dim": 7,
                    "cosmos_action_representation": ("minmax_normalized_minus1_plus1"),
                    "cosmos_action_frequency_hz": 20.0,
                    "camera_view_order": "wrist,primary",
                }
                legacy_optional_attrs = {
                    "cosmos_action_dim",
                    "cosmos_action_representation",
                }
                for key, expected in expected_attrs.items():
                    actual = cache.attrs.get(key)
                    if actual is None and key in legacy_optional_attrs:
                        # Task-7 caches produced before these provenance attrs
                        # were added remain shape/identity compatible.  New
                        # LIBERO-10 caches always write and therefore verify
                        # the complete metadata set.
                        continue
                    if actual != expected:
                        raise ValueError(
                            f"{path}: {key}={actual!r}; expected {expected!r}"
                        )
                expected_shapes = {
                    "future_visual_latent": (episode.length, 16, 2, 28, 28),
                    "anticipated_action_raw": (episode.length, 16, 7),
                    "sample_seed": (episode.length,),
                    "frame_index": (episode.length,),
                    "completed": (episode.length,),
                }
                for key, shape in expected_shapes.items():
                    actual = tuple(cache[key].shape) if key in cache else None
                    if actual != shape:
                        raise ValueError(
                            f"{path}: {key} shape {actual}; expected {shape}"
                        )
                if not np.asarray(cache["completed"], dtype=np.bool_).all():
                    raise ValueError(f"{path}: cache is incomplete")
                if not np.array_equal(
                    np.asarray(cache["frame_index"], dtype=np.int64),
                    np.arange(episode.length, dtype=np.int64),
                ):
                    raise ValueError(f"{path}: frame_index is not contiguous")
                if not np.isfinite(cache["future_visual_latent"][:]).all():
                    raise ValueError(f"{path}: future_visual_latent is non-finite")
                if not np.isfinite(cache["anticipated_action_raw"][:]).all():
                    raise ValueError(f"{path}: anticipated_action_raw is non-finite")

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode, frame_index = self._resolve_index(int(index))
        states, actions = self._arrays_for(episode)
        stop = min(frame_index + self.action_horizon, episode.length)
        action_chunk = actions[frame_index:stop]
        if action_chunk.shape[0] < self.action_horizon:
            action_chunk = np.concatenate(
                [
                    action_chunk,
                    np.repeat(
                        action_chunk[-1:],
                        self.action_horizon - action_chunk.shape[0],
                        axis=0,
                    ),
                ],
                axis=0,
            )
        sample: dict[str, Any] = {
            "image": self._frame_reader.read(episode, frame_index, "primary"),
            "wrist_image": self._frame_reader.read(episode, frame_index, "wrist"),
            "state": np.ascontiguousarray(states[frame_index]),
            "actions": np.ascontiguousarray(action_chunk),
            "prompt": episode.task_description,
        }
        if self.include_wam:
            pair_episode, pair_frame_index = self._cache_frame(int(index))
            cache = self._cache_file(pair_episode)
            sample["world_pilot_future_latent"] = np.asarray(
                cache["future_visual_latent"][pair_frame_index], dtype=np.float16
            )
            if self.include_action:
                action_prior = _align_action_prior_numpy(
                    np.asarray(
                        cache["anticipated_action_raw"][pair_frame_index],
                        dtype=np.float32,
                    ),
                    self.action_horizon,
                    source_frequency_hz=self.source_frequency_hz,
                    target_frequency_hz=self.target_frequency_hz,
                )
                sample["world_pilot_action_prior"] = action_prior
            if self.include_value:
                sample["world_pilot_value"] = np.asarray(
                    cache["value"][pair_frame_index], dtype=np.float32
                )
        return sample

    def close(self) -> None:
        """Close process-local HDF5 and video handles."""

        for handle in self._cache_files.values():
            handle.close()
        self._cache_files.clear()
        self._arrays.clear()
        self._frame_reader.close()

    def __getstate__(self):
        self.close()
        state = self.__dict__.copy()
        state["_cache_files"] = OrderedDict()
        state["_arrays"] = OrderedDict()
        state["_frame_reader"] = PackedLeRobotV3FrameReader(
            self.dataset_dir,
            max_open_files=self.max_open_files,
        )
        return state

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class WorldPilotCosmosPolicyTrainingDataset:
    """Read Cosmos-Policy demo rollouts and their StarVLA paired cache.

    This is the Cosmos-Policy analog of ``WorldPilotLeRobotTrainingDataset``.
    Observations are decoded from the released ``all_episodes`` JPEG/proprio
    rollouts, expert actions and states are mapped to OpenPI semantics, and the
    paired future latent, optional action prior, and optional scalar value are
    read from the StarVLA ``.cosmos-visual-value.hdf5`` cache.
    """

    def __init__(
        self,
        *,
        dataset_dir: str | Path,
        paired_cache_dir: str | Path | None,
        suite: str,
        task_description: str | None,
        task_ids: list[int] | tuple[int, ...] | None,
        episode_ids: list[int] | tuple[int, ...] | None,
        source_names: list[str] | tuple[str, ...] | None,
        outcomes: list[bool] | tuple[bool, ...] | None,
        expected_episode_count: int | None,
        expected_frame_count: int | None,
        action_horizon: int,
        include_wam: bool,
        include_action: bool = True,
        include_value: bool = False,
        action_representation: str | None = None,
        shuffle_pair: bool = False,
        shuffle_seed: int = 0,
        verify_cache: bool = True,
        max_open_files: int = 4,
        max_failure_fraction: float | None = None,
    ) -> None:
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        self.suite = str(suite)
        self.paired_cache_dir = (
            Path(paired_cache_dir).expanduser().resolve()
            if paired_cache_dir is not None
            else None
        )
        self.task_description = (
            normalize_task_description(task_description)
            if task_description is not None
            else None
        )
        self.action_horizon = int(action_horizon)
        self.source_frequency_hz = 1.0
        self.target_frequency_hz = 1.0
        self.include_wam = bool(include_wam)
        self.include_action = bool(include_action)
        self.include_value = bool(include_value)
        self.action_representation = action_representation
        self.shuffle_pair = bool(shuffle_pair)
        self.shuffle_seed = int(shuffle_seed)
        self.max_open_files = int(max_open_files)
        if max_failure_fraction is not None and not (
            0.0 <= float(max_failure_fraction) <= 1.0
        ):
            raise ValueError("max_failure_fraction must be between 0 and 1")
        if self.action_horizon < 1:
            raise ValueError("action_horizon must be positive")
        if self.include_wam and self.paired_cache_dir is None:
            raise ValueError("paired_cache_dir is required when include_wam=true")
        if self.include_value and not self.include_wam:
            raise ValueError("include_value requires include_wam=true")
        if self.max_open_files < 1:
            raise ValueError("max_open_files must be positive")

        episodes = read_cosmos_rollout_episodes(
            self.dataset_dir,
            suites=None if self.suite == "all" else {self.suite},
            task_ids=None if task_ids is None else {int(value) for value in task_ids},
            episode_ids=(
                None if episode_ids is None else {int(value) for value in episode_ids}
            ),
            source_names=None if source_names is None else set(source_names),
            outcomes=None if outcomes is None else {bool(value) for value in outcomes},
        )
        if self.task_description is not None:
            episodes = [
                episode
                for episode in episodes
                if normalize_task_description(episode.task_description)
                == self.task_description
            ]
        if max_failure_fraction is not None:
            successes = [episode for episode in episodes if episode.success]
            failures = [episode for episode in episodes if not episode.success]
            max_failures = int(
                len(successes) * float(max_failure_fraction)
                / max(1e-12, 1.0 - float(max_failure_fraction))
            )
            max_failures = min(max_failures, len(failures))
            failures_by_task: dict[int, list[CosmosRolloutEpisode]] = {}
            for episode in failures:
                failures_by_task.setdefault(episode.task_id, []).append(episode)
            quotas = {
                task_id: max_failures * len(task_failures) / max(1, len(failures))
                for task_id, task_failures in failures_by_task.items()
            }
            counts = {task_id: int(quota) for task_id, quota in quotas.items()}
            remainder = max_failures - sum(counts.values())
            for task_id in sorted(
                quotas,
                key=lambda value: (-(quotas[value] - counts[value]), value),
            )[:remainder]:
                counts[task_id] += 1

            selected_failure_paths: set[Path] = set()
            for task_id, task_failures in failures_by_task.items():
                ranked = sorted(
                    task_failures,
                    key=lambda episode: hashlib.sha256(
                        f"{self.shuffle_seed}:{episode.path.name}".encode()
                    ).digest(),
                )
                selected_failure_paths.update(
                    episode.path for episode in ranked[: counts[task_id]]
                )
            episodes = [
                episode
                for episode in episodes
                if episode.success or episode.path in selected_failure_paths
            ]
        if not episodes:
            raise ValueError("The Cosmos-Policy dataset contains no matching episodes")
        if expected_episode_count is not None and len(episodes) != int(
            expected_episode_count
        ):
            raise ValueError(
                f"Cosmos-Policy episode count is {len(episodes)}; "
                f"expected {expected_episode_count}"
            )
        total_frames = sum(episode.num_frames for episode in episodes)
        if expected_frame_count is not None and total_frames != int(
            expected_frame_count
        ):
            raise ValueError(
                f"Cosmos-Policy frame count is {total_frames}; "
                f"expected {expected_frame_count}"
            )
        self.episodes = tuple(episodes)
        self._cumulative_frames = np.cumsum(
            [episode.num_frames for episode in self.episodes], dtype=np.int64
        )
        if self.shuffle_pair and not self.include_wam:
            raise ValueError("shuffle_pair requires include_wam=true")
        self._pair_indices = (
            np.random.default_rng(self.shuffle_seed)
            .permutation(len(self))
            .astype(np.int64)
            if self.shuffle_pair
            else None
        )
        self._source_files: OrderedDict[Path, Any] = OrderedDict()
        self._cache_files: OrderedDict[Path, Any] = OrderedDict()
        if self.include_wam and verify_cache:
            self.validate_paired_cache()

    def __len__(self) -> int:
        return int(self._cumulative_frames[-1])

    def _resolve_index(self, index: int) -> tuple[CosmosRolloutEpisode, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        position = bisect.bisect_right(self._cumulative_frames, index)
        start = 0 if position == 0 else int(self._cumulative_frames[position - 1])
        return self.episodes[position], index - start

    def _source_file(self, episode: CosmosRolloutEpisode):
        handle = self._source_files.pop(episode.path, None)
        if handle is None:
            import h5py

            handle = h5py.File(episode.path, "r")
        self._source_files[episode.path] = handle
        while len(self._source_files) > self.max_open_files:
            _, old_handle = self._source_files.popitem(last=False)
            old_handle.close()
        return handle

    def _cache_file(self, episode: CosmosRolloutEpisode):
        assert self.paired_cache_dir is not None
        path = cosmos_rollout_cache_path(self.paired_cache_dir, episode.path)
        handle = self._cache_files.pop(path, None)
        if handle is None:
            import h5py

            handle = h5py.File(path, "r")
        self._cache_files[path] = handle
        while len(self._cache_files) > self.max_open_files:
            _, old_handle = self._cache_files.popitem(last=False)
            old_handle.close()
        return handle

    def _cache_frame(self, global_index: int) -> tuple[CosmosRolloutEpisode, int]:
        """Resolve the paired cache frame, optionally through a joint shuffle."""

        if self._pair_indices is not None:
            global_index = int(self._pair_indices[global_index])
        return self._resolve_index(global_index)

    def validate_paired_cache(self) -> None:
        """Validate every selected paired StarVLA cache file before training."""

        assert self.paired_cache_dir is not None
        for episode in self.episodes:
            path = cosmos_rollout_cache_path(self.paired_cache_dir, episode.path)
            if not path.is_file():
                raise FileNotFoundError(f"Missing Cosmos-Policy paired cache: {path}")
            import h5py

            with h5py.File(path, "r") as cache:
                schema = str(cache.attrs.get("schema_version", ""))
                if schema not in COMPATIBLE_COSMOS_POLICY_CACHE_SCHEMAS:
                    raise ValueError(f"{path}: unexpected schema_version {schema!r}")
                expected_shapes = {
                    "future_visual_latent": (episode.num_frames, 16, 2, 28, 28),
                    "completed": (episode.num_frames,),
                }
                if self.include_action:
                    expected_shapes["predicted_action"] = (
                        episode.num_frames,
                        16,
                        7,
                    )
                if self.include_value:
                    expected_shapes["value"] = (episode.num_frames,)
                for key, shape in expected_shapes.items():
                    actual = tuple(cache[key].shape) if key in cache else None
                    if actual != shape:
                        raise ValueError(
                            f"{path}: {key} shape {actual}; expected {shape}"
                        )
                if not np.asarray(cache["completed"], dtype=np.bool_).all():
                    raise ValueError(f"{path}: cache is incomplete")
                if not np.isfinite(cache["future_visual_latent"][:]).all():
                    raise ValueError(f"{path}: future_visual_latent is non-finite")
                if (
                    self.include_action
                    and not np.isfinite(cache["predicted_action"][:]).all()
                ):
                    raise ValueError(f"{path}: predicted_action is non-finite")
                if self.include_value and not np.isfinite(cache["value"][:]).all():
                    raise ValueError(f"{path}: value is non-finite")

    def _action_chunk(self, source: Any, frame_index: int) -> np.ndarray:
        stop = min(frame_index + self.action_horizon, source["actions"].shape[0])
        actions = np.asarray(source["actions"][frame_index:stop], dtype=np.float32)
        if actions.shape[0] < self.action_horizon:
            actions = np.concatenate(
                [
                    actions,
                    np.repeat(
                        actions[-1:],
                        self.action_horizon - actions.shape[0],
                        axis=0,
                    ),
                ],
                axis=0,
            )
        representation = self.action_representation or str(
            source.attrs.get("action_representation", "cosmos_signed_minus1_plus1")
        )
        if representation == "openpi_signed_minus1_plus1":
            return np.ascontiguousarray(actions)
        return openpi_actions_from_cosmos_rollout(actions)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode, frame_index = self._resolve_index(int(index))
        source = self._source_file(episode)
        primary = decode_cosmos_rollout_jpeg(source["primary_images_jpeg"][frame_index])
        wrist = decode_cosmos_rollout_jpeg(source["wrist_images_jpeg"][frame_index])
        if str(source.attrs.get("image_orientation", "cosmos")) != "openpi":
            primary, wrist = openpi_images_from_cosmos_rollout(primary, wrist)
        sample: dict[str, Any] = {
            "image": primary,
            "wrist_image": wrist,
            "state": openpi_state_from_cosmos_proprio(
                np.asarray(source["proprio"][frame_index], dtype=np.float32)
            ),
            "actions": self._action_chunk(source, frame_index),
            "prompt": episode.task_description,
        }
        if self.include_wam:
            pair_episode, pair_frame_index = self._cache_frame(int(index))
            cache = self._cache_file(pair_episode)
            sample["world_pilot_future_latent"] = np.asarray(
                cache["future_visual_latent"][pair_frame_index], dtype=np.float16
            )
            if self.include_value:
                sample["world_pilot_value"] = np.asarray(
                    cache["value"][pair_frame_index], dtype=np.float32
                )
            if self.include_action:
                action_prior = _align_action_prior_numpy(
                    np.asarray(
                        cache["predicted_action"][pair_frame_index], dtype=np.float32
                    ),
                    self.action_horizon,
                    source_frequency_hz=self.source_frequency_hz,
                    target_frequency_hz=self.target_frequency_hz,
                )
                sample["world_pilot_action_prior"] = action_prior
        return sample

    def close(self) -> None:
        """Close process-local HDF5 handles."""

        for handle in self._source_files.values():
            handle.close()
        self._source_files.clear()
        for handle in self._cache_files.values():
            handle.close()
        self._cache_files.clear()

    def __getstate__(self):
        self.close()
        state = self.__dict__.copy()
        state["_source_files"] = OrderedDict()
        state["_cache_files"] = OrderedDict()
        return state

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class WorldPilotAdvantageDataset:
    """Attach existing RECAP labels to Cosmos-Policy World Pilot frames."""

    def __init__(self, dataset: Any, advantage_dir: str | Path, advantage_tag: str):
        self._dataset = dataset
        root = Path(advantage_dir).expanduser().resolve()
        self._paths = {
            episode.path: cosmos_advantage_sidecar_path(
                root, advantage_tag, episode.path
            )
            for episode in dataset.episodes
        }
        self._files: OrderedDict[Path, Any] = OrderedDict()

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode, frame_index = self._dataset._resolve_index(index)
        sample = self._dataset[index]
        path = self._paths[episode.path]
        sidecar = self._files.pop(path, None)
        if sidecar is None:
            import h5py

            sidecar = h5py.File(path, "r")
        self._files[path] = sidecar
        while len(self._files) > 8:
            _, old = self._files.popitem(last=False)
            old.close()
        sample["advantage"] = bool(sidecar["advantage"][frame_index])
        return sample

    def __getstate__(self):
        for handle in self._files.values():
            handle.close()
        state = self.__dict__.copy()
        state["_files"] = OrderedDict()
        return state


class PreserveWorldPilotFieldsDataset:
    """Apply OpenPI transforms while retaining detached WAM fields."""

    def __init__(
        self,
        dataset: Any,
        transforms: list[Any],
        *,
        include_wam: bool,
        include_latent: bool,
        include_action: bool,
        include_value: bool = False,
    ):
        self._dataset = dataset
        self._transforms = tuple(transforms)
        self._include_wam = bool(include_wam)
        self._include_latent = bool(include_latent)
        self._include_action = bool(include_action)
        self._include_value = bool(include_value)

    def __len__(self) -> int:
        return len(self._dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self._dataset[index]
        preserved: dict[str, Any] = {"prompt": sample["prompt"]}
        if "advantage" in sample:
            preserved["advantage"] = sample["advantage"]
        if self._include_wam:
            if self._include_latent:
                preserved["world_pilot_future_latent"] = sample[
                    "world_pilot_future_latent"
                ]
            if self._include_action:
                preserved["world_pilot_action_prior"] = sample[
                    "world_pilot_action_prior"
                ]
            if self._include_value:
                preserved["world_pilot_value"] = sample["world_pilot_value"]
        transformed = dict(sample)
        if self._include_wam and not self._include_latent:
            transformed.pop("world_pilot_future_latent", None)
        if self._include_wam and not self._include_action:
            transformed.pop("world_pilot_action_prior", None)
        for transform in self._transforms:
            transformed = transform(transformed)
        transformed.update(preserved)
        return transformed


class WorldPilotDataLoaderImpl:
    """OpenPI-style iterator yielding observation, expert actions, and extras."""

    def __init__(self, data_config: Any, torch_loader: Any):
        self._data_config = data_config
        self._torch_loader = torch_loader

    def data_config(self) -> Any:
        return self._data_config

    @property
    def dataset(self) -> Any:
        return self._torch_loader.dataset

    @property
    def sampler(self) -> Any:
        """Expose the underlying sampler to RLinf's epoch-forwarding helper."""

        return self._torch_loader.sampler

    def __len__(self) -> int:
        return len(self._torch_loader)

    def set_epoch(self, epoch: int) -> None:
        sampler = getattr(self._torch_loader, "sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

    def __iter__(self):
        from openpi.models import model as openpi_model

        for batch in self._torch_loader:
            observation = openpi_model.Observation.from_dict(batch)
            extras = {
                key: batch[key]
                for key in (
                    "world_pilot_future_latent",
                    "world_pilot_action_prior",
                    "world_pilot_value",
                    "advantage",
                    "prompt",
                )
                if key in batch
            }
            yield observation, batch["actions"], extras


def build_openpi_world_pilot_dataloader(
    cfg: Any,
    *,
    world_size: int,
    rank: int,
) -> tuple[WorldPilotDataLoaderImpl, Any]:
    """Build a native OpenPI loader for a locked World Pilot frame cohort."""

    import openpi.transforms as transforms
    import torch
    from torch.utils.data import DataLoader

    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    data_cfg = cfg.data
    world_cfg = data_cfg.world_pilot
    config = get_openpi_config(
        cfg.actor.model.openpi.config_name,
        model_path=cfg.actor.model.model_path,
        batch_size=int(cfg.actor.micro_batch_size) * int(world_size),
        data_kwargs=cfg.actor.model.get("openpi_data"),
    )
    data_config = config.data.create(config.assets_dirs, config.model)
    if data_config.norm_stats is None:
        norm_stats_path = cfg.actor.model.get("openpi_data", {}).get("norm_stats_path")
        norm_stats_file = (
            None if norm_stats_path is None else Path(str(norm_stats_path)).expanduser()
        )
        if norm_stats_file is None or not norm_stats_file.is_file():
            raise ValueError("Native OpenPI normalization statistics are required")
        from openpi.shared import normalize as openpi_normalize

        payload = json.loads(norm_stats_file.read_text(encoding="utf-8"))
        payload = {"norm_stats": payload.get("norm_stats", payload)}
        data_config = dataclasses.replace(
            data_config,
            norm_stats=openpi_normalize.deserialize_json(json.dumps(payload)),
        )
    include_wam = bool(world_cfg.include_wam)
    pilot_cfg = cfg.actor.model.openpi.world_pilot
    source_frequency_hz = float(pilot_cfg.cosmos_action_frequency_hz)
    target_frequency_hz = float(pilot_cfg.pi05_action_frequency_hz)
    include_latent = bool(pilot_cfg.use_latent_steering)
    include_action = bool(pilot_cfg.use_action_steering)
    include_value = bool(pilot_cfg.get("use_value_steering", False))
    verify_cache = bool(world_cfg.get("verify_cache", True))
    action_horizon = int(cfg.actor.model.openpi.action_horizon)
    if action_horizon != int(pilot_cfg.action_horizon):
        raise ValueError(
            "OpenPI and World Pilot action horizons must match: "
            f"{action_horizon} != {int(pilot_cfg.action_horizon)}"
        )
    if include_wam != (include_latent or include_action or include_value):
        raise ValueError(
            "World Pilot data include_wam must match the selected steering arm"
        )
    task_description = world_cfg.get("task_description")
    episode_ids = world_cfg.get("episode_ids")
    dataset_task_index = world_cfg.get("dataset_task_index")
    frame_count = world_cfg.get("expected_frame_count")
    episode_count = world_cfg.get("expected_episode_count")
    source = str(world_cfg.get("source", "lerobot")).lower()
    source_names = world_cfg.get("source_names")
    selection_manifest = world_cfg.get("selection_manifest")
    if selection_manifest is not None:
        manifest = json.loads(
            Path(str(selection_manifest)).expanduser().read_text(encoding="utf-8")
        )
        selection_key = str(world_cfg.get("selection_manifest_key", source))
        if selection_key not in manifest:
            raise ValueError(
                f"Selection manifest has no cohort {selection_key!r}: "
                f"{selection_manifest}"
            )
        records = manifest[selection_key]
        source_names = [Path(record["path"]).name for record in records]
    if source == "lerobot":
        base_dataset = WorldPilotLeRobotTrainingDataset(
            dataset_dir=world_cfg.dataset_dir,
            paired_cache_dir=world_cfg.paired_cache_dir if include_wam else None,
            task_description=(
                None if task_description is None else str(task_description)
            ),
            expected_episode_ids=(
                None if episode_ids is None else [int(value) for value in episode_ids]
            ),
            expected_dataset_task_index=(
                None if dataset_task_index is None else int(dataset_task_index)
            ),
            expected_frame_count=(None if frame_count is None else int(frame_count)),
            action_horizon=action_horizon,
            include_wam=include_wam,
            include_action=include_action,
            include_value=include_value,
            shuffle_pair=bool(world_cfg.shuffle_pair),
            shuffle_seed=int(world_cfg.base_seed),
            verify_cache=verify_cache,
            max_open_files=int(world_cfg.max_open_files),
        )
    elif source == "cosmos_policy":
        base_dataset = WorldPilotCosmosPolicyTrainingDataset(
            dataset_dir=world_cfg.dataset_dir,
            paired_cache_dir=world_cfg.paired_cache_dir if include_wam else None,
            suite=str(world_cfg.get("suite", "libero_10")),
            task_description=(
                None if task_description is None else str(task_description)
            ),
            task_ids=world_cfg.get("task_ids"),
            episode_ids=world_cfg.get("episode_ids"),
            source_names=source_names,
            outcomes=world_cfg.get("outcomes"),
            max_failure_fraction=(
                None
                if world_cfg.get("max_failure_fraction") is None
                else float(world_cfg.max_failure_fraction)
            ),
            expected_episode_count=(
                None if episode_count is None else int(episode_count)
            ),
            expected_frame_count=(None if frame_count is None else int(frame_count)),
            action_horizon=action_horizon,
            include_wam=include_wam,
            include_action=include_action,
            include_value=include_value,
            action_representation=world_cfg.get("action_representation"),
            shuffle_pair=bool(world_cfg.shuffle_pair),
            shuffle_seed=int(world_cfg.base_seed),
            verify_cache=verify_cache,
            max_open_files=int(world_cfg.max_open_files),
        )
    else:
        raise ValueError(
            f"Unknown World Pilot data source {source!r}; "
            "expected 'lerobot' or 'cosmos_policy'"
        )
    base_dataset.source_frequency_hz = source_frequency_hz
    base_dataset.target_frequency_hz = target_frequency_hz
    if bool(pilot_cfg.get("use_recap_cfg", False)):
        base_dataset = WorldPilotAdvantageDataset(
            base_dataset,
            advantage_dir=world_cfg.advantage_dir,
            advantage_tag=world_cfg.advantage_tag,
        )
    transformed_dataset = PreserveWorldPilotFieldsDataset(
        base_dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            transforms.Normalize(
                data_config.norm_stats,
                use_quantiles=data_config.use_quantile_norm,
            ),
            *data_config.model_transforms.inputs,
        ],
        include_wam=include_wam,
        include_latent=include_latent,
        include_action=include_action,
        include_value=include_value,
    )

    sampler = None
    local_batch_size = int(cfg.actor.micro_batch_size)
    if torch.distributed.is_initialized():
        sampler = torch.utils.data.distributed.DistributedSampler(
            transformed_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=int(cfg.actor.get("seed", 0)),
            drop_last=True,
        )
    elif not bool(data_cfg.get("shuffle", True)):
        sampler = torch.utils.data.SequentialSampler(transformed_dataset)

    torch_loader = DataLoader(
        transformed_dataset,
        batch_size=local_batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=int(data_cfg.get("num_workers", 0)),
        drop_last=True,
        pin_memory=bool(data_cfg.get("pin_memory", True)),
        persistent_workers=int(data_cfg.get("num_workers", 0)) > 0,
    )
    return WorldPilotDataLoaderImpl(data_config, torch_loader), data_config


__all__ = [
    "PreserveWorldPilotFieldsDataset",
    "WorldPilotAdvantageDataset",
    "WorldPilotCosmosPolicyTrainingDataset",
    "WorldPilotDataLoaderImpl",
    "WorldPilotLeRobotTrainingDataset",
    "build_openpi_world_pilot_dataloader",
]
