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

"""LeRobot v3 single-task dataset with optional frozen Cosmos conditioning."""

from __future__ import annotations

import bisect
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from .cache import cosmos_cache_path, validate_cosmos_cache
from .contracts import (
    LeRobotV3Episode,
    normalize_task_description,
    read_lerobot_v3_episodes,
)
from .lerobot_io import PackedLeRobotV3FrameReader, read_openpi_episode_states
from .normalization import lerobot_v3_fingerprint


def _read_openpi_episode_actions(episode: LeRobotV3Episode) -> np.ndarray:
    """Read and validate all frame-aligned actions for one episode."""

    try:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - explicit runtime dependency
        raise ImportError("pyarrow is required to read LeRobot v3 actions") from exc

    table = pq.read_table(
        episode.data_path,
        columns=["episode_index", "frame_index", "action"],
    )
    table = table.filter(pc.equal(table["episode_index"], episode.episode_index))
    table = table.sort_by([("frame_index", "ascending")])
    frame_indices = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
    if not np.array_equal(frame_indices, np.arange(episode.length, dtype=np.int64)):
        raise ValueError(
            f"Episode {episode.episode_index} frame indices are not contiguous"
        )
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
    if actions.shape != (episode.length, 7):
        raise ValueError(
            f"Episode {episode.episode_index} actions have shape {actions.shape}; "
            f"expected {(episode.length, 7)}"
        )
    if not np.isfinite(actions).all():
        raise ValueError(f"Episode {episode.episode_index} actions are non-finite")
    gripper = actions[:, -1]
    if (
        not np.isclose(gripper, np.round(gripper), atol=1e-6, rtol=0.0).all()
        or not np.isin(np.round(gripper), (0.0, 1.0)).all()
    ):
        raise ValueError(
            f"Episode {episode.episode_index} gripper actions must use OpenPI [0, 1]"
        )
    return np.ascontiguousarray(actions)


class CosmosLeRobotTrainingDataset:
    """Read one task from LeRobot v3 with optional precomputed Cosmos fields.

    The dataset deliberately joins cache files by the LeRobot suite and episode
    index. It never joins LeRobot and Cosmos-policy rollout files by numeric task
    id; task descriptions are used for selection so dataset-specific numbering
    cannot silently select a different task.
    """

    def __init__(
        self,
        *,
        dataset_dir: str | Path,
        cache_dir: str | Path | None,
        action_horizon: int,
        task_ids: list[int] | tuple[int, ...] | None = None,
        task_description: str | None = None,
        include_cosmos: bool = True,
        cosmos_value_override: float | None = None,
        verify_cache: bool = True,
        max_open_files: int = 8,
        max_episodes: int = 0,
    ) -> None:
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        self.cache_dir = (
            Path(cache_dir).expanduser().resolve() if cache_dir is not None else None
        )
        self.action_horizon = int(action_horizon)
        self.include_cosmos = bool(include_cosmos)
        self.cosmos_value_override = (
            None if cosmos_value_override is None else float(cosmos_value_override)
        )
        self.verify_cache = bool(verify_cache)
        self.max_open_files = int(max_open_files)
        if self.action_horizon < 1:
            raise ValueError("action_horizon must be positive")
        if self.max_open_files < 1:
            raise ValueError("max_open_files must be positive")
        if max_episodes < 0:
            raise ValueError("max_episodes must be non-negative")
        if self.include_cosmos and self.cache_dir is None:
            raise ValueError("cache_dir is required when include_cosmos=true")
        if self.cosmos_value_override is not None:
            if not self.include_cosmos:
                raise ValueError("cosmos_value_override requires include_cosmos=true")
            if not 0.0 <= self.cosmos_value_override <= 1.0:
                raise ValueError("cosmos_value_override must be between 0 and 1")

        episodes = read_lerobot_v3_episodes(self.dataset_dir)
        selected_ids = {int(task_id) for task_id in task_ids or ()}
        if selected_ids:
            episodes = [
                episode for episode in episodes if episode.task_id in selected_ids
            ]
        if task_description is not None:
            normalized = normalize_task_description(task_description)
            episodes = [
                episode
                for episode in episodes
                if normalize_task_description(episode.task_description) == normalized
            ]
        if max_episodes:
            episodes = episodes[:max_episodes]
        if not episodes:
            raise ValueError("No LeRobot v3 episodes matched the requested task")
        self.episodes = tuple(episodes)
        self.dataset_fingerprint = lerobot_v3_fingerprint(self.dataset_dir)
        self._cumulative_frames = np.cumsum(
            [episode.length for episode in self.episodes], dtype=np.int64
        )
        self._arrays: OrderedDict[int, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._cache_files: OrderedDict[Path, Any] = OrderedDict()
        self._frame_reader = PackedLeRobotV3FrameReader(
            self.dataset_dir,
            max_open_files=self.max_open_files,
        )
        if self.include_cosmos and self.verify_cache:
            self.validate_cosmos_cache()

    def __len__(self) -> int:
        return int(self._cumulative_frames[-1])

    def _resolve_index(self, index: int) -> tuple[LeRobotV3Episode, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_position = bisect.bisect_right(self._cumulative_frames, index)
        start = (
            0
            if episode_position == 0
            else int(self._cumulative_frames[episode_position - 1])
        )
        return self.episodes[episode_position], index - start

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
        assert self.cache_dir is not None
        path = cosmos_cache_path(
            self.cache_dir,
            episode.suite,
            episode.episode_index,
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

    def validate_cosmos_cache(self) -> None:
        """Validate every selected episode's cache identity and tensor shapes."""

        assert self.cache_dir is not None
        for episode in self.episodes:
            path = cosmos_cache_path(
                self.cache_dir,
                episode.suite,
                episode.episode_index,
            )
            validate_cosmos_cache(
                path,
                dataset_fingerprint=self.dataset_fingerprint,
                suite=episode.suite,
                episode_index=episode.episode_index,
                num_frames=episode.length,
            )

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode, frame_index = self._resolve_index(int(index))
        states, actions = self._arrays_for(episode)
        stop = min(frame_index + self.action_horizon, episode.length)
        action_chunk = actions[frame_index:stop]
        if action_chunk.shape[0] < self.action_horizon:
            action_chunk = np.concatenate(
                (
                    action_chunk,
                    np.repeat(
                        action_chunk[-1:],
                        self.action_horizon - action_chunk.shape[0],
                        axis=0,
                    ),
                ),
                axis=0,
            )
        sample: dict[str, Any] = {
            "image": self._frame_reader.read(episode, frame_index, "primary"),
            "wrist_image": self._frame_reader.read(episode, frame_index, "wrist"),
            "state": np.ascontiguousarray(states[frame_index]),
            "actions": np.ascontiguousarray(action_chunk),
            "prompt": episode.task_description,
            # Cosmos-only has no RECAP labels. False selects the base prompt;
            # the arm also sets unconditional_prob=1 for an explicit ablation.
            "advantage": np.bool_(False),
            "advantage_continuous": np.float32(0.0),
        }
        if self.include_cosmos:
            cache = self._cache_file(episode)
            sample["cosmos_future_latent"] = np.asarray(
                cache["future_visual_latent"][frame_index], dtype=np.float16
            )
            value = (
                cache["value"][frame_index]
                if self.cosmos_value_override is None
                else self.cosmos_value_override
            )
            sample["cosmos_value"] = np.float32(value)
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
        except Exception:  # pragma: no cover - destructor best effort
            pass


__all__ = ["CosmosLeRobotTrainingDataset"]
