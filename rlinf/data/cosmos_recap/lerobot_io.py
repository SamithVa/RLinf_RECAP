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

"""Exact state and packed-video readers for LeRobot v3 Cosmos inference."""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import numpy as np

from .contracts import LeRobotV3Episode


def read_openpi_episode_states(episode: LeRobotV3Episode) -> np.ndarray:
    """Read and validate all frame-aligned OpenPI states for one episode."""

    try:
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - explicit runtime dependency
        raise ImportError("pyarrow is required to read LeRobot v3 states") from exc

    table = pq.read_table(
        episode.data_path,
        columns=["episode_index", "frame_index", "observation.state"],
    )
    table = table.filter(pc.equal(table["episode_index"], episode.episode_index))
    table = table.sort_by([("frame_index", "ascending")])
    frame_indices = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
    if not np.array_equal(frame_indices, np.arange(episode.length, dtype=np.int64)):
        raise ValueError(
            f"Episode {episode.episode_index} frame indices are not contiguous"
        )
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
    if states.shape != (episode.length, 8):
        raise ValueError(
            f"Episode {episode.episode_index} states have shape {states.shape}; "
            f"expected {(episode.length, 8)}"
        )
    if not np.isfinite(states).all():
        raise ValueError(f"Episode {episode.episode_index} states are non-finite")
    return np.ascontiguousarray(states)


class PackedLeRobotV3FrameReader:
    """Decode exact episode-local frames from packed LeRobot v3 MP4 files."""

    def __init__(self, dataset_dir: str | Path, *, max_open_files: int = 4) -> None:
        """Initialize a small LRU of PyAV containers."""

        root = Path(dataset_dir).expanduser().resolve()
        info_path = root / "meta" / "info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"LeRobot v3 info.json is missing: {info_path}")
        if max_open_files < 1:
            raise ValueError("max_open_files must be positive")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        self.fps = float(info["fps"])
        self.max_open_files = int(max_open_files)
        self._containers: OrderedDict[Path, object] = OrderedDict()

    def _container(self, path: Path):
        import av

        container = self._containers.pop(path, None)
        if container is None:
            container = av.open(str(path))
            container.streams.video[0].codec_context.thread_count = 1
        self._containers[path] = container
        while len(self._containers) > self.max_open_files:
            _, oldest = self._containers.popitem(last=False)
            oldest.close()
        return container

    def read(
        self,
        episode: LeRobotV3Episode,
        frame_index: int,
        camera: Literal["primary", "wrist"],
    ) -> np.ndarray:
        """Decode one RGB frame using its packed absolute frame identity."""

        if not 0 <= frame_index < episode.length:
            raise IndexError(frame_index)
        if camera == "primary":
            path = episode.primary_video_path
            start_timestamp = episode.primary_from_timestamp
        elif camera == "wrist":
            path = episode.wrist_video_path
            start_timestamp = episode.wrist_from_timestamp
        else:
            raise ValueError(f"Unsupported camera: {camera!r}")
        absolute_index = round(start_timestamp * self.fps) + int(frame_index)
        container = self._container(path)
        stream = container.streams.video[0]
        time_base = float(stream.time_base)
        rate = stream.average_rate or stream.guessed_rate
        if rate is None:
            raise RuntimeError(f"Packed video has no frame rate: {path}")
        stream_fps = float(rate)
        target_pts = int((absolute_index / stream_fps) / time_base)
        container.seek(target_pts, stream=stream, backward=True, any_frame=False)
        closest = None
        closest_difference = float("inf")
        for frame in container.decode(video=0):
            current_index = int(round(float(frame.pts * time_base) * stream_fps))
            difference = abs(current_index - absolute_index)
            if difference < closest_difference:
                closest = frame
                closest_difference = difference
            if current_index > absolute_index and difference > closest_difference:
                break
            if current_index > absolute_index + 5:
                break
        if closest is None or closest_difference > 1:
            raise RuntimeError(
                f"Could not decode packed frame {absolute_index} from {path}"
            )
        return np.ascontiguousarray(
            closest.to_ndarray(format="rgb24"),
            dtype=np.uint8,
        )

    def close(self) -> None:
        """Close all cached PyAV containers."""

        for container in self._containers.values():
            container.close()
        self._containers.clear()

    def invalidate(self, path: str | Path) -> None:
        """Drop one cached container after a decode failure.

        A malformed or truncated video can leave a PyAV container in an
        unusable state. Removing it lets a continue-on-error caller isolate
        the episode without poisoning later episodes that share the reader.
        """

        path = Path(path).expanduser().resolve()
        container = self._containers.pop(path, None)
        if container is not None:
            container.close()

    def __enter__(self) -> "PackedLeRobotV3FrameReader":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


__all__ = ["PackedLeRobotV3FrameReader", "read_openpi_episode_states"]
