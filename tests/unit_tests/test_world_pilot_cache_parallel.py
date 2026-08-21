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

"""Contracts for multi-GPU World Pilot cache scheduling."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from toolkits.cosmos_recap.cache_world_pilot_pairs import (
    _partition_episodes_by_frames,
    _resolve_gpu_ids,
)


def _episodes(*lengths: int) -> tuple[SimpleNamespace, ...]:
    return tuple(
        SimpleNamespace(episode_index=index, length=length)
        for index, length in enumerate(lengths)
    )


def test_gpu_ids_respect_launcher_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,6,7")

    assert _resolve_gpu_ids(2, None) == ("4", "6")
    assert _resolve_gpu_ids(1, "7") == ("7",)

    with pytest.raises(ValueError, match="only allocates 3"):
        _resolve_gpu_ids(4, None)


def test_gpu_ids_reject_duplicates_and_nonpositive_count() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        _resolve_gpu_ids(2, "0,0")
    with pytest.raises(ValueError, match="must be positive"):
        _resolve_gpu_ids(0, None)


def test_episode_shards_are_disjoint_and_frame_balanced() -> None:
    episodes = _episodes(10, 9, 8, 7, 6, 5)

    shards = _partition_episodes_by_frames(episodes, 3)

    assert len(shards) == 3
    assert sorted(
        episode.episode_index for shard in shards for episode in shard
    ) == list(range(len(episodes)))
    loads = [sum(episode.length for episode in shard) for shard in shards]
    assert loads == [15, 15, 15]
