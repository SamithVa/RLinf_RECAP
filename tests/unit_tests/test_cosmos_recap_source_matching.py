# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Tests for matched self/Cosmos rollout-source preparation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pytest

from rlinf.data.cosmos_recap import (
    CosmosRolloutEpisode,
    parse_cosmos_episode_filename,
)
from toolkits.cosmos_recap.cache_cosmos_rollouts import _select_episodes
from toolkits.cosmos_recap.prepare_matched_rollout_sources import (
    select_failure_capped_reference,
    select_matched_sources,
)


def _episode(task_id: int, episode_id: int, success: bool) -> CosmosRolloutEpisode:
    name = (
        "episode_data--suite=libero_10--seed=0"
        f"--task={task_id}--ep={episode_id}--success={success}--regen_demo.hdf5"
    )
    return CosmosRolloutEpisode(
        path=Path("/rollouts") / name,
        identity=parse_cosmos_episode_filename(name),
        num_frames=100 + episode_id,
        task_description=f"task {task_id}",
    )


def test_matched_sources_are_deterministic_and_cell_exact():
    self_episodes = []
    cosmos_episodes = []
    for task_id in range(10):
        self_episodes.extend(
            _episode(task_id, task_id * 100 + index, True) for index in range(3)
        )
        self_episodes.extend(
            _episode(task_id, task_id * 100 + 10 + index, False) for index in range(2)
        )
        cosmos_successes = 2 if task_id == 3 else 4
        cosmos_failures = 1 if task_id == 1 else 3
        cosmos_episodes.extend(
            _episode(task_id, 10_000 + task_id * 100 + index, True)
            for index in range(cosmos_successes)
        )
        cosmos_episodes.extend(
            _episode(task_id, 10_000 + task_id * 100 + 10 + index, False)
            for index in range(cosmos_failures)
        )

    reference = select_failure_capped_reference(
        self_episodes,
        max_failure_fraction=0.4,
        seed=42,
    )
    first = select_matched_sources(reference, cosmos_episodes, seed=42)
    second = select_matched_sources(reference, cosmos_episodes, seed=42)
    assert [item.path.name for item in first[0]] == [
        item.path.name for item in second[0]
    ]
    assert [item.path.name for item in first[1]] == [
        item.path.name for item in second[1]
    ]
    self_counts = Counter((item.task_id, item.success) for item in first[0])
    cosmos_counts = Counter((item.task_id, item.success) for item in first[1])
    assert self_counts == cosmos_counts
    assert self_counts[3, True] == 2
    assert self_counts[1, False] == 1


def test_cache_selection_manifest_is_checked_before_sharding(tmp_path):
    episodes = [_episode(0, episode_id, True) for episode_id in range(4)]
    manifest = tmp_path / "cohort.json"
    manifest.write_text(
        json.dumps({"cosmos": [{"path": str(item.path)} for item in episodes]}),
        encoding="utf-8",
    )
    args = argparse.Namespace(
        source_name=None,
        selection_manifest=manifest,
        selection_manifest_key="cosmos",
        task_id=None,
        episode_id=None,
        suite="libero_10",
        outcome="all",
        num_shards=2,
        shard_index=1,
        max_episodes=0,
    )
    selected = _select_episodes(episodes, args)
    assert [item.episode_id for item in selected] == [1, 3]

    args.selection_manifest_key = "missing"
    with pytest.raises(ValueError, match="has no cohort"):
        _select_episodes(episodes, args)

    args.selection_manifest_key = "cosmos"
    args.source_name = ["not-in-the-manifest.hdf5"]
    with pytest.raises(ValueError, match="do not overlap"):
        _select_episodes(episodes, args)
