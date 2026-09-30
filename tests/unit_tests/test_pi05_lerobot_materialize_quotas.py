# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Tests for deterministic PI0.5 rollout materialization quotas."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from toolkits.cosmos_recap.materialize_pi05_lerobot_rollouts import (
    Episode,
    quotas_from_manifest,
    select_episode_cell_quotas,
    select_episode_quotas,
    validate_collected_actions,
)


def _episodes() -> list[tuple[Episode, bool]]:
    return [
        (
            Episode(
                data_path=Path(f"/seed_{seed}/task_{task}/episode_{index}.parquet"),
                episode_index=index,
                task_id=task,
                task_description=f"task {task}",
                length=16,
            ),
            success,
        )
        for task in range(10)
        for success in (True, False)
        for seed in (42, 43)
        for index in range(4)
    ]


def test_exact_quotas_across_multiple_sources_are_deterministic():
    episodes = _episodes()
    first = select_episode_quotas(
        episodes, successes_per_task=3, failures_per_task=2, seed=7
    )
    second = select_episode_quotas(
        list(reversed(episodes)), successes_per_task=3, failures_per_task=2, seed=7
    )
    assert first == second
    counts = Counter((episode.task_id, success) for episode, success in first)
    assert all(counts[task, True] == 3 for task in range(10))
    assert all(counts[task, False] == 2 for task in range(10))


def test_insufficient_task_outcome_cell_is_rejected():
    episodes = [item for item in _episodes() if item[0].task_id != 4 or item[1]]
    with pytest.raises(ValueError, match="Task 4 success=False"):
        select_episode_quotas(
            episodes, successes_per_task=3, failures_per_task=2, seed=7
        )


def test_exact_variable_quotas_from_cohort_manifest(tmp_path):
    manifest = tmp_path / "cohort.json"
    cells = [
        {
            "task_id": task,
            "success": success,
            "selected_per_source": 1 + task % (4 if success else 3),
        }
        for task in range(10)
        for success in (True, False)
    ]
    manifest.write_text(json.dumps({"cells": cells}))
    quotas = quotas_from_manifest(manifest)
    selected = select_episode_cell_quotas(_episodes(), quotas=quotas, seed=42)
    counts = Counter((episode.task_id, success) for episode, success in selected)
    assert all(
        counts[task, True] == 1 + task % 4 and counts[task, False] == 1 + task % 3
        for task in range(10)
    )
    assert len(selected) == sum(1 + task % 4 + 1 + task % 3 for task in range(10))


def test_collected_actions_require_signed_libero_gripper():
    actions = np.zeros((2, 7), dtype=np.float32)
    actions[:, -1] = [-1, 1]
    validate_collected_actions(actions)
    actions[0, -1] = 0
    with pytest.raises(ValueError, match="signed -1/\\+1"):
        validate_collected_actions(actions)
