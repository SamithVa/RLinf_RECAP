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

"""Tests for the Cosmos takeover collector, live view and source merge."""

from __future__ import annotations

import argparse

import numpy as np
import pytest

from toolkits.cosmos_recap.collect_cosmos_takeover_rollouts import (
    EnvSlot,
    cosmos_env_actions,
)
from toolkits.cosmos_recap.merge_rollout_sources import renamed
from toolkits.cosmos_recap.takeover_live_view import LiveView


def _args(**overrides) -> argparse.Namespace:
    values = {
        "mode": "takeover",
        "handback": "never",
        "drop_delta": 0.15,
        "confirm": 2,
        "min_takeover": 2,
        "max_takeover": 8,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _run(slot: EnvSlot, values: list[float], args) -> list[bool]:
    return [slot.decide(value, args) for value in values]


def test_takeover_needs_confirmed_drop_and_never_hands_back():
    slot = EnvSlot()
    slot.start(8, 0)
    # One low reading is noise; the second consecutive one triggers.
    decisions = _run(slot, [0.2, 0.6, 0.4, 0.6, 0.4, 0.4, 0.9, 0.9], _args())
    assert decisions == [False, False, False, False, False, True, True, True]
    assert slot.num_takeovers == 1


def test_recover_handback_returns_control_at_pre_drop_peak():
    slot = EnvSlot()
    slot.start(8, 0)
    args = _args(handback="recover")
    decisions = _run(slot, [0.6, 0.4, 0.4, 0.5, 0.6, 0.6], args)
    assert decisions == [False, False, True, True, False, False]


@pytest.mark.parametrize(
    ("mode", "expected"), [("student", False), ("cosmos", True), ("manual", False)]
)
def test_fixed_modes_ignore_value_drops(mode, expected):
    slot = EnvSlot()
    slot.start(9, 3)
    assert _run(slot, [0.9, 0.1, 0.1, 0.1], _args(mode=mode)) == [expected] * 4


def test_manual_clicks_switch_controller():
    slot = EnvSlot()
    slot.start(9, 3)
    args = _args(mode="manual")
    slot.apply_command("cosmos")
    assert slot.decide(0.5, args)
    slot.apply_command("student")
    assert not slot.decide(0.5, args)
    assert slot.num_takeovers == slot.manual_takeovers == 1


def test_cosmos_actions_unnormalize_with_signed_gripper():
    stats = {"actions_min": [-1.0] * 6 + [-1.0], "actions_max": [3.0] * 6 + [1.0]}
    actions = np.array([[[-1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.3]]], dtype=np.float32)
    converted = cosmos_env_actions(actions, stats)
    np.testing.assert_allclose(converted[0, 0, :3], [-1.0, 1.0, 3.0])
    assert converted[0, 0, -1] == 1.0


def test_live_view_queues_commands_and_reopens_rewound_episode():
    view = LiveView(num_envs=1, total=1)
    view.start_episode(0, 8, 0)
    view.chunk(0, 0.4, False)
    view.chunk(0, 0.6, True)
    assert view.command({"env": ["0"], "action": ["back"]})
    assert view.command({"env": ["0"], "action": ["back"]})
    assert not view.command({"env": ["0"], "action": ["save"]})  # still running
    assert view.has_rewind()
    assert view.take_commands() == {0: ["back", "back"]}

    view.finish(0, success=True)
    assert view.snapshot()["successes"] == 1
    view.rewind(0, num_queries=1)
    state = view.snapshot()
    assert state["done"] == 0 and state["successes"] == 0
    assert state["envs"][0]["active"] and state["envs"][0]["values"] == [0.4]


def test_merge_renames_episode_id():
    name = "episode_data--suite=libero_10--x--task=8--ep=8003--success=True--regen_demo.hdf5"
    assert renamed(name, 20000) == name.replace("ep=8003", "ep=28003")
    with pytest.raises(ValueError):
        renamed("no_episode.hdf5", 1)
