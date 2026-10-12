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
from types import SimpleNamespace

import numpy as np
import pytest

from toolkits.cosmos_recap.collect_cosmos_takeover_rollouts import (
    EnvSlot,
    cosmos_env_actions,
    rewind_for_takeover,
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


@pytest.mark.parametrize("offset, restored", [(0, 48), (2, 16), (8, 0)])
def test_takeover_rewind_restores_latest_peak_and_removes_failed_branch(
    offset, restored
):
    slot = EnvSlot()
    slot.start(9, 0)
    for values in slot.frames.values():
        values.extend(range(96))
    slot.queries = [{"step": step} for step in range(0, 96, 16)]
    for index, value in enumerate([0.2, 0.8, 0.6, 0.8, 0.7, 0.6, 0.6]):
        slot.checkpoints.append(
            {
                "sim": f"sim-{index}",
                "frames": index * 16,
                "queries": index,
                "in_takeover": False,
                "peak": max([0.2, 0.8][: min(index + 1, 2)]),
                "value": value,
                "cosmos_seed": 100 + index,
            }
        )
    slot.in_takeover, slot.peak, slot.num_takeovers = True, 0.8, 1
    restores = []

    def restore(init_state, id):
        restores.append((init_state, id))
        return ["restored-observation"]

    env = SimpleNamespace(
        env=SimpleNamespace(set_init_state=restore),
        current_raw_obs=["untouched", "damaged"],
        _elapsed_steps=np.array([77, 96]),
        _pending_done=np.array([True, True]),
        _last_raw_terminations=np.array([True, True]),
        _last_raw_truncations=np.array([True, True]),
        success_once=np.array([True, True]),
    )
    event = rewind_for_takeover(env, slot, 1, 0.6, offset)
    assert restores == [([f"sim-{restored // 16}"], [1])]
    assert env.current_raw_obs == ["untouched", "restored-observation"]
    np.testing.assert_array_equal(env._elapsed_steps, [77, restored])
    for name in (
        "_pending_done",
        "_last_raw_terminations",
        "_last_raw_truncations",
        "success_once",
    ):
        np.testing.assert_array_equal(getattr(env, name), [True, False])
    assert all(values == list(range(restored)) for values in slot.frames.values())
    assert [query["step"] for query in slot.queries] == list(range(0, restored, 16))
    assert len(slot.checkpoints) == restored // 16
    assert slot.in_takeover and slot.peak == slot.takeover_peak == 0.8
    assert slot.num_takeovers == slot.rewinds == 1
    assert event == {
        "trigger_step": 96,
        "trigger_value": 0.6,
        "peak_value": 0.8,
        "restore_step": restored,
        "restore_value": {48: 0.8, 16: 0.8, 0: 0.2}[restored],
        "restore_seed": 100 + restored // 16,
        "discarded_steps": 96 - restored,
    }
    assert slot.takeover_events == [event]


def test_takeover_rewind_requires_a_scored_student_checkpoint():
    slot = EnvSlot()
    slot.start(0, 0)
    slot.checkpoints = [{"value": 0.9, "in_takeover": True}]
    with pytest.raises(RuntimeError, match="scored student checkpoint"):
        rewind_for_takeover(None, slot, 0, 0.5)


def test_takeover_rewind_rejects_negative_offset():
    with pytest.raises(ValueError, match="nonnegative"):
        rewind_for_takeover(None, EnvSlot(), 0, 0.5, -1)


def _failed_recovery_case():
    slot = EnvSlot()
    slot.start(9, 0)
    for frames in slot.frames.values():
        frames.extend(range(64))
    slot.queries = [
        {"step": n * 16, "value": v} for n, v in enumerate([0.2, 0.9, 0.4, 0.3])
    ]
    slot.checkpoints = [
        {
            "sim": f"sim-{n}",
            "frames": n * 16,
            "queries": n,
            "in_takeover": False,
            "peak": max([0.2, 0.9][: min(n + 1, 2)]),
            "value": v,
            "cosmos_seed": 100 + n,
        }
        for n, v in enumerate([0.2, 0.9, 0.4, 0.3])
    ]
    slot.active, slot.peak = False, 0.9
    restores = []

    def restore(init_state, id):
        restores.append((init_state, id))
        return ["restored"]

    env = SimpleNamespace(
        env=SimpleNamespace(set_init_state=restore),
        current_raw_obs=["damaged"],
        _elapsed_steps=np.array([64]),
        _pending_done=np.array([True]),
        _last_raw_terminations=np.array([False]),
        _last_raw_truncations=np.array([True]),
        success_once=np.array([False]),
    )
    return slot, env, restores


def test_failure_recovery_uses_original_student_bank_and_skips_duplicate_states():
    from toolkits.cosmos_recap.collect_cosmos_takeover_rollouts import (
        recover_failed_episode,
    )

    slot, env, restores = _failed_recovery_case()
    assert recover_failed_episode(env, slot, 0, [0, 1, 32])
    assert slot.active and slot.in_takeover and slot.num_takeovers == 1
    assert slot.pending_restore_seed == 101
    assert slot.takeover_events[-1]["restore_step"] == 16
    assert len(slot.recovery_checkpoints) == 4
    for frames in slot.frames.values():
        frames.extend(range(16, 64))
    slot.checkpoints.append({"value": 1.0, "in_takeover": True, "frames": 48})
    slot.active = False
    assert recover_failed_episode(env, slot, 0, [0, 1, 32])
    assert slot.takeover_events[-1]["restore_step"] == 0
    assert slot.takeover_events[0]["attempt_success"] is False
    assert slot.pending_restore_seed == 100
    slot.active = False
    assert not recover_failed_episode(env, slot, 0, [0, 1, 32])
    assert slot.recovery_attempts == 3 and slot.rewinds == 2
    assert restores == [(["sim-1"], [0]), (["sim-0"], [0])]


def test_failure_recovery_skips_peak_already_attempted_by_value_trigger():
    from toolkits.cosmos_recap.collect_cosmos_takeover_rollouts import (
        recover_failed_episode,
    )

    slot, env, _ = _failed_recovery_case()
    slot.in_takeover, slot.num_takeovers = True, 1
    rewind_for_takeover(env, slot, 0, 0.3)
    for frames in slot.frames.values():
        frames.extend(range(16, 64))
    slot.active = False
    assert recover_failed_episode(env, slot, 0, [0, 1, 32])
    assert slot.takeover_events[-1]["restore_step"] == 0
    assert slot.recovery_attempts == 2


@pytest.mark.parametrize("active,success", [(True, False), (False, True)])
def test_failure_recovery_keeps_running_or_successful_episode(active, success):
    from toolkits.cosmos_recap.collect_cosmos_takeover_rollouts import (
        recover_failed_episode,
    )

    slot, env, restores = _failed_recovery_case()
    slot.active, slot.success = active, success
    assert not recover_failed_episode(env, slot, 0, [0, 1])
    assert not restores
