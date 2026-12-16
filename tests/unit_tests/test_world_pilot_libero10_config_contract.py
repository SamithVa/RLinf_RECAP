# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Static contracts for the complete LIBERO-10 World Pilot matrix."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(relative_path: str):
    return OmegaConf.load(REPO_ROOT / relative_path)


def test_libero10_training_step_contract() -> None:
    cfg = _load("examples/sft/config/pi05_libero10_world_pilot_base.yaml")
    assert cfg.runner.max_epochs == 5
    assert cfg.runner.max_steps == 18_115
    assert cfg.runner.save_interval == 3_623
    assert cfg.experiment.expected_steps_per_epoch == 3_623
    assert cfg.experiment.expected_steps == 18_115
    assert cfg.data.world_pilot.expected_episode_count == 379
    assert cfg.data.world_pilot.expected_frame_count == 101_469
    assert tuple(cfg.data.world_pilot.expected_dataset_task_indices) == tuple(range(10))
    assert cfg.data.world_pilot.task_description is None
    assert cfg.data.world_pilot.episode_ids is None
    assert cfg.actor.model.openpi.image_augmentation_mode == "none"


def test_libero10_training_arms_keep_e4_e5_out_of_training() -> None:
    expected = {
        "e0": ("baseline", False, False, False),
        "e1": ("latent_steering", True, True, False),
        "e2": ("action_steering", True, False, True),
        "e3": ("full", True, True, True),
        "e4": ("joint_shuffle", True, True, True),
        "e5": ("full_no_dropout", True, True, True),
    }
    for suffix, (arm, enabled, use_latent, use_action) in expected.items():
        cfg = _load(f"examples/sft/config/pi05_libero10_world_pilot_{suffix}.yaml")
        world_pilot = cfg.actor.model.openpi.world_pilot
        assert cfg.experiment.arm == arm
        assert world_pilot.enabled is enabled
        assert world_pilot.use_latent_steering is use_latent
        assert world_pilot.use_action_steering is use_action


def test_libero10_evaluation_contract_and_controls() -> None:
    expected = {
        "e0": ("baseline", False, "none"),
        "e1": ("latent_steering", True, "none"),
        "e2": ("action_steering", True, "none"),
        "e3": ("full", True, "none"),
        "e4": ("joint_shuffle", True, "joint_shuffle"),
        "e5": ("zero_condition", True, "zero"),
    }
    for suffix, (arm, online_enabled, intervention) in expected.items():
        cfg = _load(f"evaluations/libero/pi05_libero10_world_pilot_{suffix}.yaml")
        assert cfg.experiment.arm == arm
        assert cfg.defaults[0] == "pi05_libero10_world_pilot/common"
        assert cfg.rollout.online_world_pilot.enabled is online_enabled
        assert (
            cfg.rollout.online_world_pilot.get("intervention_mode", "none")
            == intervention
        )


@pytest.mark.parametrize(
    "suite", ["libero_10", "libero_spatial", "libero_object", "libero_goal"]
)
def test_world_pilot_evaluator_accepts_all_four_suites(suite: str) -> None:
    from evaluations.eval_pi05_libero10_world_pilot import _validate_contract

    cfg = OmegaConf.create(
        {
            "experiment": {"suite": suite, "task_id": None},
            "runner": {"expected_num_trajectories": 500},
            "env": {
                "eval": {"task_id_filter": list(range(10)), "episodes_per_task": 50}
            },
        }
    )
    _validate_contract(cfg)


@pytest.mark.parametrize(
    ("suite", "expected_filter"), [("all", None), ("libero_object", {"libero_object"})]
)
def test_cosmos_policy_dataset_suite_filter(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    suite: str,
    expected_filter: set[str] | None,
) -> None:
    from rlinf.data.cosmos_recap import world_pilot_training

    def read_episodes(dataset_dir: Path, *, suites: set[str] | None, **kwargs):
        assert dataset_dir == tmp_path
        assert suites == expected_filter
        return [SimpleNamespace(num_frames=12)]

    monkeypatch.setattr(
        world_pilot_training, "read_cosmos_rollout_episodes", read_episodes
    )
    dataset = world_pilot_training.WorldPilotCosmosPolicyTrainingDataset(
        dataset_dir=tmp_path,
        paired_cache_dir=None,
        suite=suite,
        task_description=None,
        task_ids=None,
        episode_ids=None,
        source_names=None,
        outcomes=None,
        expected_episode_count=1,
        expected_frame_count=12,
        action_horizon=16,
        include_wam=False,
        include_action=False,
    )
    assert len(dataset) == 12


def test_libero10_benchmark_and_lerobot_ids_are_explicitly_mapped() -> None:
    from rlinf.data.cosmos_recap.contracts import libero10_benchmark_task_id

    # LeRobot task index 9 is benchmark task 7, the mismatch that previously
    # caused task-7 training/evaluation joins to select the wrong instruction.
    assert (
        libero10_benchmark_task_id(
            "put both the alphabet soup and the cream cheese box in the basket"
        )
        == 7
    )
    assert (
        libero10_benchmark_task_id("turn on the stove and put the moka pot on it") == 2
    )
