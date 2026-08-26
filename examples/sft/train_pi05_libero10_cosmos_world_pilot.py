#!/usr/bin/env python3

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

"""Train one native OpenPI World Pilot arm on the Cosmos-Policy demo dataset.

This entry point is the Cosmos-Policy analog of
``train_pi05_libero10_world_pilot.py``: it validates the released
``nvidia--LIBERO-Cosmos-Policy/all_episodes`` cohort (500 episodes, success +
failure, all ten tasks) and the paired StarVLA ``.cosmos-visual-value.hdf5``
cache before importing the World Pilot worker.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import hydra
import torch.multiprocessing as mp
from omegaconf import DictConfig, OmegaConf

from rlinf.config import validate_cfg
from rlinf.data.cosmos_recap.rollouts import read_cosmos_rollout_episodes
from rlinf.runners.sft_runner import SFTRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement

mp.set_start_method("spawn", force=True)


EXPECTED_TASK_IDS = tuple(range(10))
EXPECTED_EPISODE_COUNT = 500
EXPECTED_FRAME_COUNT = 137_752
EXPECTED_SUCCESS_COUNT = 376
EXPECTED_FAILURE_COUNT = 124
EXPECTED_EPOCHS = 5
EXPECTED_STEPS_PER_EPOCH = 4_919
EXPECTED_STEPS = 24_595
TRAINING_ARMS = {"baseline", "latent_steering", "action_steering", "full"}


def _assert_equal(actual, expected, field: str) -> None:
    if actual != expected:
        raise ValueError(f"{field}={actual!r}; expected {expected!r}")


def _validate_dataset_contract(cfg: DictConfig) -> None:
    """Validate the complete Cosmos-Policy cohort and paired cache root."""

    world_cfg = cfg.data.world_pilot
    dataset_dir = Path(str(world_cfg.dataset_dir)).expanduser().resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Cosmos-Policy demo dataset is missing: {dataset_dir}")
    _assert_equal(str(world_cfg.source), "cosmos_policy", "data.world_pilot.source")
    episodes = read_cosmos_rollout_episodes(dataset_dir, suites={"libero_10"})
    task_ids = {int(episode.task_id) for episode in episodes}
    success = sum(1 for episode in episodes if episode.success)
    _assert_equal(len(episodes), EXPECTED_EPISODE_COUNT, "episode count")
    _assert_equal(
        sum(episode.num_frames for episode in episodes),
        EXPECTED_FRAME_COUNT,
        "frame count",
    )
    _assert_equal(task_ids, set(EXPECTED_TASK_IDS), "cosmos task ids")
    _assert_equal(success, EXPECTED_SUCCESS_COUNT, "success episode count")
    _assert_equal(
        len(episodes) - success, EXPECTED_FAILURE_COUNT, "failure episode count"
    )
    _assert_equal(
        int(world_cfg.expected_episode_count),
        EXPECTED_EPISODE_COUNT,
        "expected_episode_count",
    )
    _assert_equal(
        int(world_cfg.expected_frame_count),
        EXPECTED_FRAME_COUNT,
        "expected_frame_count",
    )
    configured_task_ids = tuple(int(value) for value in world_cfg.task_ids)
    _assert_equal(configured_task_ids, EXPECTED_TASK_IDS, "data.world_pilot.task_ids")
    _assert_equal(world_cfg.task_description, None, "task_description")
    _assert_equal(world_cfg.dataset_task_index, None, "dataset_task_index")
    _assert_equal(world_cfg.episode_ids, None, "episode_ids")
    configured_outcomes = tuple(bool(value) for value in world_cfg.outcomes)
    _assert_equal(configured_outcomes, (True, False), "data.world_pilot.outcomes")
    _assert_equal(str(world_cfg.suite), "libero_10", "data.world_pilot.suite")
    _assert_equal(str(world_cfg.selection), "all_tasks", "data.world_pilot.selection")
    _assert_equal(
        str(world_cfg.pair_schema),
        "starvla.cosmos-libero-visual-value.v3",
        "data.world_pilot.pair_schema",
    )
    _assert_equal(int(world_cfg.cosmos_action_horizon), 16, "cosmos_action_horizon")
    _assert_equal(
        str(world_cfg.pi05_action_representation),
        "openpi_normalized_gripper_0_1",
        "pi05_action_representation",
    )
    configured_path = Path(str(cfg.data.train_data_paths)).expanduser().resolve()
    _assert_equal(configured_path, dataset_dir, "data.train_data_paths")


def _validate_experiment_contract(cfg: DictConfig) -> None:
    """Reject accidental changes to the matched Cosmos-Policy comparison."""

    smoke = bool(cfg.experiment.get("smoke", False))
    expected_epochs = 1 if smoke else EXPECTED_EPOCHS
    expected_steps = EXPECTED_STEPS_PER_EPOCH if smoke else EXPECTED_STEPS
    _assert_equal(str(cfg.experiment.suite), "libero_10", "experiment.suite")
    _assert_equal(cfg.experiment.task_id, None, "experiment.task_id")
    _assert_equal(int(cfg.runner.max_epochs), expected_epochs, "runner.max_epochs")
    _assert_equal(int(cfg.runner.max_steps), expected_steps, "runner.max_steps")
    _assert_equal(
        int(cfg.runner.save_interval), EXPECTED_STEPS_PER_EPOCH, "runner.save_interval"
    )
    _assert_equal(
        int(cfg.experiment.expected_steps_per_epoch),
        EXPECTED_STEPS_PER_EPOCH,
        "expected_steps_per_epoch",
    )
    _assert_equal(int(cfg.experiment.expected_steps), expected_steps, "expected_steps")
    _assert_equal(
        int(cfg.actor.optim.total_training_steps),
        expected_steps,
        "optim.total_training_steps",
    )
    _assert_equal(int(cfg.actor.model.openpi.action_chunk), 10, "openpi.action_chunk")
    _assert_equal(
        str(cfg.actor.model.openpi.image_augmentation_mode),
        "none",
        "openpi.image_augmentation_mode",
    )
    _assert_equal(int(cfg.actor.model.action_dim), 7, "actor.model.action_dim")
    _assert_equal(int(cfg.actor.global_batch_size), 28, "actor.global_batch_size")
    _assert_equal(int(cfg.actor.micro_batch_size), 1, "actor.micro_batch_size")
    _assert_equal(
        int(cfg.actor.model.openpi.world_pilot.action_horizon),
        10,
        "world_pilot.action_horizon",
    )

    arm = str(cfg.experiment.arm)
    if arm not in TRAINING_ARMS:
        raise ValueError(
            f"{arm!r} is evaluation-only; train only {sorted(TRAINING_ARMS)}"
        )
    model_wp = cfg.actor.model.openpi.world_pilot
    data_wp = cfg.data.world_pilot
    expected = {
        "baseline": (False, False),
        "latent_steering": (True, False),
        "action_steering": (False, True),
        "full": (True, True),
    }[arm]
    _assert_equal(
        (bool(model_wp.use_latent_steering), bool(model_wp.use_action_steering)),
        expected,
        f"{arm} steering switches",
    )
    uses_wam = bool(data_wp.include_wam)
    _assert_equal(
        bool(data_wp.enabled), arm != "baseline", f"{arm} data.world_pilot.enabled"
    )
    _assert_equal(uses_wam, arm != "baseline", f"{arm} data.world_pilot.include_wam")
    _assert_equal(
        bool(model_wp.enabled), arm != "baseline", f"{arm} world_pilot.enabled"
    )
    if uses_wam:
        cache_dir = Path(str(data_wp.paired_cache_dir)).expanduser().resolve()
        if not cache_dir.is_dir():
            raise FileNotFoundError(
                "Cosmos-Policy steering arms require the StarVLA paired cache: "
                f"{cache_dir}."
            )
    if bool(cfg.actor.model.openpi.get("cosmos_recap", {}).get("enabled", False)):
        raise ValueError("World Pilot configs must not enable historical cosmos_recap")


def _load_world_pilot_worker():
    """Import the new worker only after cheap contract checks pass."""

    try:
        from rlinf.workers.sft.fsdp_world_pilot_worker import FSDPWorldPilotSftWorker
    except ImportError as error:
        raise RuntimeError(
            "The World Pilot SFT worker is not implemented; this launcher does "
            "not fall back to the historical Cosmos/RECAP worker."
        ) from error
    return FSDPWorldPilotSftWorker


@hydra.main(
    version_base="1.3",
    config_path="config",
    config_name="pi05_libero10_cosmos_world_pilot_e0",
)
def main(cfg: DictConfig) -> None:
    worker_cls = _load_world_pilot_worker()
    cfg = validate_cfg(cfg)
    _validate_experiment_contract(cfg)
    _validate_dataset_contract(cfg)
    logging.info(
        "Training PI0.5 World Pilot Cosmos-Policy LIBERO-10 arm=%s with config:\n%s",
        cfg.experiment.arm,
        json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2),
    )
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster)
    actor_group = worker_cls.create_group(cfg).launch(
        cluster,
        name=cfg.actor.group_name,
        placement_strategy=placement.get_strategy("actor"),
    )
    runner = SFTRunner(cfg=cfg, actor=actor_group)
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
