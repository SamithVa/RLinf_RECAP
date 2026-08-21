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

"""Train one task-7 PI0.5 World Pilot arm.

The entry point is deliberately separate from the historical Cosmos/RECAP
launcher. It validates the LeRobot task identity and the fixed pilot contract
before importing the new worker, so an incomplete World Pilot implementation
cannot silently fall back to an old model or to the wrong numeric task id.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import hydra
import torch.multiprocessing as mp
from omegaconf import DictConfig, OmegaConf

from rlinf.config import validate_cfg
from rlinf.data.cosmos_recap.contracts import (
    normalize_task_description,
    read_lerobot_v3_episodes,
)
from rlinf.runners.sft_runner import SFTRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement

mp.set_start_method("spawn", force=True)


TASK_ID = 7
TASK_NAME = "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket"
TASK_DESCRIPTION = "put both the alphabet soup and the cream cheese box in the basket"
DATASET_TASK_INDEX = 9
EXPECTED_FRAME_COUNT = 11_494
EXPECTED_EPISODE_IDS = (
    7,
    9,
    25,
    29,
    30,
    41,
    63,
    74,
    82,
    83,
    96,
    98,
    124,
    135,
    148,
    160,
    161,
    163,
    171,
    174,
    188,
    195,
    196,
    205,
    208,
    221,
    222,
    223,
    237,
    246,
    250,
    256,
    265,
    266,
    275,
    281,
    286,
    289,
    293,
    297,
    318,
    331,
    373,
)
EXPECTED_EPOCHS = 5
EXPECTED_STEPS_PER_EPOCH = 410
EXPECTED_STEPS = 2_050
TRAINING_CONTRACTS = {
    # Original task-7 pilot used for the E0-E3 comparison matrix.
    "task7_pilot": {
        "epochs": EXPECTED_EPOCHS,
        "steps_per_epoch": EXPECTED_STEPS_PER_EPOCH,
        "steps": EXPECTED_STEPS,
        "save_interval": EXPECTED_STEPS,
    },
    # Continued E3 fine-tuning from the user's global_step_2000 checkpoint.
    "task7_finetune_3000": {
        "epochs": 8,
        "steps_per_epoch": EXPECTED_STEPS_PER_EPOCH,
        "steps": 3_000,
        "save_interval": 500,
    },
    # Three-GPU continuation used when only physical GPUs 4-6 are idle.
    "task7_finetune_3000_3gpu": {
        "epochs": 8,
        "steps_per_epoch": 425,
        "steps": 3_000,
        "save_interval": 500,
    },
}
TRAINING_ARMS = {
    "baseline",
    "latent_steering",
    "action_steering",
    "full",
}


def _assert_equal(actual, expected, field: str) -> None:
    if actual != expected:
        raise ValueError(f"{field}={actual!r}; expected {expected!r}")


def _validate_dataset_contract(cfg: DictConfig) -> None:
    """Validate the task-text join and the complete 43-episode data split."""

    world_pilot_cfg = cfg.data.world_pilot
    dataset_dir = Path(str(world_pilot_cfg.dataset_dir)).expanduser().resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"World Pilot LeRobot dataset is missing: {dataset_dir}"
        )

    episodes = read_lerobot_v3_episodes(dataset_dir)
    target = normalize_task_description(TASK_DESCRIPTION)
    selected = [
        episode
        for episode in episodes
        if normalize_task_description(episode.task_description) == target
    ]
    selected_ids = tuple(episode.episode_index for episode in selected)
    configured_ids = tuple(int(value) for value in world_pilot_cfg.episode_ids)
    _assert_equal(configured_ids, EXPECTED_EPISODE_IDS, "data.world_pilot.episode_ids")
    _assert_equal(
        tuple(sorted(selected_ids)), EXPECTED_EPISODE_IDS, "selected episode ids"
    )
    _assert_equal(len(selected), len(EXPECTED_EPISODE_IDS), "selected episode count")
    _assert_equal(
        sum(episode.length for episode in selected),
        EXPECTED_FRAME_COUNT,
        "selected frame count",
    )
    _assert_equal(
        int(world_pilot_cfg.expected_episode_count),
        len(EXPECTED_EPISODE_IDS),
        "expected_episode_count",
    )
    _assert_equal(
        int(world_pilot_cfg.expected_frame_count),
        EXPECTED_FRAME_COUNT,
        "expected_frame_count",
    )
    task_ids = {int(episode.task_id) for episode in selected}
    _assert_equal(task_ids, {DATASET_TASK_INDEX}, "LeRobot dataset task_index")
    descriptions = {
        normalize_task_description(episode.task_description) for episode in selected
    }
    _assert_equal(descriptions, {target}, "selected task description")
    _assert_equal(
        int(world_pilot_cfg.dataset_task_index),
        DATASET_TASK_INDEX,
        "dataset_task_index",
    )
    _assert_equal(int(world_pilot_cfg.benchmark_task_id), TASK_ID, "benchmark_task_id")

    configured_path = Path(str(cfg.data.train_data_paths)).expanduser().resolve()
    _assert_equal(configured_path, dataset_dir, "data.train_data_paths")


def _validate_experiment_contract(cfg: DictConfig) -> None:
    """Reject accidental changes to the matched pilot comparison."""

    contract_name = str(cfg.experiment.get("training_contract", "task7_pilot"))
    if contract_name not in TRAINING_CONTRACTS:
        raise ValueError(
            f"Unknown training_contract={contract_name!r}; "
            f"choose one of {sorted(TRAINING_CONTRACTS)}"
        )
    contract = TRAINING_CONTRACTS[contract_name]

    _assert_equal(int(cfg.experiment.task_id), TASK_ID, "experiment.task_id")
    _assert_equal(str(cfg.experiment.task_name), TASK_NAME, "experiment.task_name")
    _assert_equal(
        int(cfg.runner.max_epochs), contract["epochs"], "runner.max_epochs"
    )
    _assert_equal(int(cfg.runner.max_steps), contract["steps"], "runner.max_steps")
    _assert_equal(
        int(cfg.experiment.expected_steps_per_epoch),
        contract["steps_per_epoch"],
        "expected_steps_per_epoch",
    )
    _assert_equal(
        int(cfg.actor.optim.total_training_steps),
        contract["steps"],
        "optim.total_training_steps",
    )
    _assert_equal(
        int(cfg.runner.save_interval), contract["save_interval"], "runner.save_interval"
    )
    _assert_equal(int(cfg.actor.model.openpi.action_chunk), 10, "openpi.action_chunk")
    _assert_equal(
        str(cfg.actor.model.openpi.image_augmentation_mode),
        "none",
        "openpi.image_augmentation_mode",
    )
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

    model_world_pilot = cfg.actor.model.openpi.world_pilot
    data_world_pilot = cfg.data.world_pilot
    enabled = bool(model_world_pilot.enabled)
    uses_wam = bool(data_world_pilot.include_wam)
    expected_features = {
        "baseline": (False, False, False),
        "latent_steering": (True, False, False),
        "action_steering": (False, True, False),
        "full": (True, True, False),
    }[arm]
    _assert_equal(
        (
            bool(model_world_pilot.use_latent_steering),
            bool(model_world_pilot.use_action_steering),
        ),
        expected_features[:2],
        f"{arm} steering switches",
    )
    _assert_equal(
        (bool(data_world_pilot.shuffle_pair), bool(model_world_pilot.shuffle_pair)),
        (expected_features[2], expected_features[2]),
        f"{arm} pair shuffle switches",
    )
    if arm == "baseline":
        _assert_equal(enabled, False, "baseline world_pilot.enabled")
        _assert_equal(uses_wam, False, "baseline data.world_pilot.include_wam")
    else:
        _assert_equal(enabled, True, f"{arm} world_pilot.enabled")
        _assert_equal(uses_wam, True, f"{arm} data.world_pilot.include_wam")
        cache_dir = Path(str(data_world_pilot.paired_cache_dir)).expanduser().resolve()
        if not cache_dir.is_dir():
            raise FileNotFoundError(
                "World Pilot arms E1-E5 require a completed paired latent/action cache; "
                f"missing {cache_dir}. Run toolkits/cosmos_recap/cache_world_pilot_pairs.py first."
            )
    if bool(cfg.actor.model.openpi.get("cosmos_recap", {}).get("enabled", False)):
        raise ValueError(
            "World Pilot configs must not enable the historical cosmos_recap module"
        )


def _load_world_pilot_worker():
    """Import the new worker only after all cheap contract checks pass."""

    try:
        from rlinf.workers.sft.fsdp_world_pilot_worker import FSDPWorldPilotSftWorker
    except ImportError as error:
        raise RuntimeError(
            "The World Pilot SFT worker is not implemented in this checkout. "
            "This launcher intentionally does not fall back to the old "
            "FSDPCosmosRecapSftWorker. Implement "
            "rlinf/workers/sft/fsdp_world_pilot_worker.py before launching training."
        ) from error
    return FSDPWorldPilotSftWorker


@hydra.main(
    version_base="1.1",
    config_path="config",
    config_name="pi05_libero_task7_world_pilot_e0",
)
def main(cfg: DictConfig) -> None:
    # Keep the missing-implementation failure before validate_cfg initializes
    # Ray. A failed preflight must not leave a background Ray cluster running.
    worker_cls = _load_world_pilot_worker()
    cfg = validate_cfg(cfg)
    _validate_experiment_contract(cfg)
    _validate_dataset_contract(cfg)

    logging.info(
        "Training PI0.5 World Pilot arm=%s with resolved config:\n%s",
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
