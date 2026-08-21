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

"""Evaluate one PI0.5 World Pilot task-7 arm.

This entry point has its own rollout/evaluation imports. It intentionally does
not reuse the historical Cosmos/RECAP runner, because doing so would silently
change both the model conditioning and the value/action protocol.
"""

from __future__ import annotations

import json

import hydra
import torch.multiprocessing as mp
from omegaconf import DictConfig, OmegaConf

from rlinf.config import validate_cfg
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker

mp.set_start_method("spawn", force=True)


TASK_NAME = "LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket"


def _load_rollout_worker():
    try:
        from rlinf.workers.rollout.hf.openpi_world_pilot_worker import (
            OpenPiWorldPilotRolloutWorker,
        )
    except ImportError as error:
        raise RuntimeError(
            "The World Pilot rollout worker is not implemented in this checkout. "
            "This evaluator intentionally does not fall back to the old "
            "OpenPiCosmosRecapRolloutWorker. Implement "
            "rlinf/workers/rollout/hf/openpi_world_pilot_worker.py first."
        ) from error
    return OpenPiWorldPilotRolloutWorker


def _load_eval_runner():
    try:
        from rlinf.runners.world_pilot_eval_runner import WorldPilotEvalRunner
    except ImportError as error:
        raise RuntimeError(
            "The World Pilot evaluation runner is not implemented in this checkout. "
            "This evaluator intentionally does not fall back to the historical "
            "Cosmos/RECAP runner. Implement "
            "rlinf/runners/world_pilot_eval_runner.py first."
        ) from error
    return WorldPilotEvalRunner


@hydra.main(
    version_base="1.1",
    config_path="libero",
    config_name="pi05_task7_world_pilot_e0",
)
def main(cfg: DictConfig) -> None:
    if int(cfg.experiment.task_id) != 7:
        raise ValueError("World Pilot task-7 evaluator is fixed to benchmark task_id=7")
    if str(cfg.experiment.task_name) != TASK_NAME:
        raise ValueError("World Pilot evaluator received an unexpected task name")
    if list(cfg.env.eval.task_id_filter) != [7]:
        raise ValueError("World Pilot evaluator must evaluate exactly task_id=7")
    # Resolve both new components before validate_cfg initializes Ray. This
    # keeps an incomplete implementation from starting a leaked cluster.
    rollout_worker = _load_rollout_worker()
    eval_runner = _load_eval_runner()
    cfg.runner.task_type = "embodied_eval"
    cfg = validate_cfg(cfg)
    print(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster)
    rollout_group = rollout_worker.create_group(cfg).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=placement.get_strategy("rollout"),
    )
    env_group = EnvWorker.create_group(cfg).launch(
        cluster,
        name=cfg.env.group_name,
        placement_strategy=placement.get_strategy("env"),
    )
    runner = eval_runner(cfg=cfg, rollout=rollout_group, env=env_group)
    try:
        runner.init_workers()
        runner.run()
    finally:
        shutdown = getattr(rollout_group, "shutdown_online_world_pilot", None)
        if shutdown is not None:
            shutdown().wait()


if __name__ == "__main__":
    main()
