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

"""Train one native OpenPI task-7 Cosmos/RECAP arm from the 6000-step model."""

from __future__ import annotations

import json
import logging

import hydra
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from rlinf.config import validate_cfg
from rlinf.runners.sft_runner import SFTRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.sft.fsdp_cosmos_recap_worker import FSDPCosmosRecapSftWorker

mp.set_start_method("spawn", force=True)


@hydra.main(
    version_base="1.1",
    config_path="config",
    config_name="pi05_libero_task7_cosmos_recap_baseline",
)
def main(cfg) -> None:
    cfg = validate_cfg(cfg)
    if int(cfg.experiment.task_id) != 7:
        raise ValueError("This entry point is intentionally fixed to task_id=7")
    logging.info(
        "Training native OpenPI task-7 arm=%s:\n%s",
        cfg.experiment.arm,
        json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2),
    )
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster)
    actor_group = FSDPCosmosRecapSftWorker.create_group(cfg).launch(
        cluster,
        name=cfg.actor.group_name,
        placement_strategy=placement.get_strategy("actor"),
    )
    runner = SFTRunner(cfg=cfg, actor=actor_group)
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
