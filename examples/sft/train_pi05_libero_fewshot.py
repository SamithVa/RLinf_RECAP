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

"""Train PI0.5 on explicit few-shot subsets of four LIBERO suites."""

import json
import logging

import hydra
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from rlinf.config import validate_cfg
from rlinf.data.cosmos_recap.fewshot import prepare_libero_fewshot_assets
from rlinf.runners.sft_runner import SFTRunner
from rlinf.scheduler import Cluster
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.sft.fsdp_libero_fewshot_worker import (
    FSDPLiberoFewShotSftWorker,
)

mp.set_start_method("spawn", force=True)


@hydra.main(
    version_base="1.1",
    config_path="config",
    config_name="pi05_libero_four_suite_fewshot",
)
def main(cfg) -> None:
    cfg = validate_cfg(cfg)
    manifest = prepare_libero_fewshot_assets(
        cfg.data.train_data_paths,
        cfg.data.few_shot,
    )
    logging.info(
        "Prepared LIBERO few-shot selection: episodes=%d, frames=%d, fingerprint=%s",
        manifest["selected_episode_count"],
        manifest["selected_frame_count"],
        manifest["selection_fingerprint"],
    )
    logging.info(json.dumps(OmegaConf.to_container(cfg, resolve=True), indent=2))

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = HybridComponentPlacement(cfg, cluster)
    actor_placement = component_placement.get_strategy("actor")
    if cfg.actor.training_backend not in {"fsdp", "fsdp2"}:
        raise ValueError(
            f"{cfg.actor.training_backend} backend is not supported for few-shot SFT"
        )
    actor_group = FSDPLiberoFewShotSftWorker.create_group(cfg).launch(
        cluster,
        name=cfg.actor.group_name,
        placement_strategy=actor_placement,
    )
    runner = SFTRunner(cfg=cfg, actor=actor_group)
    runner.init_workers()
    runner.run()


if __name__ == "__main__":
    main()
