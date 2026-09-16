#!/usr/bin/env python3

# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Evaluate one native OpenPI World Pilot arm on a ten-task LIBERO suite."""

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

TASK_IDS = tuple(range(10))
SUPPORTED_SUITES = {"libero_10", "libero_spatial"}


def _load_rollout_worker():
    try:
        from rlinf.workers.rollout.hf.openpi_world_pilot_worker import (
            OpenPiWorldPilotRolloutWorker,
        )
    except ImportError as error:
        raise RuntimeError(
            "The native OpenPI World Pilot rollout worker is unavailable; this "
            "evaluator does not fall back to historical Cosmos/RECAP."
        ) from error
    return OpenPiWorldPilotRolloutWorker


def _load_eval_runner():
    try:
        from rlinf.runners.world_pilot_eval_runner import WorldPilotEvalRunner
    except ImportError as error:
        raise RuntimeError(
            "The World Pilot evaluation runner is unavailable; implement it "
            "before launching this evaluator."
        ) from error
    return WorldPilotEvalRunner


def _validate_contract(cfg: DictConfig) -> None:
    suite = str(cfg.experiment.suite)
    if suite not in SUPPORTED_SUITES:
        raise ValueError(
            "Evaluator supports only libero_10 and libero_spatial; "
            f"got {suite!r}"
        )
    if cfg.experiment.task_id is not None:
        raise ValueError("Complete LIBERO-10 evaluation must not set one task_id")
    if list(cfg.env.eval.task_id_filter) != list(TASK_IDS):
        raise ValueError(
            "Evaluator must evaluate task ids 0..9 exactly; got "
            f"{list(cfg.env.eval.task_id_filter)!r}"
        )
    if bool(cfg.runner.get("allow_partial_eval", False)):
        return
    if int(cfg.runner.expected_num_trajectories) != 500:
        raise ValueError("Evaluator requires 50 trajectories per task")
    if int(cfg.env.eval.episodes_per_task) != 50:
        raise ValueError("Evaluator requires episodes_per_task=50")


@hydra.main(
    config_path="libero",
    config_name="pi05_libero10_world_pilot_e0",
)
def main(cfg: DictConfig) -> None:
    _validate_contract(cfg)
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
