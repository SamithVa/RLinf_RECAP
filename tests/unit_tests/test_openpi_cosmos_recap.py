# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Dependency-light contracts for the native OpenPI Cosmos/RECAP extension."""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import OmegaConf

from rlinf.models.embodiment.openpi.cosmos_conditioning import (
    CosmosFutureVisualValueProjector,
)
from rlinf.models.embodiment.openpi.cosmos_recap_action_model import (
    CosmosRecapConfig,
    apply_cfg_velocity,
    compute_cfg_routing_masks,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_native_projector_shape_and_detach_contract():
    projector = CosmosFutureVisualValueProjector(
        output_dim=64,
        hidden_dim=32,
    )
    latent = torch.randn(2, 16, 3, 28, 28, requires_grad=True)
    value = torch.tensor([0.2, 0.8], requires_grad=True)
    visual, value_token = projector(latent, value)
    assert visual.shape == (2, 32, 64)
    assert value_token.shape == (2, 1, 64)
    (visual.sum() + value_token.sum()).backward()
    assert latent.grad is None
    assert value.grad is None
    assert projector.patch_mlp[0].weight.grad is not None


def test_native_recap_matches_starvla_positive_only_routing_boundary():
    result = compute_cfg_routing_masks(
        torch.tensor([True, True, False]),
        unconditional_prob=0.1,
        random_values=torch.tensor([0.1, 0.2, 0.9]),
    )
    torch.testing.assert_close(
        result["conditional_mask"], torch.tensor([True, True, False])
    )
    torch.testing.assert_close(
        apply_cfg_velocity(torch.ones(2), torch.zeros(2), 1.5),
        torch.full((2,), -0.5),
    )


def test_native_matrix_config_has_independent_switches():
    baseline = CosmosRecapConfig(enabled=True)
    cosmos = CosmosRecapConfig(enabled=True, use_cosmos_tokens=True)
    recap = CosmosRecapConfig(enabled=True, use_recap_cfg=True)
    both = CosmosRecapConfig(
        enabled=True,
        use_cosmos_tokens=True,
        use_recap_cfg=True,
    )
    assert not baseline.use_cosmos_tokens and not baseline.use_recap_cfg
    assert cosmos.use_cosmos_tokens and not cosmos.use_recap_cfg
    assert not recap.use_cosmos_tokens and recap.use_recap_cfg
    assert both.use_cosmos_tokens and both.use_recap_cfg


def test_task7_native_openpi_training_and_eval_io_contracts():
    train_cfg = OmegaConf.load(
        REPO_ROOT / "examples/sft/config/pi05_libero_task7_cosmos_recap_base.yaml"
    )
    eval_cfg = OmegaConf.load(
        REPO_ROOT / "evaluations/libero/pi05_task7_cosmos_recap/common.yaml"
    )

    assert train_cfg.actor.model.model_type == "openpi"
    assert train_cfg.actor.model.openpi.action_chunk == 10
    assert train_cfg.experiment.io_contract == "openpi_cosmos_rollout_v2"
    assert list(train_cfg.data.cosmos_recap.episode_ids) == list(range(351, 401))
    assert eval_cfg.rollout.model.model_type == "openpi"
    assert eval_cfg.rollout.model.openpi.action_chunk == 5
    assert eval_cfg.rollout.model.num_action_chunks == 5
    assert eval_cfg.env.eval.seed == 0
    assert eval_cfg.env.eval.action_adapter == "pi05_openpi"
    assert eval_cfg.experiment.io_contract == "openpi_cosmos_rollout_v2"


def test_task7_cosmos_only_matched_value_configs_are_explicit():
    real_train_cfg = OmegaConf.load(
        REPO_ROOT
        / "examples/sft/config/pi05_libero_task7_cosmos_only_real_value.yaml"
    )
    fixed_eval_cfg = OmegaConf.load(
        REPO_ROOT / "evaluations/libero/pi05_task7_cosmos_only_fixed_value.yaml"
    )
    real_eval_cfg = OmegaConf.load(
        REPO_ROOT / "evaluations/libero/pi05_task7_cosmos_only_real_value.yaml"
    )

    assert real_train_cfg.experiment.arm == "cosmos_only_real_value"
    assert real_train_cfg.experiment.value_contract == "real_train_real_eval"
    assert real_train_cfg.data.cosmos_recap.cosmos_value_override is None
    assert real_train_cfg.actor.model.openpi.cosmos_recap.use_cosmos_tokens
    assert not real_train_cfg.actor.model.openpi.cosmos_recap.use_recap_cfg

    assert fixed_eval_cfg.experiment.value_contract == "fixed_train_fixed_eval"
    assert fixed_eval_cfg.rollout.online_cosmos.enabled
    assert fixed_eval_cfg.rollout.online_cosmos.value_override == 0.5
    assert fixed_eval_cfg.rollout.model.openpi.cosmos_recap.use_cosmos_tokens
    assert not fixed_eval_cfg.rollout.model.openpi.cosmos_recap.use_recap_cfg

    assert real_eval_cfg.experiment.value_contract == "real_train_real_eval"
    assert real_eval_cfg.rollout.online_cosmos.enabled
    assert real_eval_cfg.rollout.online_cosmos.value_override is None
    assert real_eval_cfg.rollout.model.openpi.cosmos_recap.use_cosmos_tokens
    assert not real_eval_cfg.rollout.model.openpi.cosmos_recap.use_recap_cfg
