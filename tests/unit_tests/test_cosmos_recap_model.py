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

"""Tests for the optional Cosmos prefix on RLinf's OpenPI CFG model."""

from __future__ import annotations

import logging

import torch
from omegaconf import OmegaConf

from rlinf.models.embodiment.openpi_cfg.cosmos_conditioning import (
    CosmosFutureVisualValueProjector,
)
from rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model import (
    compute_cfg_routing_masks,
)
from rlinf.workers.sft.fsdp_cfg_worker import FSDPCfgWorker


def _projector() -> CosmosFutureVisualValueProjector:
    return CosmosFutureVisualValueProjector(
        latent_channels=16,
        latent_resolution=28,
        patch_size=7,
        hidden_dim=32,
        output_dim=64,
        visual_indices=(1, 2),
    )


def test_cosmos_projector_matches_full_and_cached_visual_contracts():
    torch.manual_seed(7)
    projector = _projector()
    full = torch.randn(2, 16, 3, 28, 28)
    cached = full[:, :, 1:3]
    value = torch.tensor([0.2, 0.8])

    full_visual, full_value = projector(full, value)
    cached_visual, cached_value = projector(cached, value)

    assert full_visual.shape == (2, 32, 64)
    assert full_value.shape == (2, 1, 64)
    torch.testing.assert_close(full_visual, cached_visual)
    torch.testing.assert_close(full_value, cached_value)


def test_cosmos_projector_detaches_frozen_outputs_but_trains_projector():
    projector = _projector()
    future_latent = torch.randn(2, 16, 2, 28, 28, requires_grad=True)
    value = torch.tensor([0.25, 0.75], requires_grad=True)

    visual_tokens, value_token = projector(future_latent, value)
    (visual_tokens.sum() + value_token.sum()).backward()

    assert future_latent.grad is None
    assert value.grad is None
    assert projector.patch_mlp[0].weight.grad is not None
    assert projector.value_mlp[0].weight.grad is not None


def test_starvla_routing_boundary_is_opt_in():
    advantages = torch.tensor([True, True, False])
    random_values = torch.tensor([0.1, 0.2, 0.9])

    original = compute_cfg_routing_masks(
        advantages,
        positive_only_conditional=True,
        unconditional_prob=0.1,
        random_values=random_values,
    )
    compatible = compute_cfg_routing_masks(
        advantages,
        positive_only_conditional=True,
        unconditional_prob=0.1,
        random_values=random_values,
        inclusive_threshold=True,
    )

    torch.testing.assert_close(
        original["conditional_mask"],
        torch.tensor([False, True, False]),
    )
    torch.testing.assert_close(
        compatible["conditional_mask"],
        torch.tensor([True, True, False]),
    )


class _TinyCfgModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = torch.nn.Linear(2, 2)
        self.paligemma_with_expert = torch.nn.Module()
        self.paligemma_with_expert.gemma_expert = torch.nn.Linear(2, 2)
        self.action_out_proj = torch.nn.Linear(2, 2)
        self.cosmos_prefix_projector = torch.nn.Linear(2, 2)


def test_cfg_optimizer_uses_opt_in_starvla_learning_rate_groups():
    worker = object.__new__(FSDPCfgWorker)
    worker._cfg = OmegaConf.create(
        {
            "optim": {
                "lr": 1.0e-5,
                "action_head_lr": 2.5e-5,
                "cosmos_prefix_projector_lr": 5.0e-4,
                "adam_beta1": 0.9,
                "adam_beta2": 0.95,
                "adam_eps": 1.0e-8,
                "weight_decay": 1.0e-10,
            },
            "fsdp_config": {"sharding_strategy": "full_shard"},
        }
    )
    worker._logger = logging.getLogger(__name__)

    optimizer = worker.build_optimizer(_TinyCfgModel())
    groups = {group["name"]: group for group in optimizer.param_groups}

    assert set(groups) == {"base", "action_head", "cosmos_prefix_projector"}
    assert groups["base"]["lr"] == 1.0e-5
    assert groups["action_head"]["lr"] == 2.5e-5
    assert groups["cosmos_prefix_projector"]["lr"] == 5.0e-4
    assert len(groups["base"]["params"]) == 2
    assert len(groups["action_head"]["params"]) == 4
    assert len(groups["cosmos_prefix_projector"]["params"]) == 2
