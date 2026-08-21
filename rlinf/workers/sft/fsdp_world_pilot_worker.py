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

"""FSDP SFT worker for the native OpenPI World Pilot experiment."""

from __future__ import annotations

import os
from typing import Any

import torch
from omegaconf import DictConfig
from torch.utils._pytree import tree_map

from rlinf.config import SupportedModel
from rlinf.data.cosmos_recap.world_pilot_training import (
    build_openpi_world_pilot_dataloader,
)
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.pytree import register_pytree_dataclasses
from rlinf.utils.utils import warmup_optimizer_state
from rlinf.workers.sft.fsdp_sft_worker import FSDPSftWorker


class FSDPWorldPilotSftWorker(FSDPSftWorker):
    """Train one World Pilot arm while retaining native OpenPI SFT semantics."""

    def __init__(self, cfg: DictConfig):
        if SupportedModel(cfg.actor.model.model_type) != SupportedModel.OPENPI:
            raise ValueError(
                "World Pilot requires model_type=openpi; cfg_model is unsupported"
            )
        if bool(cfg.actor.model.openpi.get("train_expert_only", True)):
            raise ValueError(
                "World Pilot task-specific SFT updates full Pi0.5; set "
                "actor.model.openpi.train_expert_only=false"
            )
        if bool(cfg.data.get("nccl_shm_disable", False)):
            os.environ["NCCL_SHM_DISABLE"] = "1"
        super().__init__(cfg)

    def build_dataloader(self, data_paths: Any, eval_dataset: bool = False):
        if eval_dataset:
            raise NotImplementedError("World Pilot SFT has no validation loader")
        return build_openpi_world_pilot_dataloader(
            self.cfg,
            world_size=self._world_size,
            rank=self._rank,
        )

    def get_eval_model_output(self, batch: Any):
        raise NotImplementedError("World Pilot SFT validation is disabled")

    def get_train_model_output(
        self, batch: tuple[Any, torch.Tensor, dict[str, Any]]
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        observation, actions, extras = batch
        register_pytree_dataclasses(observation)
        device = self.device
        observation = tree_map(
            lambda value: (
                value.to(device=device, non_blocking=True)
                if torch.is_tensor(value)
                else value
            ),
            observation,
        )
        model_data: dict[str, Any] = {
            "observation": observation,
            "actions": actions.to(
                device=device, dtype=torch.float32, non_blocking=True
            ),
        }
        for key, value in extras.items():
            if torch.is_tensor(value):
                model_data[key] = value.to(device=device, non_blocking=True)
            else:
                model_data[key] = value
        with self.amp_context:
            output = self.model(
                forward_type=ForwardType.SFT,
                data=model_data,
                use_action_chunk_loss=True,
            )
        if isinstance(output, tuple):
            loss, metrics = output
        elif isinstance(output, torch.Tensor):
            loss, metrics = output, {}
        else:
            loss, metrics = output["loss"], output
        step_metrics = {"loss": float(loss.detach().item())}
        for key, value in (metrics or {}).items():
            if key == "loss":
                continue
            if torch.is_tensor(value) and value.numel() == 1:
                step_metrics[key] = float(value.detach().item())
            elif isinstance(value, (float, int)):
                step_metrics[key] = float(value)
        return loss, step_metrics

    def build_optimizer(self, model, enable_critic_warmup: bool = False):
        """Use separate base, action-head, and World Pilot learning rates."""

        optim_cfg = self._cfg.optim
        action_head_lr = optim_cfg.get("action_head_lr")
        world_pilot_lr = optim_cfg.get("world_pilot_lr")
        if action_head_lr is None and world_pilot_lr is None:
            return super().build_optimizer(model, enable_critic_warmup)
        if enable_critic_warmup:
            raise ValueError("World Pilot module LRs cannot use critic warmup")

        action_patterns = (
            "paligemma_with_expert.gemma_expert",
            "state_proj",
            "action_in_proj",
            "action_out_proj",
            "action_time_mlp_in",
            "action_time_mlp_out",
            "time_mlp_in",
            "time_mlp_out",
        )
        groups: dict[str, list[torch.nn.Parameter]] = {
            "base": [],
            "action_head": [],
            "world_pilot": [],
        }
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            # FSDP may prefix original names with ``_fsdp_wrapped_module``;
            # match the namespace anywhere so adapters keep their dedicated
            # learning rate whenever original parameter names are exposed.
            if "world_pilot_" in name:
                groups["world_pilot"].append(parameter)
            elif any(pattern in name for pattern in action_patterns):
                groups["action_head"].append(parameter)
            else:
                groups["base"].append(parameter)

        group_specs = (
            ("base", groups["base"], float(optim_cfg.lr)),
            (
                "action_head",
                groups["action_head"],
                float(action_head_lr if action_head_lr is not None else optim_cfg.lr),
            ),
            (
                "world_pilot",
                groups["world_pilot"],
                float(world_pilot_lr if world_pilot_lr is not None else optim_cfg.lr),
            ),
        )
        param_groups = [
            {
                "name": name,
                "params": params,
                "lr": lr,
                "betas": (optim_cfg.adam_beta1, optim_cfg.adam_beta2),
            }
            for name, params, lr in group_specs
            if params
        ]
        if not param_groups:
            raise ValueError("No trainable parameters found for World Pilot SFT")
        try:
            optimizer = torch.optim.AdamW(
                param_groups,
                eps=optim_cfg.get("adam_eps", 1e-8),
                weight_decay=optim_cfg.get("weight_decay", 1e-2),
                fused=False,
            )
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(
                param_groups,
                eps=optim_cfg.get("adam_eps", 1e-8),
                weight_decay=optim_cfg.get("weight_decay", 1e-2),
            )
        warmup_optimizer_state(optimizer)
        return optimizer


__all__ = ["FSDPWorldPilotSftWorker"]
