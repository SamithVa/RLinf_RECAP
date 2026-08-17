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

"""Opt-in FSDP worker for PI0.5 four-suite LIBERO few-shot SFT."""

import os
from typing import Any

from omegaconf import DictConfig

from rlinf.config import SupportedModel
from rlinf.data.cosmos_recap.fewshot import (
    build_openpi_libero_fewshot_dataloader,
)
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker


class FSDPLiberoFewShotSftWorker(FSDPVlaSftWorker):
    """Use the LeRobot-v3 few-shot loader without changing generic SFT paths."""

    def __init__(self, cfg: DictConfig):
        if bool(cfg.actor.model.openpi.get("train_expert_only", True)):
            raise ValueError(
                "PI0.5 LIBERO few-shot SFT requires "
                "actor.model.openpi.train_expert_only=false so the full model "
                "is updated."
            )
        if (
            int(cfg.actor.model.openpi.action_chunk)
            != int(cfg.actor.model.num_action_chunks)
            or int(cfg.actor.model.openpi.action_env_dim)
            != int(cfg.actor.model.action_dim)
        ):
            raise ValueError(
                "OpenPI loss dimensions must match the executed action contract: "
                "openpi.action_chunk == model.num_action_chunks and "
                "openpi.action_env_dim == model.action_dim."
            )
        # The target container has a 64-MiB /dev/shm. Set this before
        # FSDPModelManager creates its device mesh (and initializes NCCL).
        # This is scoped to the dedicated opt-in worker; generic RLinf workers
        # retain their existing communication settings.
        if bool(cfg.data.few_shot.get("nccl_shm_disable", False)):
            os.environ["NCCL_SHM_DISABLE"] = "1"
        super().__init__(cfg)

    def _get_sft_forward_kwargs(self) -> dict[str, Any]:
        """Restrict MSE to the executed 10-step, 7D LIBERO action chunk."""
        return {"use_action_chunk_loss": True}

    def model_provider_func(self):
        """Build the model and verify every parameter remains trainable."""
        model = super().model_provider_func()
        frozen_parameters = [
            name for name, parameter in model.named_parameters() if not parameter.requires_grad
        ]
        if frozen_parameters:
            preview = ", ".join(frozen_parameters[:5])
            raise RuntimeError(
                "Full-model PI0.5 few-shot SFT found frozen parameters: "
                f"{preview} (total={len(frozen_parameters)})."
            )
        if self._rank == 0:
            trainable_parameters = sum(
                parameter.numel() for parameter in model.parameters()
            )
            self.log_info(
                "Verified full-model PI0.5 SFT: "
                f"trainable_parameters={trainable_parameters:,}"
            )
        return model

    def build_dataloader(self, data_paths: Any, eval_dataset: bool = False):
        if eval_dataset:
            raise NotImplementedError(
                "Few-shot embodied SFT validation is not supported"
            )
        if SupportedModel(self.cfg.actor.model.model_type) != SupportedModel.OPENPI:
            raise ValueError(
                "The LIBERO few-shot worker supports only model_type=openpi"
            )
        loader, data_config = build_openpi_libero_fewshot_dataloader(
            self.cfg,
            world_size=self._world_size,
            rank=self._rank,
        )
        if self._rank == 0:
            self.log_info(
                "Loaded four-suite LIBERO few-shot data: "
                f"samples={len(self._openpi_pytorch_dataloader(loader).dataset)}, "
                f"manifest={self.cfg.data.few_shot.manifest_path}"
            )
        return loader, data_config


__all__ = ["FSDPLiberoFewShotSftWorker"]
