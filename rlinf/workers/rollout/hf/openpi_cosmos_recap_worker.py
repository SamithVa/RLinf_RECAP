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

"""Evaluation-only rollout worker for native OpenPI Cosmos/RECAP arms."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
import torch
from omegaconf import DictConfig, open_dict

from rlinf.config import SupportedModel
from rlinf.data.cosmos_recap.cosmos_subprocess import CosmosValueSubprocessClient
from rlinf.data.cosmos_recap.online import (
    attach_online_cosmos_prediction,
    prepare_online_cosmos_batch,
    select_action_execution_prefix,
    validate_online_cosmos_value_override,
)
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


def validate_native_online_cosmos_settings(
    *,
    model_type: str,
    cosmos_tokens_enabled: bool,
    recap_enabled: bool,
    online_enabled: bool,
) -> None:
    """Validate the explicit native-OpenPI evaluation contract."""

    if SupportedModel(model_type) != SupportedModel.OPENPI:
        raise ValueError(
            "Native Cosmos/RECAP evaluation requires model_type=openpi; "
            "cfg_model is intentionally not used."
        )
    if online_enabled and not cosmos_tokens_enabled:
        raise ValueError(
            "online_cosmos.enabled is valid only for the cosmos_only and "
            "cosmos_plus_recap arms."
        )
    if not recap_enabled and not cosmos_tokens_enabled and online_enabled:
        raise ValueError("Baseline evaluation must not start the Cosmos runtime")


class OpenPiCosmosRecapRolloutWorker(MultiStepRolloutWorker):
    """Add frozen-Cosmos queries to RLinf's standard OpenPI rollout worker."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        arm_cfg = cfg.rollout.model.openpi.cosmos_recap
        self.cosmos_tokens_enabled = bool(arm_cfg.use_cosmos_tokens)
        self.recap_enabled = bool(arm_cfg.use_recap_cfg)
        self.online_cosmos_cfg = cfg.rollout.get("online_cosmos")
        self.online_cosmos_enabled = bool(
            self.online_cosmos_cfg is not None
            and self.online_cosmos_cfg.get("enabled", False)
        )
        self.online_cosmos_value_override = validate_online_cosmos_value_override(
            self.online_cosmos_cfg.get("value_override")
            if self.online_cosmos_cfg is not None
            else None
        )
        validate_native_online_cosmos_settings(
            model_type=str(cfg.rollout.model.model_type),
            cosmos_tokens_enabled=self.cosmos_tokens_enabled,
            recap_enabled=self.recap_enabled,
            online_enabled=self.online_cosmos_enabled,
        )
        self.execution_action_chunks = int(
            cfg.rollout.get("execution_action_chunks", self.model_cfg.num_action_chunks)
        )
        if self.execution_action_chunks < 1:
            raise ValueError("rollout.execution_action_chunks must be positive")
        self._cosmos_client: CosmosValueSubprocessClient | None = None
        self._cosmos_query_index = 0
        self._cosmos_query_batches = 0
        self._cosmos_query_samples = 0
        self._cosmos_latency_seconds = 0.0
        self._cosmos_value_sum = 0.0
        self._cosmos_value_min: float | None = None
        self._cosmos_value_max: float | None = None
        self._cosmos_conditioning_value_sum = 0.0
        self._cosmos_conditioning_value_min: float | None = None
        self._cosmos_conditioning_value_max: float | None = None
        self._cosmos_health: dict[str, Any] | None = None
        self._cosmos_shutdown: dict[str, Any] | None = None

    def init_worker(self) -> dict[str, Any]:
        super().init_worker()
        self.reset_eval_rng(int(self.cfg.runner.get("eval_seed", 195)))
        if not self.online_cosmos_enabled:
            return {"online_cosmos_enabled": False, "rank": self._rank}
        assert self.online_cosmos_cfg is not None
        self._cosmos_client = CosmosValueSubprocessClient(self.online_cosmos_cfg)
        self._cosmos_health = self._cosmos_client.initialize()
        return {
            "online_cosmos_enabled": True,
            "rank": self._rank,
            "runtime": self._cosmos_health,
        }

    def _build_rollout_model(self) -> None:
        """Build once, then load the optional trained arm checkpoint.

        The default smoke path points at the 6000-step base checkpoint.  A
        Cosmos arm's projector is intentionally absent there, so the generic
        rollout worker's unconditional strict load would reject even a valid
        architecture.  Feature-arm training checkpoints are still loaded
        strictly after this one controlled optional-missing check.
        """

        checkpoint_path = self.cfg.runner.get("ckpt_path")
        with open_dict(self.cfg.runner):
            self.cfg.runner.ckpt_path = None
        try:
            super()._build_rollout_model()
        finally:
            with open_dict(self.cfg.runner):
                self.cfg.runner.ckpt_path = checkpoint_path
        if checkpoint_path is None:
            return
        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        missing, unexpected = self.hf_model.load_state_dict(state_dict, strict=False)
        allowed_missing = {
            key for key in missing if key.startswith("cosmos_prefix_projector.")
        }
        if unexpected or set(missing) - allowed_missing:
            raise RuntimeError(
                "Task-7 native OpenPI checkpoint is incompatible: "
                f"missing={sorted(set(missing) - allowed_missing)[:20]}, "
                f"unexpected={list(unexpected)[:20]}"
            )
        del state_dict
        self.hf_model.eval()

    def _augment_with_online_cosmos(self, env_obs: dict[str, Any]) -> dict[str, Any]:
        if self._cosmos_client is None or self.online_cosmos_cfg is None:
            raise RuntimeError("Online Cosmos runtime is not initialized")
        request = prepare_online_cosmos_batch(
            env_obs,
            base_seed=int(self.online_cosmos_cfg.get("seed", 195)),
            worker_rank=self._rank,
            query_index=self._cosmos_query_index,
            reverse_openpi_horizontal_flip=bool(
                self.online_cosmos_cfg.get("reverse_openpi_horizontal_flip", True)
            ),
        )
        started = time.perf_counter()
        prediction = self._cosmos_client.predict_batch(
            primary_images=request.primary_images,
            wrist_images=request.wrist_images,
            proprios=request.proprios,
            task_descriptions=request.task_descriptions,
            seeds=request.seeds,
            include_future_visual_latent=True,
        )
        elapsed = time.perf_counter() - started
        augmented = attach_online_cosmos_prediction(
            env_obs,
            prediction,
            expected_seeds=request.seeds,
            value_override=self.online_cosmos_value_override,
        )
        values = np.asarray(prediction["values"], dtype=np.float32)
        conditioning_values = (
            augmented["cosmos_value"].detach().cpu().contiguous().numpy()
        )
        self._cosmos_query_index += 1
        self._cosmos_query_batches += 1
        self._cosmos_query_samples += int(values.size)
        self._cosmos_latency_seconds += elapsed
        self._cosmos_value_sum += float(values.sum())
        self._cosmos_value_min = (
            float(values.min())
            if self._cosmos_value_min is None
            else min(self._cosmos_value_min, float(values.min()))
        )
        self._cosmos_value_max = (
            float(values.max())
            if self._cosmos_value_max is None
            else max(self._cosmos_value_max, float(values.max()))
        )
        self._cosmos_conditioning_value_sum += float(conditioning_values.sum())
        self._cosmos_conditioning_value_min = (
            float(conditioning_values.min())
            if self._cosmos_conditioning_value_min is None
            else min(
                self._cosmos_conditioning_value_min,
                float(conditioning_values.min()),
            )
        )
        self._cosmos_conditioning_value_max = (
            float(conditioning_values.max())
            if self._cosmos_conditioning_value_max is None
            else max(
                self._cosmos_conditioning_value_max,
                float(conditioning_values.max()),
            )
        )
        return augmented

    def predict(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "train",
    ) -> tuple[torch.Tensor | np.ndarray, dict[str, Any]]:
        if self.online_cosmos_enabled:
            if mode != "eval":
                raise ValueError("Online Cosmos is evaluation-only")
            env_obs = self._augment_with_online_cosmos(env_obs)
        actions, result = super().predict(env_obs, mode=mode)
        return (
            select_action_execution_prefix(
                actions,
                execution_steps=self.execution_action_chunks,
            ),
            result,
        )

    async def evaluate(self, input_channel, output_channel):
        try:
            return await super().evaluate(input_channel, output_channel)
        finally:
            self.shutdown_online_cosmos()

    def shutdown_online_cosmos(self) -> dict[str, Any]:
        if self._cosmos_client is None:
            if self._cosmos_shutdown is None:
                self._cosmos_shutdown = {"shutdown": True, "was_ready": False}
            return self._cosmos_shutdown
        self._cosmos_shutdown = self._cosmos_client.close(graceful=True)
        self._cosmos_client = None
        return self._cosmos_shutdown

    def online_cosmos_metrics(self) -> dict[str, Any]:
        samples = self._cosmos_query_samples
        return {
            "enabled": self.online_cosmos_enabled,
            "rank": self._rank,
            "query_batches": self._cosmos_query_batches,
            "query_samples": samples,
            "latency_seconds": self._cosmos_latency_seconds,
            "seconds_per_sample": self._cosmos_latency_seconds / samples if samples else None,
            "value_mean": self._cosmos_value_sum / samples if samples else None,
            "value_min": self._cosmos_value_min,
            "value_max": self._cosmos_value_max,
            "value_override": self.online_cosmos_value_override,
            "conditioning_value_mean": (
                self._cosmos_conditioning_value_sum / samples if samples else None
            ),
            "conditioning_value_min": self._cosmos_conditioning_value_min,
            "conditioning_value_max": self._cosmos_conditioning_value_max,
            "runtime": self._cosmos_health,
            "shutdown": self._cosmos_shutdown,
        }


__all__ = [
    "OpenPiCosmosRecapRolloutWorker",
    "validate_native_online_cosmos_settings",
]
