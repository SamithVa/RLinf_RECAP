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

"""Evaluation rollout worker for native OpenPI World Pilot arms."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from omegaconf import DictConfig, open_dict

from rlinf.config import SupportedModel
from rlinf.data.cosmos_recap.cosmos_subprocess import CosmosValueSubprocessClient
from rlinf.data.cosmos_recap.online import (
    attach_online_world_pilot_e3_plus_prediction,
    attach_online_world_pilot_prediction,
    prepare_online_cosmos_batch,
    select_action_execution_prefix,
)
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


def validate_world_pilot_rollout_settings(
    *,
    model_type: str,
    steering_enabled: bool,
    online_enabled: bool,
    intervention_mode: str = "none",
) -> None:
    """Validate the explicit native OpenPI World Pilot rollout contract."""

    if SupportedModel(model_type) != SupportedModel.OPENPI:
        raise ValueError(
            "World Pilot rollout requires model_type=openpi; cfg_model is unsupported"
        )
    if online_enabled and not steering_enabled:
        raise ValueError("online_world_pilot.enabled is valid only for a steering arm")
    if intervention_mode not in {"none", "joint_shuffle", "zero"}:
        raise ValueError(
            "online_world_pilot.intervention_mode must be one of "
            f"none/joint_shuffle/zero, got {intervention_mode!r}"
        )
    if intervention_mode != "none" and not (steering_enabled and online_enabled):
        raise ValueError(
            "World Pilot interventions require an online steering evaluation arm"
        )


class OpenPiWorldPilotRolloutWorker(MultiStepRolloutWorker):
    """Add one frozen Cosmos paired query per replanning observation."""

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        arm_cfg = cfg.rollout.model.openpi.world_pilot
        self.latent_enabled = bool(arm_cfg.use_latent_steering)
        self.action_enabled = bool(arm_cfg.use_action_steering)
        self.value_enabled = bool(arm_cfg.get("use_value_steering", False))
        self.steering_enabled = (
            self.latent_enabled or self.action_enabled or self.value_enabled
        )
        if self.value_enabled and self.action_enabled:
            raise ValueError(
                "E3+ online evaluation does not combine value and action prior"
            )
        self.online_cfg = cfg.rollout.get("online_world_pilot")
        self.online_enabled = bool(
            self.online_cfg is not None and self.online_cfg.get("enabled", False)
        )
        self.intervention_mode = str(
            self.online_cfg.get("intervention_mode", "none")
            if self.online_cfg is not None
            else "none"
        )
        validate_world_pilot_rollout_settings(
            model_type=str(cfg.rollout.model.model_type),
            steering_enabled=self.steering_enabled,
            online_enabled=self.online_enabled,
            intervention_mode=self.intervention_mode,
        )
        self.execution_action_chunks = int(
            cfg.rollout.get("execution_action_chunks", self.model_cfg.num_action_chunks)
        )
        if self.execution_action_chunks < 1:
            raise ValueError("rollout.execution_action_chunks must be positive")
        self._wam_client: CosmosValueSubprocessClient | None = None
        self._query_index = 0
        self._query_batches = 0
        self._query_samples = 0
        self._latency_seconds = 0.0
        self._value_sum = 0.0
        self._value_min: float | None = None
        self._value_max: float | None = None
        self._health: dict[str, Any] | None = None
        self._shutdown: dict[str, Any] | None = None

    def init_worker(self) -> dict[str, Any]:
        super().init_worker()
        self.reset_eval_rng(int(self.cfg.runner.get("eval_seed", 195)))
        if not self.online_enabled:
            return {"online_world_pilot_enabled": False, "rank": self._rank}
        assert self.online_cfg is not None
        self._wam_client = CosmosValueSubprocessClient(self.online_cfg)
        self._health = self._wam_client.initialize()
        return {
            "online_world_pilot_enabled": True,
            "rank": self._rank,
            "runtime": self._health,
        }

    def _build_rollout_model(self) -> None:
        """Load the optional World Pilot checkpoint with controlled missing keys."""

        checkpoint_path = self.cfg.runner.get("ckpt_path")
        if checkpoint_path is not None:
            candidate = Path(str(checkpoint_path)).expanduser()
            if candidate.is_dir():
                candidate = candidate / "model_state_dict" / "full_weights.pt"
            checkpoint_path = str(candidate)
        model_path = Path(str(self.cfg.rollout.model.model_path)).expanduser()
        loaded_by_factory = bool(
            checkpoint_path is not None
            and Path(checkpoint_path).resolve()
            == (model_path / "full_weights.pt").resolve()
        )
        with open_dict(self.cfg.runner):
            self.cfg.runner.ckpt_path = None
        try:
            super()._build_rollout_model()
        finally:
            with open_dict(self.cfg.runner):
                self.cfg.runner.ckpt_path = checkpoint_path
        if checkpoint_path is None or loaded_by_factory:
            return
        state_dict = torch.load(
            checkpoint_path,
            map_location="cpu",
            mmap=True,
            weights_only=True,
        )
        missing, unexpected = self.hf_model.load_state_dict(state_dict, strict=False)
        allowed_missing = {key for key in missing if key.startswith("world_pilot_")}
        if unexpected or set(missing) - allowed_missing:
            raise RuntimeError(
                "World Pilot checkpoint is incompatible with native OpenPI: "
                f"missing={sorted(set(missing) - allowed_missing)[:20]}, "
                f"unexpected={list(unexpected)[:20]}"
            )
        del state_dict
        self.hf_model.eval()

    def _augment_with_online_wam(self, env_obs: dict[str, Any]) -> dict[str, Any]:
        if self._wam_client is None or self.online_cfg is None:
            raise RuntimeError("Online World Pilot runtime is not initialized")
        request = prepare_online_cosmos_batch(
            env_obs,
            base_seed=int(
                self.online_cfg.get("seed", self.cfg.runner.get("eval_seed", 195))
            ),
            worker_rank=self._rank,
            query_index=self._query_index,
            reverse_openpi_horizontal_flip=bool(
                self.online_cfg.get("reverse_openpi_horizontal_flip", True)
            ),
        )
        started = time.perf_counter()
        prediction_kwargs = {
            "primary_images": request.primary_images,
            "wrist_images": request.wrist_images,
            "proprios": request.proprios,
            "task_descriptions": request.task_descriptions,
            "seeds": request.seeds,
        }
        if self.value_enabled:
            prediction = self._wam_client.predict_batch(
                **prediction_kwargs,
                include_future_visual_latent=True,
            )
        else:
            prediction = self._wam_client.predict_world_pilot_batch(
                **prediction_kwargs,
            )
        self._query_index += 1
        self._query_batches += 1
        self._query_samples += int(request.seeds.size)
        self._latency_seconds += time.perf_counter() - started
        if self.value_enabled:
            values = np.asarray(prediction["values"], dtype=np.float32)
            self._value_sum += float(values.sum())
            current_min, current_max = float(values.min()), float(values.max())
            self._value_min = (
                current_min
                if self._value_min is None
                else min(self._value_min, current_min)
            )
            self._value_max = (
                current_max
                if self._value_max is None
                else max(self._value_max, current_max)
            )
            return attach_online_world_pilot_e3_plus_prediction(
                env_obs,
                prediction,
                expected_seeds=request.seeds,
            )
        return attach_online_world_pilot_prediction(
            env_obs,
            prediction,
            expected_seeds=request.seeds,
            include_latent=self.latent_enabled,
            include_action=self.action_enabled,
            intervention_mode=self.intervention_mode,
        )

    def predict(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "train",
    ) -> tuple[torch.Tensor | np.ndarray, dict[str, Any]]:
        if self.online_enabled:
            if mode != "eval":
                raise ValueError("Online World Pilot is evaluation-only")
            env_obs = self._augment_with_online_wam(env_obs)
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
            self.shutdown_online_world_pilot()

    def shutdown_online_world_pilot(self) -> dict[str, Any]:
        if self._wam_client is None:
            if self._shutdown is None:
                self._shutdown = {"shutdown": True, "was_ready": False}
            return self._shutdown
        self._shutdown = self._wam_client.close(graceful=True)
        self._wam_client = None
        return self._shutdown

    def online_world_pilot_metrics(self) -> dict[str, Any]:
        return {
            "enabled": self.online_enabled,
            "rank": self._rank,
            "query_batches": self._query_batches,
            "query_samples": self._query_samples,
            "latency_seconds": self._latency_seconds,
            "seconds_per_sample": (
                self._latency_seconds / self._query_samples
                if self._query_samples
                else None
            ),
            "intervention_mode": self.intervention_mode,
            "value_mean": (
                self._value_sum / self._query_samples
                if self.value_enabled and self._query_samples
                else None
            ),
            "value_min": self._value_min,
            "value_max": self._value_max,
            "runtime": self._health,
            "shutdown": self._shutdown,
        }


__all__ = [
    "OpenPiWorldPilotRolloutWorker",
    "validate_world_pilot_rollout_settings",
]
