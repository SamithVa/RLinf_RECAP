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

"""Opt-in rollout Worker for online Cosmos-conditioned RECAP evaluation."""

from __future__ import annotations

import time
from typing import Any, Literal

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from rlinf.data.cosmos_recap.cosmos_subprocess import (
    CosmosValueSubprocessClient,
)
from rlinf.data.cosmos_recap.online import (
    attach_online_cosmos_prediction,
    prepare_online_cosmos_batch,
    select_action_execution_prefix,
)
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker


def validate_online_cosmos_settings(
    *,
    online_enabled: bool,
    conditioning_enabled: bool,
    allow_dormant_projector: bool,
    only_eval: bool,
) -> None:
    """Validate the explicit online/dormant Cosmos evaluation modes."""

    if online_enabled and not only_eval:
        raise ValueError("Online Cosmos rollout is currently evaluation-only")
    if online_enabled and not conditioning_enabled:
        raise ValueError(
            "rollout.online_cosmos.enabled requires "
            "rollout.model.openpi.cosmos_conditioning_enabled"
        )
    if allow_dormant_projector and not conditioning_enabled:
        raise ValueError(
            "allow_dormant_projector requires Cosmos model conditioning support"
        )
    if allow_dormant_projector and online_enabled:
        raise ValueError(
            "allow_dormant_projector and online_cosmos.enabled are mutually exclusive"
        )
    if conditioning_enabled and not online_enabled and not allow_dormant_projector:
        raise ValueError(
            "Cosmos-conditioned evaluation requires online_cosmos.enabled; "
            "set allow_dormant_projector only for a checkpoint whose projector "
            "is intentionally unused"
        )


class CosmosReCapRolloutWorker(MultiStepRolloutWorker):
    """Augment current LIBERO observations with frozen Cosmos predictions.

    The class is used only by the dedicated Cosmos/RECAP evaluation entrypoint.
    Existing RLinf evaluation and training runners continue to launch
    :class:`MultiStepRolloutWorker` and therefore retain their original behavior.
    """

    def __init__(self, cfg: DictConfig) -> None:
        """Create an unloaded rollout Worker and validate opt-in settings."""

        super().__init__(cfg)
        online_cfg = OmegaConf.select(
            cfg,
            "rollout.online_cosmos",
            default=None,
        )
        self.online_cosmos_cfg = online_cfg
        self.online_cosmos_enabled = bool(
            online_cfg is not None and online_cfg.get("enabled", False)
        )
        allow_dormant_projector = bool(
            online_cfg is not None and online_cfg.get("allow_dormant_projector", False)
        )
        conditioning_enabled = bool(
            OmegaConf.select(
                cfg,
                "rollout.model.openpi.cosmos_conditioning_enabled",
                default=False,
            )
        )
        validate_online_cosmos_settings(
            online_enabled=self.online_cosmos_enabled,
            conditioning_enabled=conditioning_enabled,
            allow_dormant_projector=allow_dormant_projector,
            only_eval=self.only_eval,
        )

        self.execution_action_chunks = int(
            cfg.rollout.get(
                "execution_action_chunks",
                self.model_cfg.num_action_chunks,
            )
        )
        if self.execution_action_chunks != int(self.model_cfg.num_action_chunks):
            raise ValueError(
                "rollout.execution_action_chunks must equal "
                "rollout.model.num_action_chunks so rollout and env loop counts agree"
            )
        if self.execution_action_chunks < 1:
            raise ValueError("execution_action_chunks must be positive")

        self._cosmos_client: CosmosValueSubprocessClient | None = None
        self._cosmos_query_index = 0
        self._cosmos_query_batches = 0
        self._cosmos_query_samples = 0
        self._cosmos_latency_seconds = 0.0
        self._cosmos_latency_min_seconds: float | None = None
        self._cosmos_latency_max_seconds: float | None = None
        self._cosmos_value_sum = 0.0
        self._cosmos_value_min: float | None = None
        self._cosmos_value_max: float | None = None
        self._cosmos_health: dict[str, Any] | None = None
        self._cosmos_shutdown: dict[str, Any] | None = None

    def init_worker(self) -> dict[str, Any]:
        """Load PI0.5 and, when enabled, the colocated Cosmos subprocess."""

        super().init_worker()
        eval_seed = int(self.cfg.runner.get("eval_seed", 195))
        self.reset_eval_rng(eval_seed)
        if not self.online_cosmos_enabled:
            return {"online_cosmos_enabled": False, "rank": self._rank}

        assert self.online_cosmos_cfg is not None
        self._cosmos_client = CosmosValueSubprocessClient(self.online_cosmos_cfg)
        self._cosmos_health = self._cosmos_client.initialize()
        self.log_info(
            "Initialized colocated online Cosmos runtime with "
            f"{self._cosmos_health['parameter_count']} parameters."
        )
        return {
            "online_cosmos_enabled": True,
            "rank": self._rank,
            "runtime": self._cosmos_health,
        }

    def _augment_with_online_cosmos(
        self,
        env_obs: dict[str, Any],
    ) -> dict[str, Any]:
        if self._cosmos_client is None:
            raise RuntimeError("Online Cosmos runtime has not been initialized")
        assert self.online_cosmos_cfg is not None
        request = prepare_online_cosmos_batch(
            env_obs,
            base_seed=int(self.online_cosmos_cfg.get("seed", 195)),
            worker_rank=self._rank,
            query_index=self._cosmos_query_index,
            reverse_openpi_horizontal_flip=bool(
                self.online_cosmos_cfg.get(
                    "reverse_openpi_horizontal_flip",
                    True,
                )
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
        wall_seconds = time.perf_counter() - started
        augmented = attach_online_cosmos_prediction(
            env_obs,
            prediction,
            expected_seeds=request.seeds,
        )
        values = np.asarray(prediction["values"], dtype=np.float32)
        self._cosmos_query_index += 1
        self._cosmos_query_batches += 1
        self._cosmos_query_samples += len(values)
        self._cosmos_latency_seconds += wall_seconds
        self._cosmos_latency_min_seconds = (
            wall_seconds
            if self._cosmos_latency_min_seconds is None
            else min(self._cosmos_latency_min_seconds, wall_seconds)
        )
        self._cosmos_latency_max_seconds = (
            wall_seconds
            if self._cosmos_latency_max_seconds is None
            else max(self._cosmos_latency_max_seconds, wall_seconds)
        )
        self._cosmos_value_sum += float(values.sum())
        value_min = float(values.min())
        value_max = float(values.max())
        self._cosmos_value_min = (
            value_min
            if self._cosmos_value_min is None
            else min(self._cosmos_value_min, value_min)
        )
        self._cosmos_value_max = (
            value_max
            if self._cosmos_value_max is None
            else max(self._cosmos_value_max, value_max)
        )
        return augmented

    def predict(
        self,
        env_obs: dict[str, Any],
        mode: Literal["train", "eval"] = "train",
    ) -> tuple[torch.Tensor | np.ndarray, dict[str, Any]]:
        """Optionally query Cosmos, then execute a fixed action prefix."""

        if self.online_cosmos_enabled:
            if mode != "eval":
                raise ValueError("Online Cosmos rollout only supports eval mode")
            env_obs = self._augment_with_online_cosmos(env_obs)
        actions, result = super().predict(env_obs, mode=mode)
        actions = select_action_execution_prefix(
            actions,
            execution_steps=self.execution_action_chunks,
        )
        return actions, result

    async def evaluate(self, input_channel, output_channel):
        """Evaluate and always release the isolated Cosmos child."""

        try:
            return await super().evaluate(input_channel, output_channel)
        finally:
            self.shutdown_online_cosmos()

    def shutdown_online_cosmos(self) -> dict[str, Any]:
        """Idempotently release the colocated Cosmos runtime."""

        if self._cosmos_client is None:
            if self._cosmos_shutdown is None:
                self._cosmos_shutdown = {
                    "shutdown": True,
                    "was_ready": False,
                }
            return self._cosmos_shutdown
        self._cosmos_shutdown = self._cosmos_client.close(graceful=True)
        self._cosmos_client = None
        self.log_info("Online Cosmos runtime shutdown complete.")
        return self._cosmos_shutdown

    def online_cosmos_metrics(self) -> dict[str, Any]:
        """Return aggregate online-query and cleanup evidence."""

        sample_count = self._cosmos_query_samples
        return {
            "enabled": self.online_cosmos_enabled,
            "rank": self._rank,
            "query_batches": self._cosmos_query_batches,
            "query_samples": sample_count,
            "latency_seconds": self._cosmos_latency_seconds,
            "latency_min_seconds": self._cosmos_latency_min_seconds,
            "latency_max_seconds": self._cosmos_latency_max_seconds,
            "latency_per_sample_seconds": (
                self._cosmos_latency_seconds / sample_count if sample_count else None
            ),
            "value_mean": (
                self._cosmos_value_sum / sample_count if sample_count else None
            ),
            "value_min": self._cosmos_value_min,
            "value_max": self._cosmos_value_max,
            "runtime": self._cosmos_health,
            "shutdown": self._cosmos_shutdown,
        }


__all__ = ["CosmosReCapRolloutWorker", "validate_online_cosmos_settings"]
