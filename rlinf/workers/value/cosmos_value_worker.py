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

"""RLinf Worker owning an isolated Python 3.10 Cosmos value subprocess."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig

from rlinf.data.cosmos_recap.cosmos_subprocess import (
    CosmosValueSubprocessClient,
)
from rlinf.scheduler import Worker


class CosmosValueWorker(Worker):
    """Own one frozen Cosmos runtime behind a cross-version local IPC boundary.

    Ray requires every actor to use the cluster's Python minor version. RLinf
    currently uses Python 3.11 while the released Cosmos environment uses 3.10,
    so this regular RLinf Worker launches one persistent Cosmos subprocess and
    communicates through a private Unix socket. Existing runners never launch
    this worker unless explicitly configured by RECAP code.
    """

    def __init__(self, cfg: DictConfig | dict[str, Any]) -> None:
        """Create an unloaded Worker from explicit local configuration."""

        super().__init__()
        self.cfg = cfg
        self._client: CosmosValueSubprocessClient | None = None
        self._initialized_at: float | None = None

    def _model_cfg(self) -> DictConfig | dict[str, Any]:
        model_cfg = self.cfg.get("cosmos_value", self.cfg)
        if not isinstance(model_cfg, (DictConfig, dict)):
            raise TypeError("cosmos_value config must be a mapping")
        return model_cfg

    def initialize(self) -> dict[str, Any]:
        """Start Python 3.10, load the local checkpoint, and connect IPC."""

        if self._client is not None and self._client.ready:
            return self.health()
        model_cfg = self._model_cfg()
        self._client = CosmosValueSubprocessClient(model_cfg)
        runtime_health = self._client.initialize()
        self._initialized_at = time.time()

        self.log_info(
            "Initialized frozen Cosmos value subprocess with "
            f"{runtime_health['parameter_count']} parameters on "
            f"{runtime_health['cuda_device_name']}."
        )
        return self.health()

    def health(self) -> dict[str, Any]:
        """Return Worker and isolated runtime readiness metadata."""

        if self._client is None:
            raise RuntimeError("Cosmos subprocess is not initialized")
        runtime_health = self._client.health()
        return {
            "ready": bool(runtime_health["ready"]),
            "rank": self._rank,
            "worker_pid": os.getpid(),
            "worker_python_executable": str(Path(sys.executable).absolute()),
            "worker_python_prefix": str(Path(sys.prefix).absolute()),
            "worker_python_version": sys.version.split()[0],
            "worker_cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "initialized_at": self._initialized_at,
            "runtime": runtime_health,
        }

    @Worker.timer("predict_cosmos_value_batch")
    def predict_batch(
        self,
        *,
        primary_images: np.ndarray,
        wrist_images: np.ndarray,
        proprios: np.ndarray,
        task_descriptions: list[str] | tuple[str, ...],
        seeds: np.ndarray | list[int] | tuple[int, ...],
        include_future_visual_latent: bool = True,
    ) -> dict[str, Any]:
        """Validate a batch and score it in the isolated Cosmos process."""

        if self._client is None:
            raise RuntimeError("Cosmos subprocess is not initialized")
        response = self._client.predict_batch(
            primary_images=primary_images,
            wrist_images=wrist_images,
            proprios=proprios,
            task_descriptions=task_descriptions,
            seeds=seeds,
            include_future_visual_latent=include_future_visual_latent,
        )
        response["worker_rank"] = self._rank
        return response

    def shutdown(self) -> dict[str, Any]:
        """Release the child model and remove its private IPC directory."""

        if self._client is None:
            return {"shutdown": True, "was_ready": False}
        result = self._client.close(graceful=True)
        self._client = None
        self.log_info("Cosmos value subprocess shutdown complete.")
        return result


__all__ = ["CosmosValueWorker"]
