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

"""Evaluation runner that records paired World Pilot query evidence."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
from rlinf.utils.metric_utils import print_metrics_table


def _json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if torch.is_tensor(value):
        value = value.detach().cpu()
        return value.item() if value.numel() == 1 else value.tolist()
    if isinstance(value, np.ndarray):
        return value.item() if value.ndim == 0 else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def aggregate_world_pilot_metrics(
    worker_metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-rank WAM latency while retaining rank-level evidence."""

    samples = sum(int(item.get("query_samples", 0)) for item in worker_metrics)
    batches = sum(int(item.get("query_batches", 0)) for item in worker_metrics)
    seconds = sum(float(item.get("latency_seconds", 0.0)) for item in worker_metrics)
    intervention_modes = sorted(
        {str(item.get("intervention_mode", "none")) for item in worker_metrics}
    )
    return {
        "enabled": any(bool(item.get("enabled", False)) for item in worker_metrics),
        "worker_count": len(worker_metrics),
        "query_batches": batches,
        "query_samples": samples,
        "aggregate_wam_seconds": seconds,
        "max_worker_seconds": max(
            (float(item.get("latency_seconds", 0.0)) for item in worker_metrics),
            default=0.0,
        ),
        "seconds_per_sample": seconds / samples if samples else None,
        "intervention_mode": (
            intervention_modes[0]
            if len(intervention_modes) == 1
            else intervention_modes
        ),
        "value_mean": (
            sum(
                float(item["value_mean"]) * int(item.get("query_samples", 0))
                for item in worker_metrics
                if item.get("value_mean") is not None
            )
            / samples
            if samples
            and any(item.get("value_mean") is not None for item in worker_metrics)
            else None
        ),
        "value_min": min(
            (
                float(item["value_min"])
                for item in worker_metrics
                if item.get("value_min") is not None
            ),
            default=None,
        ),
        "value_max": max(
            (
                float(item["value_max"])
                for item in worker_metrics
                if item.get("value_max") is not None
            ),
            default=None,
        ),
        "workers": worker_metrics,
    }


def validate_balanced_eval_metrics(cfg: Any, metrics: dict[str, Any]) -> None:
    """Reject incomplete balanced evaluation results."""
    expected = cfg.runner.get("expected_num_trajectories")
    if expected is None:
        return
    actual = int(metrics.get("num_trajectories", 0))
    if actual != int(expected):
        raise RuntimeError(
            f"Evaluation produced {actual} trajectories; expected {int(expected)}"
        )

    episodes_per_task = cfg.env.eval.get("episodes_per_task")
    task_ids = cfg.env.eval.get("task_id_filter")
    if episodes_per_task is None or task_ids is None:
        return
    for task_id in task_ids:
        key = f"task_{int(task_id):02d}/num_trajectories"
        task_actual = int(metrics.get(key, 0))
        if task_actual != int(episodes_per_task):
            raise RuntimeError(
                f"Evaluation produced {task_actual} trajectories for task "
                f"{int(task_id)}; expected {int(episodes_per_task)}"
            )


class WorldPilotEvalRunner(EmbodiedEvalRunner):
    """Run evaluation and persist World Pilot conditioning evidence."""

    def run(self) -> dict[str, Any]:
        started_at = time.time()
        started = time.perf_counter()
        eval_metrics = self.evaluate()
        finalize_collection = getattr(self.env, "finalize_eval_data_collection", None)
        if finalize_collection is not None:
            finalize_collection().wait()
        validate_balanced_eval_metrics(self.cfg, eval_metrics)
        prefixed_metrics = {f"eval/{key}": value for key, value in eval_metrics.items()}
        self.logger.info(prefixed_metrics)
        self.metric_logger.log(step=0, data=prefixed_metrics)
        print_metrics_table(
            step=0,
            total_steps=1,
            start_time=started_at,
            metrics=prefixed_metrics,
            log_path=self.metric_logger.log_path,
        )
        self.metric_logger.finish()

        worker_metrics = self.rollout.online_world_pilot_metrics().wait()
        payload = {
            "schema_version": "rlinf.world-pilot-online-eval.v1",
            "status": "passed",
            "started_at_unix": started_at,
            "wall_seconds": time.perf_counter() - started,
            "checkpoint_path": self.cfg.runner.get("ckpt_path"),
            "model_path": self.cfg.rollout.model.model_path,
            "eval_seed": int(self.cfg.runner.get("eval_seed", 195)),
            "metrics": eval_metrics,
            "world_pilot": aggregate_world_pilot_metrics(worker_metrics),
            "resolved_config": OmegaConf.to_container(self.cfg, resolve=True),
        }
        payload = _json_value(payload)
        result_path = self.cfg.runner.get("result_path")
        if result_path is None:
            result_path = Path(self.cfg.runner.logger.log_path) / "eval_result.json"
        result_path = Path(result_path).expanduser().resolve()
        result_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = result_path.with_suffix(result_path.suffix + ".tmp")
        temporary_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, result_path)
        self.logger.info("Saved World Pilot evaluation result to %s", result_path)
        return payload


__all__ = [
    "WorldPilotEvalRunner",
    "aggregate_world_pilot_metrics",
    "validate_balanced_eval_metrics",
]
