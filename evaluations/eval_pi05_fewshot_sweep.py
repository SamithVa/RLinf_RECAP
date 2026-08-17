# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Evaluate PI0.5 checkpoints while retaining workers within each LIBERO suite."""

from __future__ import annotations

import csv
import fcntl
import io
import json
import math
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
import torch.multiprocessing as mp
from omegaconf import OmegaConf

from rlinf.config import validate_cfg
from rlinf.envs.libero.utils import get_benchmark_overridden
from rlinf.runners.embodied_eval_runner import EmbodiedEvalRunner
from rlinf.scheduler import Cluster
from rlinf.utils.metric_utils import print_metrics_table
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.workers.env.env_worker import EnvWorker
from rlinf.workers.rollout.hf.huggingface_worker import MultiStepRolloutWorker

mp.set_start_method("spawn", force=True)


@dataclass(frozen=True)
class EvalTarget:
    """One saved model in the few-shot checkpoint sweep."""

    step: int
    checkpoint_dir: Path
    full_weights_path: Path

    @property
    def label(self) -> str:
        """Return the RLinf checkpoint label."""
        return f"global_step_{self.step}"


@dataclass(frozen=True)
class TaskMetadata:
    """Stable identity for one task in the active LIBERO suite."""

    task_id: int
    task_name: str
    language: str


def _atomic_write_text(path: Path, content: str) -> None:
    """Replace a text file atomically so concurrent readers never see a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
    )
    temporary_path = Path(temporary_name)
    try:
        os.fchmod(fd, (path.stat().st_mode & 0o777) if path.exists() else 0o644)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as output_file:
            output_file.write(content)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _expected_steps(checkpoint_root: Path) -> list[int]:
    """Parse selected steps or discover every complete full-weight checkpoint."""
    raw_steps = os.environ.get("RLINF_PI05_FEWSHOT_EVAL_STEPS", "").strip()
    if not raw_steps:
        discovered_steps = []
        for checkpoint_dir in checkpoint_root.glob("global_step_*"):
            try:
                step = int(checkpoint_dir.name.removeprefix("global_step_"))
            except ValueError:
                continue
            full_weights_path = (
                checkpoint_dir / "actor/model_state_dict/full_weights.pt"
            )
            if full_weights_path.is_file() and full_weights_path.stat().st_size > 0:
                discovered_steps.append(step)
        if not discovered_steps:
            raise FileNotFoundError(
                "No complete global_step_*/actor/model_state_dict/full_weights.pt "
                f"checkpoints found under {checkpoint_root}"
            )
        return sorted(set(discovered_steps))

    try:
        steps = [int(value.strip()) for value in raw_steps.split(",") if value.strip()]
    except ValueError as error:
        raise ValueError(
            "RLINF_PI05_FEWSHOT_EVAL_STEPS must be a comma-separated integer list"
        ) from error
    if not steps or len(set(steps)) != len(steps) or any(step <= 0 for step in steps):
        raise ValueError(
            "At least one distinct positive checkpoint step must be selected; "
            f"got {steps}"
        )
    return steps


def _discover_targets() -> list[EvalTarget]:
    checkpoint_root = Path(os.environ["RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT"]).resolve()
    if not checkpoint_root.is_dir():
        raise FileNotFoundError(f"Missing checkpoint root: {checkpoint_root}")

    expected_shards_raw = os.environ.get(
        "RLINF_PI05_FEWSHOT_CHECKPOINT_SHARDS", ""
    ).strip()
    expected_shards = int(expected_shards_raw) if expected_shards_raw else None
    if expected_shards is not None and expected_shards <= 0:
        raise ValueError("RLINF_PI05_FEWSHOT_CHECKPOINT_SHARDS must be positive")

    targets = []
    for step in _expected_steps(checkpoint_root):
        checkpoint_dir = checkpoint_root / f"global_step_{step}"
        actor_dir = checkpoint_dir / "actor"
        full_weights_path = actor_dir / "model_state_dict/full_weights.pt"

        if not full_weights_path.is_file() or full_weights_path.stat().st_size == 0:
            raise FileNotFoundError(
                f"Incomplete checkpoint (full weights): {full_weights_path}"
            )
        # Inference loads full_weights.pt only. DCP validation is optional so a
        # checkpoint trained with any world size remains evaluable locally.
        if expected_shards is not None:
            metadata_path = actor_dir / "dcp_checkpoint/.metadata"
            shard_paths = sorted((actor_dir / "dcp_checkpoint").glob("*.distcp"))
            if not metadata_path.is_file() or metadata_path.stat().st_size == 0:
                raise FileNotFoundError(
                    f"Incomplete checkpoint (DCP metadata): {metadata_path}"
                )
            if len(shard_paths) != expected_shards or any(
                path.stat().st_size == 0 for path in shard_paths
            ):
                raise FileNotFoundError(
                    f"Expected {expected_shards} non-empty DCP shards under "
                    f"{actor_dir / 'dcp_checkpoint'}, found {len(shard_paths)}"
                )
        targets.append(
            EvalTarget(
                step=step,
                checkpoint_dir=checkpoint_dir,
                full_weights_path=full_weights_path,
            )
        )
    return targets


def _discover_all_targets() -> list[EvalTarget]:
    """Discover every complete full-weight checkpoint for shared summaries."""
    checkpoint_root = Path(os.environ["RLINF_PI05_FEWSHOT_CHECKPOINT_ROOT"]).resolve()
    targets = []
    for checkpoint_dir in checkpoint_root.glob("global_step_*"):
        try:
            step = int(checkpoint_dir.name.removeprefix("global_step_"))
        except ValueError:
            continue
        full_weights_path = checkpoint_dir / "actor/model_state_dict/full_weights.pt"
        if full_weights_path.is_file() and full_weights_path.stat().st_size > 0:
            targets.append(
                EvalTarget(
                    step=step,
                    checkpoint_dir=checkpoint_dir,
                    full_weights_path=full_weights_path,
                )
            )
    if not targets:
        raise FileNotFoundError(
            "No complete global_step_*/actor/model_state_dict/full_weights.pt "
            f"checkpoints found under {checkpoint_root}"
        )
    return sorted(targets, key=lambda target: target.step)


def _load_task_metadata(suite_name: str) -> list[TaskMetadata]:
    """Load ordered task names and language instructions from local LIBERO."""
    task_suite = get_benchmark_overridden(suite_name)()
    return [
        TaskMetadata(
            task_id=task_id,
            task_name=str(task_suite.get_task(task_id).name),
            language=str(task_suite.get_task(task_id).language),
        )
        for task_id in range(task_suite.get_num_tasks())
    ]


def _configure_balanced_evaluation(cfg, task_count: int) -> None:
    """Derive an exact balanced trajectory contract when requested."""
    episodes_per_task = cfg.env.eval.get("episodes_per_task", None)
    if episodes_per_task is None:
        return
    episodes_per_task = int(episodes_per_task)
    if episodes_per_task <= 0:
        raise ValueError("env.eval.episodes_per_task must be positive or null")

    expected_trajectories = task_count * episodes_per_task
    total_num_envs = int(cfg.env.eval.total_num_envs)
    if total_num_envs <= 0 or total_num_envs > expected_trajectories:
        raise ValueError(
            "env.eval.total_num_envs must be in [1, expected trajectories]; "
            f"got {total_num_envs} for {expected_trajectories} trajectories"
        )
    max_episode_steps = int(cfg.env.eval.max_episode_steps)
    num_action_chunks = int(cfg.rollout.model.num_action_chunks)
    if max_episode_steps % num_action_chunks != 0:
        raise ValueError(
            "env.eval.max_episode_steps must be divisible by "
            f"rollout.model.num_action_chunks ({num_action_chunks})"
        )

    rollout_waves = math.ceil(expected_trajectories / total_num_envs)
    cfg.env.eval.episodes_per_task = episodes_per_task
    cfg.env.eval.max_steps_per_rollout_epoch = max_episode_steps * rollout_waves
    cfg.runner.expected_num_trajectories = expected_trajectories


def _json_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return value.item() if value.size == 1 else value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _validate_metrics(metrics: dict[str, Any], expected_trajectories: int) -> None:
    required = {"eval/success_once", "eval/num_trajectories"}
    missing = sorted(required - metrics.keys())
    if missing:
        raise RuntimeError(f"Evaluation did not return required metrics: {missing}")

    num_trajectories = int(_json_value(metrics["eval/num_trajectories"]))
    if num_trajectories != expected_trajectories:
        raise RuntimeError(
            f"Expected {expected_trajectories} unique trajectories, got "
            f"{num_trajectories}"
        )
    for name, value in metrics.items():
        json_value = _json_value(value)
        if isinstance(json_value, (int, float)) and not math.isfinite(json_value):
            raise RuntimeError(f"Non-finite evaluation metric {name}: {json_value}")


def _build_task_results(
    metrics: dict[str, Any],
    task_metadata: list[TaskMetadata],
    expected_per_task: int | None,
) -> list[dict[str, Any]]:
    """Validate and materialize exact per-task success counts and rates."""
    results = []
    for task in task_metadata:
        prefix = f"eval/task_{task.task_id:02d}"
        required = {
            "success_rate": f"{prefix}/success_once",
            "num_successes": f"{prefix}/num_successes",
            "num_trajectories": f"{prefix}/num_trajectories",
        }
        missing = [
            metric_name
            for metric_name in required.values()
            if metric_name not in metrics
        ]
        if missing:
            if expected_per_task is None:
                continue
            raise RuntimeError(
                f"Missing task-level metrics for task {task.task_id}: {missing}"
            )

        success_rate = float(_json_value(metrics[required["success_rate"]]))
        num_successes = int(_json_value(metrics[required["num_successes"]]))
        num_trajectories = int(_json_value(metrics[required["num_trajectories"]]))
        if num_trajectories <= 0:
            raise RuntimeError(f"Task {task.task_id} has no evaluation trajectories")
        if not 0 <= num_successes <= num_trajectories:
            raise RuntimeError(
                f"Invalid success count for task {task.task_id}: "
                f"{num_successes}/{num_trajectories}"
            )
        exact_rate = num_successes / num_trajectories
        if not math.isclose(success_rate, exact_rate, rel_tol=0.0, abs_tol=1e-8):
            raise RuntimeError(
                f"Inconsistent success rate for task {task.task_id}: "
                f"metric={success_rate}, counts={num_successes}/{num_trajectories}"
            )
        if expected_per_task is not None and num_trajectories != expected_per_task:
            raise RuntimeError(
                f"Expected {expected_per_task} trajectories for task "
                f"{task.task_id}, got {num_trajectories}"
            )
        results.append(
            {
                "task_id": task.task_id,
                "task_name": task.task_name,
                "language": task.language,
                "num_successes": num_successes,
                "num_trajectories": num_trajectories,
                "success_rate": exact_rate,
            }
        )

    total_trajectories = sum(row["num_trajectories"] for row in results)
    expected_total = int(_json_value(metrics["eval/num_trajectories"]))
    if total_trajectories != expected_total:
        raise RuntimeError(
            "Task trajectory counts do not match suite total: "
            f"{total_trajectories} != {expected_total}"
        )
    total_successes = sum(row["num_successes"] for row in results)
    suite_success_rate = float(_json_value(metrics["eval/success_once"]))
    exact_suite_rate = total_successes / total_trajectories
    if not math.isclose(
        suite_success_rate, exact_suite_rate, rel_tol=0.0, abs_tol=1e-6
    ):
        raise RuntimeError(
            "Suite success rate does not match per-task counts: "
            f"metric={suite_success_rate}, counts={total_successes}/{total_trajectories}"
        )
    return results


def _validate_pi05_libero_action_contract(cfg) -> None:
    """Fail before rollout if the PI0.5 gripper adapter can be bypassed."""
    model_type = str(cfg.rollout.model.model_type)
    action_dim = int(cfg.rollout.model.action_dim)
    action_adapter = cfg.env.eval.get("action_adapter", None)
    if model_type != "openpi" or action_dim != 7:
        raise ValueError(
            "PI0.5 LIBERO evaluation requires model_type=openpi and action_dim=7; "
            f"got model_type={model_type!r}, action_dim={action_dim}."
        )
    if action_adapter != "pi05_openpi":
        raise ValueError(
            "PI0.5 LIBERO evaluation requires "
            "env.eval.action_adapter=pi05_openpi so gripper outputs are mapped "
            "from OpenPI [0, 1] semantics to LIBERO signed semantics."
        )


def _write_result(
    cfg,
    target: EvalTarget,
    target_dir: Path,
    metrics: dict[str, Any],
    task_results: list[dict[str, Any]],
    elapsed_seconds: float,
) -> None:
    episodes_per_task = cfg.env.eval.get("episodes_per_task", None)
    result = {
        "schema_version": 2,
        "suite": cfg.env.eval.task_suite_name,
        "label": target.label,
        "step": target.step,
        "checkpoint_dir": str(target.checkpoint_dir),
        "checkpoint_path": str(target.full_weights_path),
        "norm_stats_path": str(cfg.rollout.model.openpi_data.norm_stats_path),
        "elapsed_seconds": elapsed_seconds,
        "evaluation_contract": {
            "seed": int(cfg.runner.eval_seed),
            "num_trajectories": int(cfg.runner.expected_num_trajectories),
            "episodes_per_task": (
                int(episodes_per_task) if episodes_per_task is not None else None
            ),
            "total_num_envs": int(cfg.env.eval.total_num_envs),
            "max_episode_steps": int(cfg.env.eval.max_episode_steps),
            "max_steps_per_rollout_epoch": int(
                cfg.env.eval.max_steps_per_rollout_epoch
            ),
            "num_action_chunks": int(cfg.rollout.model.num_action_chunks),
            "num_denoising_steps": int(cfg.rollout.model.num_steps),
            "action_adapter": str(cfg.env.eval.action_adapter),
        },
        "metrics": {
            name: _json_value(value)
            for name, value in metrics.items()
            if not name.startswith("eval/task_")
        },
        "task_results": task_results,
    }
    result_path = target_dir / "eval_metrics.json"
    with result_path.open("w", encoding="utf-8") as result_file:
        json.dump(result, result_file, indent=2, ensure_ascii=False)
        result_file.write("\n")

    task_columns = [
        "task_id",
        "task_name",
        "language",
        "num_successes",
        "num_trajectories",
        "success_rate",
    ]
    with (target_dir / "task_success_rates.csv").open(
        "w", encoding="utf-8", newline=""
    ) as task_file:
        writer = csv.DictWriter(task_file, fieldnames=task_columns)
        writer.writeheader()
        writer.writerows(task_results)


def _print_task_results(task_results: list[dict[str, Any]]) -> None:
    """Print one concise, count-backed success line per task."""
    print("Per-task LIBERO success rates:")
    for row in task_results:
        print(
            f"  task {row['task_id']:02d}: "
            f"{row['num_successes']}/{row['num_trajectories']} "
            f"({100.0 * row['success_rate']:.2f}%) | {row['language']}"
        )


def _result_matches_contract(
    cfg,
    target: EvalTarget,
    target_dir: Path,
    task_metadata: list[TaskMetadata],
) -> bool:
    """Return whether a completed result matches the active eval contract."""
    result_path = target_dir / "eval_metrics.json"
    if not (target_dir / "COMPLETED").is_file() or not result_path.is_file():
        return False
    try:
        with result_path.open(encoding="utf-8") as result_file:
            result = json.load(result_file)
    except (OSError, json.JSONDecodeError):
        return False

    episodes_per_task = cfg.env.eval.get("episodes_per_task", None)
    expected_contract = {
        "seed": int(cfg.runner.eval_seed),
        "num_trajectories": int(cfg.runner.expected_num_trajectories),
        "episodes_per_task": (
            int(episodes_per_task) if episodes_per_task is not None else None
        ),
        "total_num_envs": int(cfg.env.eval.total_num_envs),
        "max_episode_steps": int(cfg.env.eval.max_episode_steps),
        "max_steps_per_rollout_epoch": int(cfg.env.eval.max_steps_per_rollout_epoch),
        "num_action_chunks": int(cfg.rollout.model.num_action_chunks),
        "num_denoising_steps": int(cfg.rollout.model.num_steps),
        "action_adapter": str(cfg.env.eval.action_adapter),
    }
    if result.get("schema_version") != 2:
        return False
    if result.get("suite") != str(cfg.env.eval.task_suite_name):
        return False
    if result.get("step") != target.step:
        return False
    if Path(result.get("checkpoint_path", "")).resolve() != target.full_weights_path:
        return False
    expected_norm_stats = Path(
        str(cfg.rollout.model.openpi_data.norm_stats_path)
    ).resolve()
    if Path(result.get("norm_stats_path", "")).resolve() != expected_norm_stats:
        return False
    if result.get("evaluation_contract") != expected_contract:
        return False

    task_results = result.get("task_results")
    if not isinstance(task_results, list) or not task_results:
        return False
    valid_task_ids = {task.task_id for task in task_metadata}
    if any(row.get("task_id") not in valid_task_ids for row in task_results):
        return False
    if sum(int(row.get("num_trajectories", 0)) for row in task_results) != int(
        cfg.runner.expected_num_trajectories
    ):
        return False
    if episodes_per_task is not None:
        if len(task_results) != len(task_metadata):
            return False
        if any(
            int(row.get("num_trajectories", 0)) != int(episodes_per_task)
            for row in task_results
        ):
            return False
    return True


def _write_suite_summary_unlocked(
    cfg,
    suite_dir: Path,
    targets: list[EvalTarget],
    task_metadata: list[TaskMetadata],
) -> None:
    rows = []
    task_rows = []
    for target in targets:
        target_dir = suite_dir / target.label
        result_path = target_dir / "eval_metrics.json"
        is_complete = _result_matches_contract(cfg, target, target_dir, task_metadata)
        if is_complete:
            with result_path.open(encoding="utf-8") as result_file:
                result = json.load(result_file)
            row = {
                "suite": result["suite"],
                "label": result["label"],
                "step": result["step"],
                "status": "completed",
                "elapsed_seconds": result["elapsed_seconds"],
                "checkpoint_path": result["checkpoint_path"],
                **result["metrics"],
            }
            task_rows.extend(
                {
                    "suite": result["suite"],
                    "label": result["label"],
                    "step": result["step"],
                    **task_result,
                }
                for task_result in result["task_results"]
            )
        else:
            has_stale_result = (
                target_dir / "COMPLETED"
            ).is_file() and result_path.is_file()
            row = {
                "suite": suite_dir.name,
                "label": target.label,
                "step": target.step,
                "status": (
                    "failed"
                    if (target_dir / "FAILED").is_file()
                    else "stale"
                    if has_stale_result
                    else "pending"
                ),
                "checkpoint_path": str(target.full_weights_path),
            }
        rows.append(row)

    _atomic_write_text(
        suite_dir / "summary.json",
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n",
    )
    preferred_columns = [
        "suite",
        "label",
        "step",
        "status",
        "eval/success_once",
        "eval/num_trajectories",
        "eval/success_at_end",
        "eval/episode_len",
        "eval/return",
        "elapsed_seconds",
        "checkpoint_path",
    ]
    discovered_columns = sorted({key for row in rows for key in row})
    columns = preferred_columns + [
        column for column in discovered_columns if column not in preferred_columns
    ]
    summary_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        summary_buffer,
        fieldnames=columns,
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_text(suite_dir / "summary.csv", summary_buffer.getvalue())

    _atomic_write_text(
        suite_dir / "task_success_rates.json",
        json.dumps(task_rows, indent=2, ensure_ascii=False) + "\n",
    )
    task_columns = [
        "suite",
        "label",
        "step",
        "task_id",
        "task_name",
        "language",
        "num_successes",
        "num_trajectories",
        "success_rate",
    ]
    task_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(task_buffer, fieldnames=task_columns)
    writer.writeheader()
    writer.writerows(task_rows)
    _atomic_write_text(
        suite_dir / "task_success_rates.csv",
        task_buffer.getvalue(),
    )


def _write_suite_summary(
    cfg,
    suite_dir: Path,
    targets: list[EvalTarget],
    task_metadata: list[TaskMetadata],
) -> None:
    """Serialize a fresh suite summary while holding a cross-process lock."""
    lock_path = suite_dir / ".summary.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            _write_suite_summary_unlocked(
                cfg,
                suite_dir,
                targets,
                task_metadata,
            )
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _close_worker_groups(*groups) -> None:
    """Synchronously terminate workers so suites cannot overlap on one runtime."""
    active_exception = sys.exc_info()[0] is not None
    cleanup_errors = []
    for group in groups:
        if group is None:
            continue
        close_workers = getattr(group, "close", None)
        if close_workers is not None:
            try:
                close_workers().wait()
            except BaseException as error:
                cleanup_errors.append(error)
                print(
                    f"Failed to close environments in {group.worker_group_name}: "
                    f"{error}",
                    file=sys.stderr,
                )
        try:
            group._close()
        except BaseException as error:  # Cleanup must continue for every group.
            cleanup_errors.append(error)
            print(
                f"Failed to close worker group {group.worker_group_name}: {error}",
                file=sys.stderr,
            )
    if cleanup_errors and not active_exception:
        raise RuntimeError(
            "Failed to close one or more evaluation worker groups"
        ) from cleanup_errors[0]


@hydra.main(
    version_base="1.1",
    config_path="libero/pi05_fewshot_eval",
    config_name="libero_spatial",
)
def main(cfg) -> None:
    cfg.runner.task_type = "embodied_eval"
    task_metadata = _load_task_metadata(str(cfg.env.eval.task_suite_name))
    _configure_balanced_evaluation(cfg, task_count=len(task_metadata))
    cfg = validate_cfg(cfg)
    _validate_pi05_libero_action_contract(cfg)
    suite_dir = Path(cfg.runner.logger.log_path).resolve()
    suite_dir.mkdir(parents=True, exist_ok=True)
    targets = _discover_targets()
    all_targets = _discover_all_targets()
    suite_completed_path = suite_dir / "SUITE_COMPLETED"
    suite_completed_path.unlink(missing_ok=True)

    with (suite_dir / "resolved_config.yaml").open(
        "w", encoding="utf-8"
    ) as config_file:
        config_file.write(OmegaConf.to_yaml(cfg, resolve=True))

    _write_suite_summary(cfg, suite_dir, all_targets, task_metadata)
    if all(
        _result_matches_contract(cfg, target, suite_dir / target.label, task_metadata)
        for target in targets
    ):
        if all(
            _result_matches_contract(
                cfg,
                target,
                suite_dir / target.label,
                task_metadata,
            )
            for target in all_targets
        ):
            suite_completed_path.touch()
        print(f"All targets were already complete: {suite_dir}")
        return

    cluster = Cluster(cluster_cfg=cfg.cluster)
    component_placement = HybridComponentPlacement(cfg, cluster)
    rollout_group = MultiStepRolloutWorker.create_group(cfg).launch(
        cluster,
        name=cfg.rollout.group_name,
        placement_strategy=component_placement.get_strategy("rollout"),
    )
    env_group = EnvWorker.create_group(cfg).launch(
        cluster,
        name=cfg.env.group_name,
        placement_strategy=component_placement.get_strategy("env"),
    )
    runner = EmbodiedEvalRunner(cfg=cfg, rollout=rollout_group, env=env_group)

    try:
        runner.init_workers()
        for target_index, target in enumerate(targets):
            target_dir = suite_dir / target.label
            completed_path = target_dir / "COMPLETED"
            if _result_matches_contract(cfg, target, target_dir, task_metadata):
                print(f"Skipping completed target: {target.label}")
                continue

            target_dir.mkdir(parents=True, exist_ok=True)
            failed_path = target_dir / "FAILED"
            completed_path.unlink(missing_ok=True)
            failed_path.unlink(missing_ok=True)
            print(
                f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] "
                f"Starting {cfg.env.eval.task_suite_name}/{target.label}"
            )
            try:
                rollout_group.load_eval_model(
                    checkpoint_path=str(target.full_weights_path)
                ).wait()
                rollout_group.reset_eval_rng(seed=int(cfg.runner.eval_seed)).wait()
                start_time = time.time()
                eval_metrics = runner.evaluate()
                elapsed_seconds = time.time() - start_time
                metrics = {
                    f"eval/{name}": value for name, value in eval_metrics.items()
                }
                _validate_metrics(
                    metrics,
                    expected_trajectories=int(cfg.runner.expected_num_trajectories),
                )
                episodes_per_task = cfg.env.eval.get("episodes_per_task", None)
                task_results = _build_task_results(
                    metrics,
                    task_metadata,
                    expected_per_task=(
                        int(episodes_per_task)
                        if episodes_per_task is not None
                        else None
                    ),
                )
                runner.metric_logger.log(step=target_index, data=metrics)
                print_metrics_table(
                    step=target_index,
                    total_steps=len(targets),
                    start_time=start_time,
                    metrics=metrics,
                    log_path=str(target_dir),
                )
                _print_task_results(task_results)
                _write_result(
                    cfg,
                    target,
                    target_dir,
                    metrics,
                    task_results,
                    elapsed_seconds,
                )
                completed_path.touch()
                _write_suite_summary(cfg, suite_dir, all_targets, task_metadata)
                print(
                    f"[{time.strftime('%Y-%m-%dT%H:%M:%S%z')}] "
                    f"Completed {cfg.env.eval.task_suite_name}/{target.label} "
                    f"in {elapsed_seconds:.1f}s"
                )
            except BaseException:
                failed_path.touch()
                _write_suite_summary(cfg, suite_dir, all_targets, task_metadata)
                raise
    finally:
        try:
            runner.metric_logger.finish()
        finally:
            _close_worker_groups(env_group, rollout_group)

    _write_suite_summary(cfg, suite_dir, all_targets, task_metadata)
    if not all(
        _result_matches_contract(cfg, target, suite_dir / target.label, task_metadata)
        for target in targets
    ):
        raise RuntimeError("Suite sweep ended without all targets complete")
    if all(
        _result_matches_contract(
            cfg,
            target,
            suite_dir / target.label,
            task_metadata,
        )
        for target in all_targets
    ):
        suite_completed_path.touch()
        print(f"Full suite sweep complete: {suite_dir / 'summary.csv'}")
    else:
        print(
            "Selected targets are complete; other checkpoints remain pending: "
            f"{suite_dir / 'summary.csv'}"
        )


if __name__ == "__main__":
    main()
