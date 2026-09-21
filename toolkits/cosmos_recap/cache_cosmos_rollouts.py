#!/usr/bin/env python3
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

"""Cache frozen Cosmos outputs for success/failure rollouts through RLinf."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from rlinf.data.cosmos_recap import (  # noqa: E402
    COSMOS_ROLLOUT_CACHE_SCHEMA_VERSION,
    CosmosRolloutEpisode,
    CosmosValuePaths,
    commit_cosmos_cache_batch,
    cosmos_rollout_cache_path,
    cosmos_rollout_fingerprint,
    decode_cosmos_rollout_jpeg,
    read_cosmos_rollout_episodes,
    select_pending_cache_frames,
    stable_sample_seed,
    validate_cosmos_rollout_cache,
)
from rlinf.data.cosmos_recap.cosmos_subprocess import (  # noqa: E402
    CosmosValueSubprocessClient,
)
from rlinf.data.cosmos_recap.isolation import (  # noqa: E402
    manifest_status,
    quarantine_file,
    record_isolation_issue,
)
from rlinf.scheduler import Cluster, PackedPlacementStrategy  # noqa: E402
from rlinf.workers.value import CosmosValueWorker  # noqa: E402
from toolkits.cosmos_recap.cache_cosmos_lerobot import (  # noqa: E402
    _atomic_write_json,
    _cluster_cfg,
    _reset_cluster_singleton,
    _worker_cfg,
)


@dataclass(frozen=True)
class RolloutWork:
    """One rollout cache and its incomplete target prefix."""

    episode: CosmosRolloutEpisode
    partial_path: Path
    final_path: Path
    pending_frames: np.ndarray
    completed_before: int
    target_frames: int


def parse_args() -> argparse.Namespace:
    """Parse rollout-cache generation arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/LIBERO-Cosmos-Policy"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/derived/cosmos_recap/rollout_cache_v1"),
    )
    parser.add_argument(
        "--policy-dir",
        type=Path,
        default=Path("model/Cosmos-Policy-LIBERO-Predict2-2B"),
    )
    parser.add_argument(
        "--base-model-dir",
        type=Path,
        default=Path("model/Cosmos-Predict2-2B-Video2World"),
    )
    parser.add_argument(
        "--cosmos-python",
        type=Path,
        default=Path(".venv/cosmos/bin/python"),
    )
    parser.add_argument(
        "--suite",
        choices=("all", "libero_spatial", "libero_object", "libero_goal", "libero_10"),
        default="all",
    )
    parser.add_argument(
        "--outcome",
        choices=("all", "success", "failure"),
        default="all",
    )
    parser.add_argument("--task-id", type=int, action="append")
    parser.add_argument("--episode-id", type=int, action="append")
    parser.add_argument("--source-name", action="append")
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--selection-manifest-key", default="cosmos")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument(
        "--max-frames-per-episode",
        type=int,
        default=0,
        help="Target total prefix frames; 0 means complete rollouts.",
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument("--num-denoising-steps", type=int, default=5)
    parser.add_argument("--gpu-rank", type=int, default=0)
    parser.add_argument(
        "--direct-subprocess",
        action="store_true",
        help=(
            "Run the isolated Cosmos subprocess directly instead of placing "
            "an owning worker through Ray. CUDA_VISIBLE_DEVICES must be set."
        ),
    )
    parser.add_argument(
        "--compression",
        choices=("none", "lzf", "gzip"),
        default="lzf",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument(
        "--quarantine-dir",
        type=Path,
        help=(
            "Directory for invalid cache artifacts; defaults to "
            "<output-dir>/_quarantine."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    for name in ("num_shards", "batch_size", "num_denoising_steps"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    for name in ("max_episodes", "max_frames_per_episode", "gpu_rank"):
        if getattr(args, name) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("--shard-index must be in [0, --num-shards)")
    for name in ("task_id", "episode_id"):
        values = getattr(args, name)
        if values and min(values) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    return args


def _import_h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - explicit runtime dependency
        raise ImportError("h5py is required for rollout cache generation") from exc
    return h5py


def _quarantine_rollout_caches(
    *,
    output_dir: Path,
    quarantine_dir: Path,
    episode: CosmosRolloutEpisode,
) -> list[str]:
    """Move invalid final/partial rollout caches out of normal discovery."""

    paths = (
        cosmos_rollout_cache_path(output_dir, episode.path),
        cosmos_rollout_cache_path(output_dir, episode.path, partial=True),
    )
    quarantined = []
    for path in paths:
        destination = quarantine_file(
            path,
            quarantine_dir,
            relative_to=output_dir,
        )
        if destination is not None:
            quarantined.append(str(destination))
    return quarantined


def _select_episodes(
    episodes: list[CosmosRolloutEpisode],
    args: argparse.Namespace,
) -> list[CosmosRolloutEpisode]:
    requested_names = set(args.source_name or ())
    if args.selection_manifest is not None:
        manifest = json.loads(args.selection_manifest.read_text(encoding="utf-8"))
        if args.selection_manifest_key not in manifest:
            raise ValueError(
                "Selection manifest has no cohort "
                f"{args.selection_manifest_key!r}: {args.selection_manifest}"
            )
        manifest_names = {
            Path(record["path"]).name
            for record in manifest[args.selection_manifest_key]
        }
        if requested_names:
            requested_names.intersection_update(manifest_names)
            if not requested_names:
                raise ValueError(
                    "Explicit source names do not overlap the selection manifest"
                )
        else:
            requested_names = manifest_names
    requested_tasks = set(args.task_id or ())
    requested_episodes = set(args.episode_id or ())
    selected = []
    for episode in episodes:
        if args.suite != "all" and episode.suite != args.suite:
            continue
        if args.outcome != "all" and episode.success != (args.outcome == "success"):
            continue
        if requested_names and episode.path.name not in requested_names:
            continue
        if requested_tasks and episode.task_id not in requested_tasks:
            continue
        if requested_episodes and episode.episode_id not in requested_episodes:
            continue
        selected.append(episode)
    if requested_names:
        missing = requested_names - {episode.path.name for episode in selected}
        if missing:
            raise ValueError(
                f"Requested rollout names were not selected: {sorted(missing)}"
            )
    selected = [
        episode
        for position, episode in enumerate(selected)
        if position % args.num_shards == args.shard_index
    ]
    if args.max_episodes:
        selected = selected[: args.max_episodes]
    if not selected:
        raise ValueError("No Cosmos rollouts matched the requested selection")
    return selected


def _generation_attrs(
    episode: CosmosRolloutEpisode,
    *,
    fingerprint: str,
    paths: CosmosValuePaths,
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "schema_version": COSMOS_ROLLOUT_CACHE_SCHEMA_VERSION,
        "dataset_fingerprint": fingerprint,
        "source_episode": episode.path.name,
        "source_episode_path": str(episode.path),
        "source_episode_size": episode.path.stat().st_size,
        "suite": episode.suite,
        "task_id": episode.task_id,
        "episode_id": episode.episode_id,
        "success": episode.success,
        "task_description": episode.task_description,
        "num_frames": episode.num_frames,
        "generation_mode": "joint",
        "chunk_size": 16,
        "base_seed": args.seed,
        "num_denoising_steps": args.num_denoising_steps,
        "cosmos_policy_checkpoint": str(paths.policy_checkpoint),
        "cosmos_tokenizer_checkpoint": str(paths.tokenizer_checkpoint),
        "value_normalization": "clip((raw_value + 1) / 2, 0, 1)",
        "action_usage": "Cosmos-internal action discarded",
    }


def _initialize_cache(
    path: Path,
    *,
    attrs: dict[str, Any],
    compression: str,
) -> None:
    h5py = _import_h5py()
    selected_compression = None if compression == "none" else compression
    num_frames = int(attrs["num_frames"])
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "x") as cache:
        for name, value in attrs.items():
            cache.attrs[name] = value
        cache.create_dataset(
            "future_visual_latent",
            shape=(num_frames, 16, 2, 28, 28),
            dtype=np.float16,
            chunks=(1, 16, 2, 28, 28),
            compression=selected_compression,
        )
        for name in ("value", "raw_value"):
            cache.create_dataset(
                name,
                shape=(num_frames,),
                dtype=np.float32,
                chunks=(min(1024, num_frames),),
                compression=selected_compression,
                fillvalue=np.nan,
            )
        cache.create_dataset(
            "sample_seed",
            shape=(num_frames,),
            dtype=np.int64,
            fillvalue=-1,
        )
        cache.create_dataset("frame_index", data=np.arange(num_frames, dtype=np.int32))
        cache.create_dataset(
            "completed",
            shape=(num_frames,),
            dtype=np.bool_,
            fillvalue=False,
        )
        cache.flush()


def _require_attrs(cache: Any, expected: dict[str, Any]) -> None:
    for name, value in expected.items():
        actual = cache.attrs.get(name)
        if actual != value:
            raise ValueError(
                f"Rollout cache generation mismatch: {name}={actual!r}, "
                f"expected {value!r}: {cache.filename}"
            )


def _prepare_work(
    episode: CosmosRolloutEpisode,
    *,
    fingerprint: str,
    paths: CosmosValuePaths,
    args: argparse.Namespace,
) -> RolloutWork:
    h5py = _import_h5py()
    final_path = cosmos_rollout_cache_path(args.output_dir, episode.path)
    partial_path = cosmos_rollout_cache_path(
        args.output_dir,
        episode.path,
        partial=True,
    )
    attrs = _generation_attrs(
        episode,
        fingerprint=fingerprint,
        paths=paths,
        args=args,
    )
    if args.overwrite and not args.dry_run:
        final_path.unlink(missing_ok=True)
        partial_path.unlink(missing_ok=True)
    target = (
        episode.num_frames
        if args.max_frames_per_episode == 0
        else min(args.max_frames_per_episode, episode.num_frames)
    )
    if final_path.is_file():
        validate_cosmos_rollout_cache(
            final_path,
            episode=episode,
            dataset_fingerprint=fingerprint,
        )
        with h5py.File(final_path, "r") as cache:
            _require_attrs(cache, attrs)
        return RolloutWork(
            episode,
            partial_path,
            final_path,
            np.empty(0, dtype=np.int64),
            episode.num_frames,
            target,
        )
    if not partial_path.is_file():
        completed = np.zeros(episode.num_frames, dtype=np.bool_)
        if not args.dry_run:
            _initialize_cache(
                partial_path,
                attrs=attrs,
                compression=args.compression,
            )
    else:
        validate_cosmos_rollout_cache(
            partial_path,
            episode=episode,
            dataset_fingerprint=fingerprint,
            require_complete=False,
        )
        with h5py.File(partial_path, "r") as cache:
            _require_attrs(cache, attrs)
            completed = np.asarray(cache["completed"], dtype=np.bool_)
    if completed.all() and not args.dry_run:
        os.replace(partial_path, final_path)
        return RolloutWork(
            episode,
            partial_path,
            final_path,
            np.empty(0, dtype=np.int64),
            episode.num_frames,
            target,
        )
    return RolloutWork(
        episode,
        partial_path,
        final_path,
        select_pending_cache_frames(
            completed,
            max_frames=args.max_frames_per_episode,
        ),
        int(completed.sum()),
        target,
    )


def _generate_rollout(
    work: RolloutWork,
    *,
    worker_group,
    fingerprint: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    h5py = _import_h5py()
    episode = work.episode
    if len(work.pending_frames) == 0:
        return {
            "source_episode": episode.path.name,
            "status": "complete" if work.final_path.is_file() else "target-complete",
            "generated_frames": 0,
            "completed_before": work.completed_before,
            "completed_after": work.completed_before,
            "target_frames": work.target_frames,
        }
    generated = 0
    started = time.perf_counter()
    with (
        h5py.File(episode.path, "r") as source,
        h5py.File(
            work.partial_path,
            "r+",
        ) as cache,
    ):
        for offset in range(0, len(work.pending_frames), args.batch_size):
            indices = work.pending_frames[offset : offset + args.batch_size]
            primary = np.stack(
                [
                    decode_cosmos_rollout_jpeg(source["primary_images_jpeg"][index])
                    for index in indices
                ]
            )
            wrist = np.stack(
                [
                    decode_cosmos_rollout_jpeg(source["wrist_images_jpeg"][index])
                    for index in indices
                ]
            )
            if str(source.attrs.get("image_orientation", "cosmos")) == "openpi":
                # Evaluation exports store the policy-facing horizontal flip.
                # Cosmos expects the released rollout orientation, so undo it.
                primary = np.ascontiguousarray(primary[:, :, ::-1])
                wrist = np.ascontiguousarray(wrist[:, :, ::-1])
            proprios = np.asarray(source["proprio"][indices], dtype=np.float32)
            seeds = np.asarray(
                [
                    stable_sample_seed(args.seed, episode.path.name, int(index))
                    for index in indices
                ],
                dtype=np.int64,
            )
            response = worker_group.predict_batch(
                primary_images=primary,
                wrist_images=wrist,
                proprios=proprios,
                task_descriptions=[episode.task_description] * len(indices),
                seeds=seeds,
                include_future_visual_latent=True,
            )
            if not args.direct_subprocess:
                response = response.wait()[0]
            commit_cosmos_cache_batch(
                cache,
                frame_indices=indices,
                future_visual_latents=response["future_visual_latents"],
                values=response["values"],
                raw_values=response["raw_values"],
                sample_seeds=response["seeds"],
            )
            generated += len(indices)
            print(
                f"{episode.path.name} frames={indices[0]}..{indices[-1]} "
                f"target={work.target_frames} values={response['values'].tolist()}",
                flush=True,
            )
        completed = np.asarray(cache["completed"], dtype=np.bool_)
    complete = bool(completed.all())
    if complete:
        os.replace(work.partial_path, work.final_path)
    cache_path = work.final_path if complete else work.partial_path
    validation = validate_cosmos_rollout_cache(
        cache_path,
        episode=episode,
        dataset_fingerprint=fingerprint,
        require_complete=complete,
    )
    return {
        "source_episode": episode.path.name,
        "status": "complete" if complete else "partial",
        "generated_frames": generated,
        "completed_before": work.completed_before,
        "completed_after": int(completed.sum()),
        "target_frames": work.target_frames,
        "cache": str(cache_path),
        "seconds": time.perf_counter() - started,
        "validation": validation,
    }


def main() -> None:
    """Generate source-bound success/failure rollout caches."""

    args = parse_args()
    args.dataset = args.dataset.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.quarantine_dir = (
        (args.quarantine_dir or (args.output_dir / "_quarantine"))
        .expanduser()
        .resolve()
    )
    args.policy_dir = args.policy_dir.expanduser().resolve()
    args.base_model_dir = args.base_model_dir.expanduser().resolve()
    args.cosmos_python = args.cosmos_python.expanduser().absolute()
    paths = CosmosValuePaths.from_local_assets(args.policy_dir, args.base_model_dir)
    fingerprint = cosmos_rollout_fingerprint(args.dataset)
    outcomes = None
    if args.outcome != "all":
        outcomes = {args.outcome == "success"}
    rejected_episodes: list[dict[str, Any]] = []
    episodes = _select_episodes(
        read_cosmos_rollout_episodes(
            args.dataset,
            suites=None if args.suite == "all" else {args.suite},
            task_ids=set(args.task_id) if args.task_id else None,
            episode_ids=set(args.episode_id) if args.episode_id else None,
            outcomes=outcomes,
            source_names=set(args.source_name) if args.source_name else None,
            continue_on_error=args.continue_on_error,
            rejected_episodes=rejected_episodes,
        ),
        args,
    )
    works: list[RolloutWork] = []
    preflight_results: list[dict[str, Any]] = []
    for episode in episodes:
        try:
            works.append(
                _prepare_work(
                    episode,
                    fingerprint=fingerprint,
                    paths=paths,
                    args=args,
                )
            )
        except Exception as exc:  # noqa: BLE001
            if not args.continue_on_error:
                raise
            quarantined = _quarantine_rollout_caches(
                output_dir=args.output_dir,
                quarantine_dir=args.quarantine_dir,
                episode=episode,
            )
            issue = record_isolation_issue(
                rejected_episodes,
                path=episode.path,
                stage="cache_validation",
                exc=exc,
                source_episode=episode.path.name,
            )
            issue["quarantined_cache"] = quarantined
            preflight_results.append(issue)
    total_pending = sum(len(work.pending_frames) for work in works)
    print(f"Rollout fingerprint: {fingerprint}")
    print(f"Selected rollouts: {len(works)}")
    print(f"Pending target frames: {total_pending}")

    started = time.perf_counter()
    results: list[dict[str, Any]] = list(preflight_results)
    health = None
    shutdown = None
    fatal_error = None
    worker_group = None
    if args.dry_run or total_pending == 0:
        results.extend(
            {
                "source_episode": work.episode.path.name,
                "status": "dry-run" if args.dry_run else "target-complete",
                "pending_frames": work.pending_frames.tolist(),
                "completed_before": work.completed_before,
                "target_frames": work.target_frames,
            }
            for work in works
        )
    else:
        _reset_cluster_singleton()
        try:
            if args.direct_subprocess:
                visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
                if not visible_devices:
                    raise RuntimeError(
                        "--direct-subprocess requires CUDA_VISIBLE_DEVICES"
                    )
                worker_group = CosmosValueSubprocessClient(
                    _worker_cfg(args)["cosmos_value"]
                )
                health = worker_group.initialize()
            else:
                from omegaconf import OmegaConf

                cluster = Cluster(cluster_cfg=OmegaConf.create(_cluster_cfg()))
                placement = PackedPlacementStrategy(
                    args.gpu_rank,
                    args.gpu_rank,
                    node_group="cosmos_value",
                )
                worker_group = CosmosValueWorker.create_group(
                    OmegaConf.create(_worker_cfg(args))
                ).launch(
                    cluster=cluster,
                    placement_strategy=placement,
                    name=f"CosmosRolloutCacheWorkerShard{args.shard_index}",
                    isolate_gpu=True,
                    catch_system_failure=False,
                )
                health = worker_group.initialize().wait()[0]
            for work in works:
                try:
                    results.append(
                        _generate_rollout(
                            work,
                            worker_group=worker_group,
                            fingerprint=fingerprint,
                            args=args,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    if not args.continue_on_error:
                        results.append(
                            {
                                "source_episode": work.episode.path.name,
                                "status": "error",
                                "error": repr(exc),
                            }
                        )
                        fatal_error = exc
                        break
                    quarantined = _quarantine_rollout_caches(
                        output_dir=args.output_dir,
                        quarantine_dir=args.quarantine_dir,
                        episode=work.episode,
                    )
                    issue = record_isolation_issue(
                        rejected_episodes,
                        path=work.episode.path,
                        stage="rollout_generation",
                        exc=exc,
                        source_episode=work.episode.path.name,
                    )
                    issue["quarantined_cache"] = quarantined
                    results.append(issue)
        finally:
            if worker_group is not None:
                try:
                    if args.direct_subprocess:
                        shutdown = worker_group.close()
                    else:
                        shutdown = worker_group.shutdown().wait()[0]
                finally:
                    if not args.direct_subprocess:
                        worker_group._close()
            _reset_cluster_singleton()

    manifest_path = args.manifest
    if manifest_path is None:
        manifest_path = args.output_dir / (
            f"manifest-shard-{args.shard_index:05d}-of-{args.num_shards:05d}.json"
        )
    payload = {
        "schema_version": COSMOS_ROLLOUT_CACHE_SCHEMA_VERSION,
        "status": manifest_status(
            fatal=fatal_error is not None,
            issue_count=len(rejected_episodes),
        ),
        "dataset": str(args.dataset),
        "dataset_fingerprint": fingerprint,
        "arguments": {
            name: (
                [str(item) for item in value]
                if isinstance(value, list)
                else str(value)
                if isinstance(value, Path)
                else value
            )
            for name, value in vars(args).items()
        },
        "episodes": [episode.to_dict() for episode in episodes],
        "rejected_episodes": rejected_episodes,
        "quarantine_dir": str(args.quarantine_dir),
        "pending_target_frames": total_pending,
        "worker_launched": health is not None,
        "worker": health,
        "shutdown": shutdown,
        "results": results,
        "wall_seconds": time.perf_counter() - started,
    }
    _atomic_write_json(manifest_path, payload)
    print(json.dumps(payload, indent=2))
    print(f"Manifest: {manifest_path}")
    if fatal_error is not None:
        raise RuntimeError(
            f"Rollout cache generation failed: {fatal_error}"
        ) from fatal_error


if __name__ == "__main__":
    main()
