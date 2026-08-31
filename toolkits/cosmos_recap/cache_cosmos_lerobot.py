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

"""Generate resumable Cosmos value/visual caches from LeRobot v3 through RLinf."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from rlinf.data.cosmos_recap import (  # noqa: E402
    COSMOS_CACHE_SCHEMA_VERSION,
    CosmosValuePaths,
    LeRobotV3Episode,
    PackedLeRobotV3FrameReader,
    commit_cosmos_cache_batch,
    cosmos_cache_path,
    cosmos_proprio_from_openpi_state,
    lerobot_v3_fingerprint,
    read_lerobot_v3_episodes,
    read_openpi_episode_states,
    select_pending_cache_frames,
    stable_sample_seed,
    validate_cosmos_cache,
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


@dataclass(frozen=True)
class EpisodeWork:
    """One selected episode and the frames still needed for this invocation."""

    episode: LeRobotV3Episode
    partial_path: Path
    final_path: Path
    pending_frames: np.ndarray
    completed_before: int
    target_frames: int


def parse_args() -> argparse.Namespace:
    """Parse cache generation arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/LIBERO_LeRobot_v3/libero_10"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/derived/cosmos_recap/cosmos_cache_v1"),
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
    parser.add_argument("--episode-index", type=int, action="append")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument(
        "--max-frames-per-episode",
        type=int,
        default=0,
        help="Target total prefix frames; 0 means the complete episode.",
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
        "--reverse-openpi-horizontal-flip",
        action="store_true",
        help=(
            "Reverse OpenPI's horizontal image flip before Cosmos inference, "
            "matching the online RECAP observation contract."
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
        help="Directory for invalid cache artifacts; defaults to <output-dir>/_quarantine.",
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
    if args.episode_index and min(args.episode_index) < 0:
        parser.error("--episode-index must be non-negative")
    return args


def _import_h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - explicit runtime dependency
        raise ImportError("h5py is required for Cosmos cache generation") from exc
    return h5py


def _quarantine_episode_caches(
    *,
    output_dir: Path,
    quarantine_dir: Path,
    episode: LeRobotV3Episode,
) -> list[str]:
    """Move invalid final/partial caches out of the normal cache namespace."""

    paths = (
        cosmos_cache_path(
            output_dir,
            episode.suite,
            episode.episode_index,
        ),
        cosmos_cache_path(
            output_dir,
            episode.suite,
            episode.episode_index,
            partial=True,
        ),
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


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _reset_cluster_singleton() -> None:
    """Disconnect a standalone cache job's local Ray/Cluster state."""

    import ray

    if ray.is_initialized():
        ray.shutdown()
    if hasattr(Cluster, "_instance"):
        instance = getattr(Cluster, "_instance")
        if instance is not None:
            instance._has_initialized = False
        delattr(Cluster, "_instance")
    Cluster.NAMESPACE = Cluster.SYS_NAME


def _select_episodes(
    episodes: list[LeRobotV3Episode],
    args: argparse.Namespace,
) -> list[LeRobotV3Episode]:
    if args.episode_index:
        by_index = {episode.episode_index: episode for episode in episodes}
        missing = sorted(set(args.episode_index) - set(by_index))
        if missing:
            raise ValueError(f"Unknown episode indices: {missing}")
        requested = set(args.episode_index)
        episodes = [episode for episode in episodes if episode.episode_index in requested]
    episodes = [
        episode
        for episode in episodes
        if episode.episode_index % args.num_shards == args.shard_index
    ]
    if args.max_episodes:
        episodes = episodes[: args.max_episodes]
    if not episodes:
        raise ValueError("No LeRobot episodes matched the requested selection")
    return episodes


def _generation_attrs(
    *,
    dataset: Path,
    fingerprint: str,
    episode: LeRobotV3Episode,
    paths: CosmosValuePaths,
    args: argparse.Namespace,
) -> dict[str, Any]:
    return {
        "schema_version": COSMOS_CACHE_SCHEMA_VERSION,
        "dataset_fingerprint": fingerprint,
        "dataset_path": str(dataset),
        "suite": episode.suite,
        "episode_index": episode.episode_index,
        "task_id": episode.task_id,
        "task_description": episode.task_description,
        "num_frames": episode.length,
        "generation_mode": "joint",
        "chunk_size": 16,
        "base_seed": args.seed,
        "num_denoising_steps": args.num_denoising_steps,
        "cosmos_policy_checkpoint": str(paths.policy_checkpoint),
        "cosmos_tokenizer_checkpoint": str(paths.tokenizer_checkpoint),
        "value_normalization": "clip((raw_value + 1) / 2, 0, 1)",
        "action_usage": "Cosmos-internal action discarded",
        "reverse_openpi_horizontal_flip": args.reverse_openpi_horizontal_flip,
    }


def _prepare_cosmos_image_batch(
    images: np.ndarray,
    *,
    reverse_openpi_horizontal_flip: bool,
) -> np.ndarray:
    """Prepare a BHWC image batch for the Cosmos observation contract."""

    if images.ndim != 4:
        raise ValueError(f"Expected a BHWC image batch, got shape {images.shape}")
    if reverse_openpi_horizontal_flip:
        images = images[:, :, ::-1, :]
    return np.ascontiguousarray(images)


def _initialize_partial_cache(
    path: Path,
    *,
    attrs: dict[str, Any],
    compression: str,
) -> None:
    h5py = _import_h5py()
    path.parent.mkdir(parents=True, exist_ok=True)
    selected_compression = None if compression == "none" else compression
    num_frames = int(attrs["num_frames"])
    with h5py.File(path, "x") as cache:
        for key, value in attrs.items():
            cache.attrs[key] = value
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
        cache.create_dataset(
            "episode_index",
            data=np.full(num_frames, attrs["episode_index"], dtype=np.int32),
        )
        cache.create_dataset(
            "frame_index",
            data=np.arange(num_frames, dtype=np.int32),
        )
        cache.create_dataset(
            "completed",
            shape=(num_frames,),
            dtype=np.bool_,
            fillvalue=False,
        )
        cache.flush()


def _require_generation_attrs(cache: Any, expected: dict[str, Any]) -> None:
    for key, value in expected.items():
        actual = cache.attrs.get(key)
        if actual != value:
            raise ValueError(
                f"Cosmos cache generation mismatch: {key}={actual!r}, "
                f"expected {value!r}: {cache.filename}"
            )
    if "raw_value" not in cache or cache["raw_value"].shape != (
        int(expected["num_frames"]),
    ):
        raise ValueError(f"Cosmos cache raw_value field is invalid: {cache.filename}")


def _prepare_episode_work(
    *,
    dataset: Path,
    fingerprint: str,
    episode: LeRobotV3Episode,
    paths: CosmosValuePaths,
    args: argparse.Namespace,
) -> EpisodeWork:
    h5py = _import_h5py()
    partial_path = cosmos_cache_path(
        args.output_dir,
        episode.suite,
        episode.episode_index,
        partial=True,
    )
    final_path = cosmos_cache_path(
        args.output_dir,
        episode.suite,
        episode.episode_index,
    )
    attrs = _generation_attrs(
        dataset=dataset,
        fingerprint=fingerprint,
        episode=episode,
        paths=paths,
        args=args,
    )
    if args.overwrite and not args.dry_run:
        final_path.unlink(missing_ok=True)
        partial_path.unlink(missing_ok=True)
    target_frames = (
        episode.length
        if args.max_frames_per_episode == 0
        else min(args.max_frames_per_episode, episode.length)
    )

    if final_path.is_file():
        validate_cosmos_cache(
            final_path,
            dataset_fingerprint=fingerprint,
            suite=episode.suite,
            episode_index=episode.episode_index,
            num_frames=episode.length,
        )
        with h5py.File(final_path, "r") as cache:
            _require_generation_attrs(cache, attrs)
        return EpisodeWork(
            episode,
            partial_path,
            final_path,
            np.empty(0, dtype=np.int64),
            episode.length,
            target_frames,
        )

    if not partial_path.is_file():
        if args.dry_run:
            completed = np.zeros(episode.length, dtype=np.bool_)
        else:
            _initialize_partial_cache(
                partial_path,
                attrs=attrs,
                compression=args.compression,
            )
            completed = np.zeros(episode.length, dtype=np.bool_)
    else:
        validate_cosmos_cache(
            partial_path,
            dataset_fingerprint=fingerprint,
            suite=episode.suite,
            episode_index=episode.episode_index,
            num_frames=episode.length,
            require_complete=False,
        )
        with h5py.File(partial_path, "r") as cache:
            _require_generation_attrs(cache, attrs)
            completed = np.asarray(cache["completed"], dtype=np.bool_)

    if completed.all() and not args.dry_run:
        os.replace(partial_path, final_path)
        validate_cosmos_cache(
            final_path,
            dataset_fingerprint=fingerprint,
            suite=episode.suite,
            episode_index=episode.episode_index,
            num_frames=episode.length,
        )
        return EpisodeWork(
            episode,
            partial_path,
            final_path,
            np.empty(0, dtype=np.int64),
            episode.length,
            target_frames,
        )

    pending = select_pending_cache_frames(
        completed,
        max_frames=args.max_frames_per_episode,
    )
    return EpisodeWork(
        episode,
        partial_path,
        final_path,
        pending,
        int(completed.sum()),
        target_frames,
    )


def _cluster_cfg() -> dict[str, Any]:
    return {
        "num_nodes": 1,
        "component_placement": {},
        "node_groups": [
            {
                "label": "cosmos_value",
                "node_ranks": "0",
                "env_configs": [
                    {
                        "node_ranks": "0",
                        "env_vars": [
                            {"PYTHONPATH": str(REPO_ROOT)},
                            {"HF_HUB_OFFLINE": "1"},
                            {"TRANSFORMERS_OFFLINE": "1"},
                            {"HF_DATASETS_OFFLINE": "1"},
                            {"DETERMINISTIC": "true"},
                        ],
                    }
                ],
            }
        ],
    }


def _worker_cfg(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "cosmos_value": {
            "policy_dir": str(args.policy_dir),
            "base_model_dir": str(args.base_model_dir),
            "python_interpreter_path": str(args.cosmos_python),
            "num_denoising_steps": args.num_denoising_steps,
            "deterministic_tokenizer": True,
            "startup_timeout_seconds": 180,
            "request_timeout_seconds": 300,
        }
    }


def _generate_episode(
    work: EpisodeWork,
    *,
    worker_group,
    reader: PackedLeRobotV3FrameReader,
    fingerprint: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    h5py = _import_h5py()
    episode = work.episode
    if len(work.pending_frames) == 0:
        path = work.final_path if work.final_path.is_file() else work.partial_path
        return {
            "episode_index": episode.episode_index,
            "status": "complete" if work.final_path.is_file() else "target-complete",
            "generated_frames": 0,
            "completed_before": work.completed_before,
            "completed_after": work.completed_before,
            "target_frames": work.target_frames,
            "cache": str(path),
        }

    states = read_openpi_episode_states(episode)
    generated = 0
    started = time.perf_counter()
    with h5py.File(work.partial_path, "r+") as cache:
        for offset in range(0, len(work.pending_frames), args.batch_size):
            indices = work.pending_frames[offset : offset + args.batch_size]
            primary_images = np.stack(
                [reader.read(episode, int(index), "primary") for index in indices]
            )
            wrist_images = np.stack(
                [reader.read(episode, int(index), "wrist") for index in indices]
            )
            primary_images = _prepare_cosmos_image_batch(
                primary_images,
                reverse_openpi_horizontal_flip=(
                    args.reverse_openpi_horizontal_flip
                ),
            )
            wrist_images = _prepare_cosmos_image_batch(
                wrist_images,
                reverse_openpi_horizontal_flip=(
                    args.reverse_openpi_horizontal_flip
                ),
            )
            proprios = np.stack(
                [
                    cosmos_proprio_from_openpi_state(states[int(index)])
                    for index in indices
                ]
            )
            identity = (
                f"{fingerprint}:{episode.suite}:"
                f"episode-{episode.episode_index:06d}"
            )
            seeds = np.asarray(
                [stable_sample_seed(args.seed, identity, int(index)) for index in indices],
                dtype=np.int64,
            )
            response = worker_group.predict_batch(
                primary_images=primary_images,
                wrist_images=wrist_images,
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
                f"episode={episode.episode_index} frames="
                f"{indices[0]}..{indices[-1]} target={work.target_frames} "
                f"values={response['values'].tolist()}",
                flush=True,
            )
        completed = np.asarray(cache["completed"], dtype=np.bool_)

    complete = bool(completed.all())
    if complete:
        os.replace(work.partial_path, work.final_path)
    cache_path = work.final_path if complete else work.partial_path
    validation = validate_cosmos_cache(
        cache_path,
        dataset_fingerprint=fingerprint,
        suite=episode.suite,
        episode_index=episode.episode_index,
        num_frames=episode.length,
        require_complete=complete,
    )
    return {
        "episode_index": episode.episode_index,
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
    """Inspect resumable work, launch one value Worker, and write caches."""

    args = parse_args()
    dataset = args.dataset.expanduser().resolve()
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
    fingerprint = lerobot_v3_fingerprint(dataset)
    rejected_episodes: list[dict[str, Any]] = []
    episodes = _select_episodes(
        read_lerobot_v3_episodes(
            dataset,
            continue_on_error=args.continue_on_error,
            rejected_episodes=rejected_episodes,
        ),
        args,
    )
    works: list[EpisodeWork] = []
    preflight_results: list[dict[str, Any]] = []
    for episode in episodes:
        try:
            works.append(
                _prepare_episode_work(
                    dataset=dataset,
                    fingerprint=fingerprint,
                    episode=episode,
                    paths=paths,
                    args=args,
                )
            )
        except Exception as exc:  # noqa: BLE001
            if not args.continue_on_error:
                raise
            quarantined = _quarantine_episode_caches(
                output_dir=args.output_dir,
                quarantine_dir=args.quarantine_dir,
                episode=episode,
            )
            issue = record_isolation_issue(
                rejected_episodes,
                path=episode.data_path,
                stage="cache_validation",
                exc=exc,
                suite=episode.suite,
                episode_index=episode.episode_index,
            )
            issue["quarantined_cache"] = quarantined
            preflight_results.append(issue)
    total_pending = sum(len(work.pending_frames) for work in works)
    print(f"Dataset fingerprint: {fingerprint}")
    print(f"Selected episodes: {len(works)}")
    print(f"Pending target frames: {total_pending}")

    results: list[dict[str, Any]] = list(preflight_results)
    health = None
    shutdown = None
    fatal_error = None
    worker_group = None
    started = time.perf_counter()
    if args.dry_run or total_pending == 0:
        results.extend(
            {
                "episode_index": work.episode.episode_index,
                "status": "dry-run" if args.dry_run else "target-complete",
                "pending_frames": work.pending_frames.tolist(),
                "completed_before": work.completed_before,
                "target_frames": work.target_frames,
            }
            for work in works
        )
    else:
        from omegaconf import OmegaConf

        _reset_cluster_singleton()
        reader = PackedLeRobotV3FrameReader(dataset)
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
                    name=f"CosmosCacheWorkerShard{args.shard_index}",
                    isolate_gpu=True,
                    catch_system_failure=False,
                )
                health = worker_group.initialize().wait()[0]
            for work in works:
                try:
                    results.append(
                        _generate_episode(
                            work,
                            worker_group=worker_group,
                            reader=reader,
                            fingerprint=fingerprint,
                            args=args,
                        )
                    )
                except Exception as exc:  # noqa: BLE001
                    if not args.continue_on_error:
                        results.append(
                            {
                                "episode_index": work.episode.episode_index,
                                "status": "error",
                                "error": repr(exc),
                            }
                        )
                        fatal_error = exc
                        break
                    if hasattr(reader, "invalidate"):
                        reader.invalidate(work.episode.primary_video_path)
                        reader.invalidate(work.episode.wrist_video_path)
                    quarantined = _quarantine_episode_caches(
                        output_dir=args.output_dir,
                        quarantine_dir=args.quarantine_dir,
                        episode=work.episode,
                    )
                    issue = record_isolation_issue(
                        rejected_episodes,
                        path=work.episode.data_path,
                        stage="episode_generation",
                        exc=exc,
                        episode_index=work.episode.episode_index,
                    )
                    issue["quarantined_cache"] = quarantined
                    results.append(issue)
        finally:
            reader.close()
            if worker_group is not None:
                if args.direct_subprocess:
                    shutdown = worker_group.close(graceful=True)
                else:
                    try:
                        shutdown = worker_group.shutdown().wait()[0]
                    finally:
                        worker_group._close()
            if not args.direct_subprocess:
                _reset_cluster_singleton()

    manifest_path = args.manifest
    if manifest_path is None:
        manifest_path = args.output_dir / (
            f"manifest-shard-{args.shard_index:05d}-of-"
            f"{args.num_shards:05d}.json"
        )
    payload = {
        "schema_version": COSMOS_CACHE_SCHEMA_VERSION,
        "status": manifest_status(
            fatal=fatal_error is not None,
            issue_count=len(rejected_episodes),
        ),
        "dataset": str(dataset),
        "dataset_fingerprint": fingerprint,
        "arguments": {
            key: (
                [str(item) for item in value]
                if isinstance(value, list)
                else str(value)
                if isinstance(value, Path)
                else value
            )
            for key, value in vars(args).items()
        },
        "selected_episodes": [episode.to_dict() for episode in episodes],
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
        raise RuntimeError(f"Cosmos cache generation failed: {fatal_error}") from fatal_error


if __name__ == "__main__":
    main()
