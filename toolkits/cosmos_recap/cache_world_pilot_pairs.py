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

"""Build a Cosmos World Pilot paired latent/action cache.

This command owns the dataset identity checks. The actual Cosmos RPC is kept in
``rlinf.data.cosmos_recap.world_pilot_cache`` so the same implementation can be
used by tests and by an online cache builder. A non-dry invocation writes only
the paired future-latent/anticipated-action schema; scalar Cosmos value is not
decoded, cached, transported, or consumed. With ``--num-gpus N``, N isolated
Cosmos workers are spawned with disjoint, frame-balanced episode shards.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
from typing import Any, Sequence

from rlinf.data.cosmos_recap.contracts import (
    libero10_benchmark_task_id,
    normalize_task_description,
    read_lerobot_v3_episodes,
)

TASK_DESCRIPTION = "put both the alphabet soup and the cream cheese box in the basket"
DATASET_TASK_INDEX = 9
BENCHMARK_TASK_ID = 7
EXPECTED_FRAME_COUNT = 11_494
EXPECTED_EPISODE_IDS = (
    7,
    9,
    25,
    29,
    30,
    41,
    63,
    74,
    82,
    83,
    96,
    98,
    124,
    135,
    148,
    160,
    161,
    163,
    171,
    174,
    188,
    195,
    196,
    205,
    208,
    221,
    222,
    223,
    237,
    246,
    250,
    256,
    265,
    266,
    275,
    281,
    286,
    289,
    293,
    297,
    318,
    331,
    373,
)
LIBERO10_TASK_IDS = tuple(range(10))
LIBERO10_EXPECTED_EPISODE_COUNT = 379
LIBERO10_EXPECTED_FRAME_COUNT = 101_469
LIBERO_CACHE_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)
LIBERO_EXPECTED_EPISODE_COUNT = 1_693
LIBERO_EXPECTED_FRAME_COUNT = 273_465


def _select_all_libero(
    dataset_dir: Path,
) -> tuple[list[Any], dict[str, object]]:
    """Select spatial/object/goal/10 while explicitly excluding LIBERO-90."""

    selected: list[Any] = []
    suite_stats: list[dict[str, object]] = []
    task_entries: dict[tuple[str, int], dict[str, object]] = {}
    for suite in LIBERO_CACHE_SUITES:
        suite_dir = dataset_dir / suite
        episodes = read_lerobot_v3_episodes(suite_dir)
        selected.extend(episodes)
        suite_stats.append(
            {
                "suite": suite,
                "episode_count": len(episodes),
                "frame_count": sum(int(episode.length) for episode in episodes),
                "task_count": len({int(episode.task_id) for episode in episodes}),
            }
        )
        for episode in episodes:
            key = (suite, int(episode.task_id))
            entry = task_entries.setdefault(
                key,
                {
                    "suite": suite,
                    "dataset_task_index": int(episode.task_id),
                    "task_description": episode.task_description,
                    "episode_ids": [],
                    "episode_count": 0,
                    "frame_count": 0,
                },
            )
            entry["episode_ids"].append(int(episode.episode_index))
            entry["episode_count"] += 1
            entry["frame_count"] += int(episode.length)

    selected.sort(key=lambda episode: (episode.suite, episode.episode_index))
    episode_count = len(selected)
    frame_count = sum(int(episode.length) for episode in selected)
    if episode_count != LIBERO_EXPECTED_EPISODE_COUNT:
        raise ValueError(
            "LIBERO suites episode count is "
            f"{episode_count}; expected {LIBERO_EXPECTED_EPISODE_COUNT}"
        )
    if frame_count != LIBERO_EXPECTED_FRAME_COUNT:
        raise ValueError(
            "LIBERO suites frame count is "
            f"{frame_count}; expected {LIBERO_EXPECTED_FRAME_COUNT}"
        )
    tasks = []
    for entry in sorted(
        task_entries.values(),
        key=lambda item: (str(item["suite"]), int(item["dataset_task_index"])),
    ):
        suite = str(entry["suite"])
        task_id = int(entry["dataset_task_index"])
        benchmark_id = (
            libero10_benchmark_task_id(str(entry["task_description"]))
            if suite == "libero_10"
            else task_id
        )
        tasks.append(
            {
                **entry,
                "benchmark_task_id": benchmark_id,
            }
        )
    return selected, {
        "selection": "all_libero_excluding_libero90",
        "suites": list(LIBERO_CACHE_SUITES),
        "excluded_suites": ["libero_90"],
        "suite_stats": suite_stats,
        "task_count": len(tasks),
        "tasks": tasks,
        "episode_count": episode_count,
        "frame_count": frame_count,
        "dataset_dir": str(dataset_dir),
        "pair_schema": "rlinf.cosmos-world-pilot-libero.v1",
        "cosmos_denoising_steps": 5,
        "cosmos_action_horizon": 16,
        "cosmos_action_frequency_hz": 20,
        "value": "disabled: not decoded, cached, transported, or consumed",
    }


def _select_target(
    dataset_dir: Path, *, all_tasks: bool = False, all_libero: bool = False
) -> tuple[list[Any], dict[str, object]]:
    if all_tasks and all_libero:
        raise ValueError("--all-tasks and --all-libero are mutually exclusive")
    if all_libero:
        return _select_all_libero(dataset_dir)
    episodes = read_lerobot_v3_episodes(dataset_dir)
    if all_tasks:
        selected = sorted(episodes, key=lambda episode: episode.episode_index)
        task_ids = {int(episode.task_id) for episode in selected}
        frame_count = sum(episode.length for episode in selected)
        if len(selected) != LIBERO10_EXPECTED_EPISODE_COUNT:
            raise ValueError(
                "LIBERO-10 episode count is "
                f"{len(selected)}; expected {LIBERO10_EXPECTED_EPISODE_COUNT}"
            )
        if frame_count != LIBERO10_EXPECTED_FRAME_COUNT:
            raise ValueError(
                "LIBERO-10 frame count is "
                f"{frame_count}; expected {LIBERO10_EXPECTED_FRAME_COUNT}"
            )
        if task_ids != set(LIBERO10_TASK_IDS):
            raise ValueError(
                f"LIBERO-10 dataset task ids are {sorted(task_ids)}; "
                f"expected {list(LIBERO10_TASK_IDS)}"
            )
        by_task: dict[int, dict[str, object]] = {}
        for episode in selected:
            task = by_task.setdefault(
                int(episode.task_id),
                {
                    "task_id": int(episode.task_id),
                    "benchmark_task_id": libero10_benchmark_task_id(
                        episode.task_description
                    ),
                    "task_description": episode.task_description,
                    "episode_ids": [],
                    "episode_count": 0,
                    "frame_count": 0,
                },
            )
            task["episode_ids"].append(int(episode.episode_index))
            task["episode_count"] += 1
            task["frame_count"] += int(episode.length)
        manifest = {
            "selection": "all_libero_10_tasks",
            "benchmark_task_ids": list(LIBERO10_TASK_IDS),
            "dataset_task_indices": list(LIBERO10_TASK_IDS),
            "task_id_mapping": [
                {
                    "benchmark_task_id": int(task["benchmark_task_id"]),
                    "dataset_task_index": int(task["task_id"]),
                    "task_description": task["task_description"],
                }
                for task in sorted(
                    by_task.values(), key=lambda item: int(item["benchmark_task_id"])
                )
            ],
            "task_count": len(by_task),
            "tasks": [by_task[index] for index in LIBERO10_TASK_IDS],
            "episode_count": len(selected),
            "frame_count": frame_count,
            "dataset_dir": str(dataset_dir),
            "pair_schema": "rlinf.cosmos-world-pilot-libero.v1",
            "cosmos_denoising_steps": 5,
            "cosmos_action_horizon": 16,
            "cosmos_action_frequency_hz": 20,
            "value": "disabled: not decoded, cached, transported, or consumed",
        }
        return selected, manifest

    target = normalize_task_description(TASK_DESCRIPTION)
    selected = [
        episode
        for episode in episodes
        if normalize_task_description(episode.task_description) == target
    ]
    selected_ids = tuple(sorted(episode.episode_index for episode in selected))
    if selected_ids != EXPECTED_EPISODE_IDS:
        raise ValueError(
            "Task-text selection does not match the locked task-7 episode list: "
            f"{selected_ids!r} != {EXPECTED_EPISODE_IDS!r}"
        )
    frame_count = sum(episode.length for episode in selected)
    if frame_count != EXPECTED_FRAME_COUNT:
        raise ValueError(
            f"Task-7 selected frame count is {frame_count}; expected {EXPECTED_FRAME_COUNT}"
        )
    task_ids = {int(episode.task_id) for episode in selected}
    if task_ids != {DATASET_TASK_INDEX}:
        raise ValueError(
            f"Task description maps to dataset task_index={task_ids}; "
            f"expected {{{DATASET_TASK_INDEX}}}."
        )
    manifest = {
        "selection": "task_7_text_match",
        "benchmark_task_id": BENCHMARK_TASK_ID,
        "dataset_task_index": DATASET_TASK_INDEX,
        "task_description": TASK_DESCRIPTION,
        "episode_ids": list(selected_ids),
        "episode_count": len(selected),
        "frame_count": frame_count,
        "dataset_dir": str(dataset_dir),
        "pair_schema": "rlinf.cosmos-world-pilot-libero.v1",
        "cosmos_denoising_steps": 5,
        "cosmos_action_horizon": 16,
        "cosmos_action_frequency_hz": 20,
        "value": "disabled: not decoded, cached, transported, or consumed",
    }
    return selected, manifest


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("/private/data/datasets/LIBERO_LeRobot_v3/libero_10"),
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--base-seed", type=int, default=42)
    parser.add_argument("--cosmos-checkpoint", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-denoising-steps", type=int, default=5)
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=int(os.environ.get("RLINF_WORLD_PILOT_CACHE_GPUS", "1")),
        help=(
            "Number of independent Cosmos workers/GPUs. Each worker loads one "
            "frozen Cosmos model and processes a disjoint episode shard."
        ),
    )
    parser.add_argument(
        "--gpu-ids",
        default=os.environ.get("RLINF_WORLD_PILOT_CACHE_GPU_IDS"),
        help=(
            "Optional comma-separated CUDA device ids. If omitted, use the "
            "first --num-gpus ids from CUDA_VISIBLE_DEVICES or 0..N-1."
        ),
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--all-tasks",
        action="store_true",
        help="Select all ten LIBERO-10 tasks and derive prompt/id per episode.",
    )
    selection.add_argument(
        "--all-libero",
        action="store_true",
        help=(
            "Select libero_spatial, libero_object, libero_goal, and libero_10; "
            "libero_90 is explicitly excluded."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _split_gpu_ids(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated CUDA device list without changing its ids."""

    gpu_ids = tuple(item.strip() for item in raw.split(",") if item.strip())
    if not gpu_ids:
        raise ValueError("GPU id list must contain at least one device")
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"GPU id list contains duplicates: {gpu_ids!r}")
    return gpu_ids


def _resolve_gpu_ids(num_gpus: int, gpu_ids: str | None) -> tuple[str, ...]:
    """Resolve the physical/logical ids assigned to cache workers.

    ``CUDA_VISIBLE_DEVICES`` is treated as the allocation supplied by the
    launcher. A worker receives exactly one entry from that allocation, so the
    isolated Cosmos subprocess sees its assigned GPU as logical device zero.
    """

    if num_gpus < 1:
        raise ValueError(f"--num-gpus must be positive, got {num_gpus}")
    if gpu_ids is not None:
        return _split_gpu_ids(gpu_ids)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        allocated = _split_gpu_ids(visible)
        if num_gpus > len(allocated):
            raise ValueError(
                f"Requested {num_gpus} cache GPUs, but CUDA_VISIBLE_DEVICES "
                f"only allocates {len(allocated)}: {allocated!r}"
            )
        return allocated[:num_gpus]
    return tuple(str(index) for index in range(num_gpus))


def _partition_episodes_by_frames(
    episodes: Sequence[Any], num_shards: int
) -> tuple[tuple[Any, ...], ...]:
    """Partition episodes deterministically while balancing decoded frames."""

    if num_shards < 1:
        raise ValueError("num_shards must be positive")
    if not episodes:
        raise ValueError("Cannot partition an empty episode list")
    shard_count = min(int(num_shards), len(episodes))
    shards: list[list[Any]] = [[] for _ in range(shard_count)]
    frame_loads = [0] * shard_count
    # Largest-first greedy assignment keeps Cosmos startup workers similarly
    # busy without changing the stable per-frame sample seeds.
    ordered = sorted(
        episodes,
        key=lambda episode: (-int(episode.length), int(episode.episode_index)),
    )
    for episode in ordered:
        worker_index = min(
            range(shard_count), key=lambda index: (frame_loads[index], index)
        )
        shards[worker_index].append(episode)
        frame_loads[worker_index] += int(episode.length)
    return tuple(
        tuple(sorted(shard, key=lambda episode: int(episode.episode_index)))
        for shard in shards
    )


def _build_cache_worker(
    worker_index: int,
    gpu_id: str,
    dataset_dir: str,
    cache_dir: str,
    episodes: tuple[Any, ...],
    task_description: str | None,
    benchmark_task_id: int | None,
    dataset_task_index: int | None,
    base_seed: int,
    cosmos_checkpoint: str | None,
    batch_size: int,
    num_denoising_steps: int,
) -> dict[str, Any]:
    """Run one isolated Cosmos cache worker on exactly one GPU."""

    # This must happen before importing the Cosmos adapter. The adapter and its
    # subprocess both use logical CUDA device zero after this one-device mask.
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ["RLINF_WORLD_PILOT_CACHE_WORKER"] = str(worker_index)

    from rlinf.data.cosmos_recap.world_pilot_cache import (
        build_world_pilot_paired_cache,
    )

    return build_world_pilot_paired_cache(
        dataset_dir=Path(dataset_dir),
        cache_dir=Path(cache_dir),
        episodes=episodes,
        task_description=task_description,
        benchmark_task_id=benchmark_task_id,
        dataset_task_index=dataset_task_index,
        base_seed=base_seed,
        cosmos_checkpoint=(
            Path(cosmos_checkpoint) if cosmos_checkpoint is not None else None
        ),
        batch_size=batch_size,
        num_denoising_steps=num_denoising_steps,
    )


def _run_cache_workers(
    *,
    gpu_ids: tuple[str, ...],
    dataset_dir: Path,
    cache_dir: Path,
    episodes: Sequence[Any],
    task_description: str | None,
    benchmark_task_id: int | None,
    dataset_task_index: int | None,
    base_seed: int,
    cosmos_checkpoint: Path | None,
    batch_size: int,
    num_denoising_steps: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run disjoint episode shards and return worker results and assignments."""

    shards = _partition_episodes_by_frames(episodes, len(gpu_ids))
    assignments = []
    worker_args = []
    for worker_index, (gpu_id, shard) in enumerate(zip(gpu_ids, shards)):
        assignment = {
            "worker_index": worker_index,
            "gpu_id": str(gpu_id),
            "episode_count": len(shard),
            "frame_count": sum(int(episode.length) for episode in shard),
            "episode_ids": [int(episode.episode_index) for episode in shard],
            "episode_keys": [
                f"{episode.suite}/episode-{int(episode.episode_index):06d}"
                for episode in shard
            ],
        }
        assignments.append(assignment)
        print(
            "[cache] worker {worker} -> CUDA_VISIBLE_DEVICES={gpu}: "
            "{episodes} episodes, {frames} frames".format(
                worker=worker_index,
                gpu=gpu_id,
                episodes=assignment["episode_count"],
                frames=assignment["frame_count"],
            ),
            flush=True,
        )
        worker_args.append(
            (
                worker_index,
                str(gpu_id),
                str(dataset_dir),
                str(cache_dir),
                tuple(shard),
                task_description,
                benchmark_task_id,
                dataset_task_index,
                base_seed,
                str(cosmos_checkpoint) if cosmos_checkpoint is not None else None,
                batch_size,
                num_denoising_steps,
            )
        )

    # ``spawn`` is required: forking after CUDA/Torch initialization can leave
    # each Cosmos worker with a corrupted CUDA context. Every worker owns a
    # separate Unix-socket Cosmos subprocess and disjoint HDF5 episode files.
    context = mp.get_context("spawn")
    if len(worker_args) == 1:
        results = [_build_cache_worker(*worker_args[0])]
    else:
        with context.Pool(processes=len(worker_args)) as pool:
            results = pool.starmap(_build_cache_worker, worker_args)
    return results, assignments


def main() -> None:
    args = _parse_args()
    dataset_dir = args.dataset_dir.expanduser().resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"LeRobot dataset does not exist: {dataset_dir}")
    selected, manifest = _select_target(
        dataset_dir,
        all_tasks=bool(args.all_tasks),
        all_libero=bool(args.all_libero),
    )
    cache_dir = (
        args.cache_dir.expanduser().resolve()
        if args.cache_dir is not None
        else (
            Path("datasets/derived/world_pilot/paired_cache_v1/libero_all")
            if args.all_libero
            else (
                Path("datasets/derived/world_pilot/paired_cache_v1/libero_10_all")
                if args.all_tasks
                else Path(
                    "datasets/derived/world_pilot/paired_cache_v1/libero_10_task9"
                )
            )
        )
        .expanduser()
        .resolve()
    )
    manifest.update(
        {
            "cache_dir": str(cache_dir),
            "base_seed": int(args.base_seed),
            "batch_size": int(args.batch_size),
            "cosmos_denoising_steps": int(args.num_denoising_steps),
            "cosmos_checkpoint": (
                str(args.cosmos_checkpoint.expanduser().resolve())
                if args.cosmos_checkpoint is not None
                else None
            ),
        }
    )
    gpu_ids = _resolve_gpu_ids(int(args.num_gpus), args.gpu_ids)
    if len(gpu_ids) > len(selected):
        # Avoid starting an idle model process when a small task selection is
        # paired with a larger explicit GPU list.
        gpu_ids = gpu_ids[: len(selected)]
    shards = _partition_episodes_by_frames(selected, len(gpu_ids))
    manifest["cache_parallelism"] = {
        "worker_count": len(gpu_ids),
        "gpu_ids": list(gpu_ids),
        "shard_strategy": "episode_largest_first_frame_balanced",
        "workers": [
            {
                "worker_index": index,
                "gpu_id": str(gpu_ids[index]),
                "episode_count": len(shard),
                "frame_count": sum(int(episode.length) for episode in shard),
                "episode_ids": [int(episode.episode_index) for episode in shard],
                "episode_keys": [
                    f"{episode.suite}/episode-{int(episode.episode_index):06d}"
                    for episode in shard
                ],
            }
            for index, shard in enumerate(shards)
        ],
    }
    print(json.dumps(manifest, indent=2, sort_keys=True))
    if args.dry_run:
        return
    results, assignments = _run_cache_workers(
        gpu_ids=gpu_ids,
        dataset_dir=dataset_dir,
        cache_dir=cache_dir,
        episodes=selected,
        task_description=(
            None if (args.all_tasks or args.all_libero) else TASK_DESCRIPTION
        ),
        benchmark_task_id=(
            None if (args.all_tasks or args.all_libero) else BENCHMARK_TASK_ID
        ),
        dataset_task_index=(
            None if (args.all_tasks or args.all_libero) else DATASET_TASK_INDEX
        ),
        base_seed=int(args.base_seed),
        cosmos_checkpoint=args.cosmos_checkpoint,
        batch_size=int(args.batch_size),
        num_denoising_steps=int(args.num_denoising_steps),
    )
    if assignments != manifest["cache_parallelism"]["workers"]:
        raise RuntimeError("Cache worker assignments changed during generation")
    result = {
        "schema_version": "rlinf.cosmos-world-pilot-libero.v1",
        "episode_count": sum(int(item["episode_count"]) for item in results),
        "frame_count": sum(int(item["frame_count"]) for item in results),
        "completed_frames": sum(int(item["completed_frames"]) for item in results),
        "cache_dir": str(cache_dir),
        "value": "disabled",
        "cache_parallelism": {
            "worker_count": len(gpu_ids),
            "gpu_ids": list(gpu_ids),
            "shard_strategy": "episode_largest_first_frame_balanced",
            "workers": assignments,
        },
    }
    manifest.update(result)
    manifest_path = cache_dir / "manifest.json"
    temporary_path = manifest_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary_path.replace(manifest_path)
    print(json.dumps({"manifest_path": str(manifest_path)}, indent=2))


if __name__ == "__main__":
    main()
