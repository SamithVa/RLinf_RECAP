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

"""Materialize PI0.5 LeRobot rollouts as Cosmos-style HDF5 episodes.

Repeat ``--source-root`` to combine rollout seeds. Optional per-task success
and failure quotas select a deterministic subset before image conversion.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from rlinf.data.cosmos_recap.libero import cosmos_proprio_from_openpi_state
from rlinf.data.cosmos_recap.rollouts import read_cosmos_rollout_episodes


@dataclass(frozen=True)
class Episode:
    data_path: Path
    episode_index: int
    task_id: int
    task_description: str
    length: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, action="append", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument(
        "--task-reference-dir",
        type=Path,
        help=(
            "Cosmos rollout directory used to map task descriptions to the "
            "suite's benchmark task ids."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--successes-per-task", type=int)
    parser.add_argument("--failures-per-task", type=int)
    parser.add_argument(
        "--quota-manifest",
        type=Path,
        help="Cohort manifest with exact success/failure quotas for each task.",
    )
    parser.add_argument("--selection-seed", type=int, default=42)
    parser.add_argument("--source-label", default="spatial_teacher")
    parser.add_argument("--source-format", default="pi05_teacher_lerobot_v3")
    args = parser.parse_args()
    quotas = (args.successes_per_task, args.failures_per_task)
    if (quotas[0] is None) != (quotas[1] is None):
        parser.error("Specify both --successes-per-task and --failures-per-task")
    if any(quota is not None and quota < 0 for quota in quotas):
        parser.error("Per-task episode quotas must be nonnegative")
    if args.quota_manifest is not None and quotas[0] is not None:
        parser.error("--quota-manifest cannot be combined with uniform quotas")
    return args


def _episode_table(episode: Episode):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(
        episode.data_path,
        columns=[
            "episode_index",
            "state",
            "actions",
            "image",
            "wrist_image",
            "is_success",
        ],
    )
    return table.filter(pc.equal(table["episode_index"], episode.episode_index))


def _episode_success(episode: Episode) -> bool:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(episode.data_path, columns=["episode_index", "is_success"])
    table = table.filter(pc.equal(table["episode_index"], episode.episode_index))
    outcomes = {bool(value) for value in table["is_success"].to_pylist()}
    if len(outcomes) != 1:
        raise ValueError(f"Episode has inconsistent outcomes: {episode.data_path}")
    return outcomes.pop()


def _jpeg(image: np.ndarray) -> np.ndarray:
    from PIL import Image

    if isinstance(image, (bytes, bytearray, memoryview)):
        return np.frombuffer(bytes(image), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(image, mode="RGB").save(buffer, format="JPEG", quality=95)
    return np.frombuffer(buffer.getvalue(), dtype=np.uint8)


def validate_collected_actions(actions: np.ndarray) -> None:
    """Require post-adapter LIBERO actions before labeling the HDF5 source."""
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise ValueError(f"Expected seven-dimensional actions, got {actions.shape}")
    if not np.isfinite(actions).all() or not np.isin(actions[:, -1], [-1, 1]).all():
        raise ValueError("Collected LIBERO gripper actions must be signed -1/+1")


def _write_episode(
    episode: Episode,
    *,
    suite: str,
    episode_id: int,
    output: Path,
    source_format: str,
    success: bool,
) -> bool:
    import h5py

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if not args_overwrite:
            return success
        output.unlink()
    table = _episode_table(episode)
    states = np.asarray(table["state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
    if states.shape[0] != episode.length or actions.shape[0] != episode.length:
        raise ValueError(f"Frame count mismatch for {episode.data_path}")
    validate_collected_actions(actions)
    proprios = np.stack(
        [cosmos_proprio_from_openpi_state(state) for state in states]
    ).astype(np.float32)
    primary = [_jpeg(item["bytes"]) for item in table["image"].to_pylist()]
    wrist = [_jpeg(item["bytes"]) for item in table["wrist_image"].to_pylist()]
    temporary = output.with_suffix(".partial.hdf5")
    temporary.unlink(missing_ok=True)
    vlen = h5py.vlen_dtype(np.dtype("uint8"))
    with h5py.File(temporary, "x") as target:
        target.attrs.update(
            {
                "task_description": episode.task_description,
                "success": success,
                "source_format": source_format,
                "image_orientation": "openpi",
                # Collected commands have passed the LIBERO action adapter.
                "action_representation": "cosmos_signed_minus1_plus1",
                "source_episode_index": int(episode.episode_index),
                "source_dataset": str(episode.data_path.parent.parent.parent),
            }
        )
        target.create_dataset("actions", data=actions)
        target.create_dataset("proprio", data=proprios)
        primary_ds = target.create_dataset(
            "primary_images_jpeg", (episode.length,), dtype=vlen
        )
        wrist_ds = target.create_dataset(
            "wrist_images_jpeg", (episode.length,), dtype=vlen
        )
        for i, (primary_item, wrist_item) in enumerate(
            zip(primary, wrist, strict=True)
        ):
            primary_ds[i] = primary_item
            wrist_ds[i] = wrist_item
    temporary.replace(output)
    return success


def select_episode_quotas(
    episodes: list[tuple[Episode, bool]],
    *,
    successes_per_task: int,
    failures_per_task: int,
    seed: int,
) -> list[tuple[Episode, bool]]:
    """Select reproducible, exact success/failure counts for each task."""

    quotas = {
        (task_id, success): successes_per_task if success else failures_per_task
        for task_id in range(10)
        for success in (True, False)
    }
    return select_episode_cell_quotas(episodes, quotas=quotas, seed=seed)


def select_episode_cell_quotas(
    episodes: list[tuple[Episode, bool]],
    *,
    quotas: dict[tuple[int, bool], int],
    seed: int,
) -> list[tuple[Episode, bool]]:
    """Select deterministic episodes using task- and outcome-specific quotas."""

    expected_cells = {
        (task_id, success) for task_id in range(10) for success in (True, False)
    }
    if set(quotas) != expected_cells or any(quota < 0 for quota in quotas.values()):
        raise ValueError("Quotas must cover every LIBERO-10 task/outcome cell")
    cells: dict[tuple[int, bool], list[tuple[Episode, bool]]] = defaultdict(list)
    for item in episodes:
        cells[item[0].task_id, item[1]].append(item)
    selected = []
    for task_id in range(10):
        for success in (True, False):
            quota = quotas[task_id, success]
            available = cells[task_id, success]
            if len(available) < quota:
                raise ValueError(
                    f"Task {task_id} success={success} has {len(available)} "
                    f"episodes, fewer than the requested {quota}"
                )
            selected.extend(
                sorted(
                    available,
                    key=lambda item: hashlib.sha256(
                        f"{seed}:{item[0].data_path.resolve()}".encode()
                    ).digest(),
                )[:quota]
            )
    return selected


def quotas_from_manifest(path: Path) -> dict[tuple[int, bool], int]:
    """Read exact per-cell counts from a matched rollout cohort manifest."""

    manifest = json.loads(path.read_text(encoding="utf-8"))
    quotas = {}
    for cell in manifest["cells"]:
        key = (int(cell["task_id"]), bool(cell["success"]))
        if key in quotas:
            raise ValueError(f"Duplicate quota cell: {key}")
        quotas[key] = int(cell["selected_per_source"])
    return quotas


def main() -> None:
    global args_overwrite
    args = parse_args()
    args_overwrite = args.overwrite
    shard_roots = []
    for source_root in args.source_root:
        shards = sorted(source_root.glob("rank_*/id_*"))
        if not shards and (source_root / "meta/info.json").is_file():
            shards = [source_root]
        shard_roots.extend(shards)
    if not shard_roots:
        raise FileNotFoundError(f"No LeRobot shards found below {args.source_root}")
    output_dir = args.output_dir.expanduser().resolve()
    task_ids_by_description = None
    if args.task_reference_dir is not None:
        reference_episodes = read_cosmos_rollout_episodes(
            args.task_reference_dir.expanduser().resolve(), suites={args.suite}
        )
        task_ids_by_description = {}
        for reference in reference_episodes:
            previous = task_ids_by_description.setdefault(
                reference.task_description, reference.task_id
            )
            if previous != reference.task_id:
                raise ValueError(
                    "Task description maps to multiple benchmark ids: "
                    f"{reference.task_description!r}"
                )
    all_episodes: list[tuple[Episode, bool]] = []
    count = 0
    successes = 0
    frames = 0
    for shard in shard_roots:
        episodes = []
        info = json.loads((shard / "meta/info.json").read_text(encoding="utf-8"))
        for record in (shard / "meta/episodes.jsonl").read_text().splitlines():
            item = json.loads(record)
            episode_index = int(item["episode_index"])
            data_path = shard / str(info["data_path"]).format(
                episode_chunk=episode_index // int(info["chunks_size"]),
                episode_index=episode_index,
            )
            import pyarrow.compute as pc
            import pyarrow.parquet as pq

            task_table = pq.read_table(
                data_path, columns=["episode_index", "task_index"]
            )
            task_rows = task_table.filter(
                pc.equal(task_table["episode_index"], episode_index)
            )
            task_ids = {int(value) for value in task_rows["task_index"].to_pylist()}
            if len(task_ids) != 1:
                raise ValueError(f"Episode has inconsistent task ids: {data_path}")
            task_description = str(item["tasks"][0])
            task_id = task_ids.pop()
            if task_ids_by_description is not None:
                try:
                    task_id = task_ids_by_description[task_description]
                except KeyError as error:
                    raise ValueError(
                        "Task description is absent from the reference dataset: "
                        f"{task_description!r}"
                    ) from error
            episodes.append(
                Episode(
                    data_path=data_path,
                    episode_index=episode_index,
                    task_id=task_id,
                    task_description=task_description,
                    length=int(item["length"]),
                )
            )
        all_episodes.extend(
            (episode, _episode_success(episode)) for episode in episodes
        )
    if args.quota_manifest is not None:
        all_episodes = select_episode_cell_quotas(
            all_episodes,
            quotas=quotas_from_manifest(args.quota_manifest),
            seed=args.selection_seed,
        )
    elif args.successes_per_task is not None:
        all_episodes = select_episode_quotas(
            all_episodes,
            successes_per_task=args.successes_per_task,
            failures_per_task=args.failures_per_task,
            seed=args.selection_seed,
        )
    selected_episodes = []
    for episode, success in all_episodes:
        episode_id = 10000 + count
        output = output_dir / (
            f"episode_data--suite={args.suite}--{args.source_label}"
            f"--task={episode.task_id}--ep={episode_id}"
            f"--success={success}--regen_demo.hdf5"
        )
        _write_episode(
            episode,
            suite=args.suite,
            episode_id=episode_id,
            output=output,
            source_format=args.source_format,
            success=success,
        )
        selected_episodes.append(
            {
                "source_data_path": str(episode.data_path.resolve()),
                "source_episode_index": episode.episode_index,
                "output": str(output.resolve()),
                "task_id": episode.task_id,
                "success": success,
                "frames": episode.length,
            }
        )
        count += 1
        successes += int(success)
        frames += episode.length
    manifest = {
        "suite": args.suite,
        "episodes": count,
        "successes": successes,
        "failures": count - successes,
        "frames": frames,
        "source_roots": [str(root.resolve()) for root in args.source_root],
        "selection_seed": args.selection_seed,
        "successes_per_task": args.successes_per_task,
        "failures_per_task": args.failures_per_task,
        "quota_manifest": (
            str(args.quota_manifest.resolve())
            if args.quota_manifest is not None
            else None
        ),
        "selected_episodes": selected_episodes,
    }
    if len(args.source_root) == 1:
        manifest["source_root"] = str(args.source_root[0].resolve())
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "materialization_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in manifest.items()
                if key != "selected_episodes"
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
