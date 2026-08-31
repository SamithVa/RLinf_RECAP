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

"""Build task/outcome-matched PI0.5-teacher and Cosmos rollout cohorts."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from rlinf.data.cosmos_recap.contracts import (  # noqa: E402
    libero10_benchmark_task_id,
)
from rlinf.data.cosmos_recap.libero import (  # noqa: E402
    cosmos_proprio_from_openpi_state,
)
from rlinf.data.cosmos_recap.rollouts import (  # noqa: E402
    read_cosmos_rollout_episodes,
)


@dataclass(frozen=True)
class TeacherEpisode:
    """One episode in the sharded LeRobot export produced during evaluation."""

    parquet_path: Path
    task_description: str
    task_id: int
    success: bool
    num_frames: int
    rank: int
    shard_id: int
    local_episode_id: int

    @property
    def identity(self) -> str:
        return (
            f"rank_{self.rank}/id_{self.shard_id}/episode_{self.local_episode_id:06d}"
        )


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-root", type=Path, required=True)
    parser.add_argument("--cosmos-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--materialize-teacher", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _read_teacher_episodes(root: Path) -> list[TeacherEpisode]:
    import pyarrow.parquet as pq

    episodes: list[TeacherEpisode] = []
    for meta_path in sorted(root.glob("rank_*/id_*/meta/episodes.jsonl")):
        rank = int(meta_path.parents[2].name.removeprefix("rank_"))
        shard_id = int(meta_path.parents[1].name.removeprefix("id_"))
        dataset_root = meta_path.parents[1]
        for line in meta_path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            local_id = int(record["episode_index"])
            task = str(record["tasks"][0]).strip()
            parquet_path = (
                dataset_root
                / "data"
                / f"chunk-{local_id // 1000:03d}"
                / f"episode_{local_id:06d}.parquet"
            )
            if not parquet_path.is_file():
                raise FileNotFoundError(parquet_path)
            table = pq.read_table(parquet_path, columns=["is_success"])
            outcomes = {bool(value) for value in table["is_success"].to_pylist()}
            if len(outcomes) != 1:
                raise ValueError(f"Episode has inconsistent outcomes: {parquet_path}")
            episodes.append(
                TeacherEpisode(
                    parquet_path=parquet_path,
                    task_description=task,
                    task_id=libero10_benchmark_task_id(task),
                    success=outcomes.pop(),
                    num_frames=table.num_rows,
                    rank=rank,
                    shard_id=shard_id,
                    local_episode_id=local_id,
                )
            )
    if len(episodes) != 500:
        raise ValueError(f"Expected 500 teacher episodes, found {len(episodes)}")
    return episodes


def _choose(items: list, count: int, rng: np.random.Generator) -> list:
    ordered = sorted(
        items,
        key=lambda item: str(getattr(item, "path", getattr(item, "identity", item))),
    )
    if len(ordered) == count:
        return ordered
    indices = np.sort(rng.choice(len(ordered), size=count, replace=False))
    return [ordered[int(index)] for index in indices]


def _select_matched(teacher: list[TeacherEpisode], cosmos: list, seed: int):
    rng = np.random.default_rng(seed)
    selected_teacher = []
    selected_cosmos = []
    cells = []
    for task_id in range(10):
        for success in (True, False):
            teacher_cell = [
                e for e in teacher if e.task_id == task_id and e.success == success
            ]
            cosmos_cell = [
                e
                for e in cosmos
                if libero10_benchmark_task_id(e.task_description) == task_id
                and e.success == success
            ]
            count = min(len(teacher_cell), len(cosmos_cell))
            selected_teacher.extend(_choose(teacher_cell, count, rng))
            selected_cosmos.extend(_choose(cosmos_cell, count, rng))
            cells.append(
                {
                    "task_id": task_id,
                    "success": success,
                    "selected_per_source": count,
                    "teacher_available": len(teacher_cell),
                    "cosmos_available": len(cosmos_cell),
                }
            )
    return selected_teacher, selected_cosmos, cells


def _write_teacher_hdf5(episode: TeacherEpisode, output_path: Path) -> None:
    import h5py
    import pyarrow.parquet as pq

    table = pq.read_table(
        episode.parquet_path,
        columns=["state", "actions", "image", "wrist_image"],
    )
    states = np.asarray(table["state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
    proprios = np.stack([cosmos_proprio_from_openpi_state(state) for state in states])
    primary = table["image"].to_pylist()
    wrist = table["wrist_image"].to_pylist()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".partial.hdf5")
    temporary.unlink(missing_ok=True)
    vlen = h5py.vlen_dtype(np.dtype("uint8"))
    with h5py.File(temporary, "x") as target:
        target.attrs.update(
            {
                "task_description": episode.task_description,
                "success": episode.success,
                "source_format": "pi05_teacher_lerobot_v2_1",
                "image_orientation": "openpi",
                "action_representation": "openpi_signed_minus1_plus1",
                "source_parquet": str(episode.parquet_path),
                "source_identity": episode.identity,
            }
        )
        target.create_dataset("actions", data=actions)
        target.create_dataset("proprio", data=proprios)
        primary_ds = target.create_dataset(
            "primary_images_jpeg", (table.num_rows,), dtype=vlen
        )
        wrist_ds = target.create_dataset(
            "wrist_images_jpeg", (table.num_rows,), dtype=vlen
        )
        for index, (primary_item, wrist_item) in enumerate(
            zip(primary, wrist, strict=True)
        ):
            primary_ds[index] = np.frombuffer(primary_item["bytes"], dtype=np.uint8)
            wrist_ds[index] = np.frombuffer(wrist_item["bytes"], dtype=np.uint8)
    temporary.replace(output_path)


def main() -> None:
    args = _args()
    teacher_root = args.teacher_root.expanduser().resolve()
    cosmos_root = args.cosmos_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    teacher = _read_teacher_episodes(teacher_root)
    cosmos = read_cosmos_rollout_episodes(cosmos_root, suites={"libero_10"})
    selected_teacher, selected_cosmos, cells = _select_matched(
        teacher, cosmos, args.seed
    )
    teacher_records = []
    teacher_source_dir = output_root / "teacher_source"
    for source_id, episode in enumerate(selected_teacher, start=10_000):
        filename = (
            "episode_data--suite=libero_10--2026_08_27-00_00_00"
            f"--task={episode.task_id}--ep={source_id}"
            f"--success={episode.success}--regen_demo.hdf5"
        )
        output_path = teacher_source_dir / filename
        if args.materialize_teacher:
            if output_path.exists() and not args.overwrite:
                pass
            else:
                if args.overwrite:
                    output_path.unlink(missing_ok=True)
                _write_teacher_hdf5(episode, output_path)
        teacher_records.append(
            {
                "source_identity": episode.identity,
                "source_parquet": str(episode.parquet_path),
                "materialized_path": str(output_path),
                "task_id": episode.task_id,
                "success": episode.success,
                "num_frames": episode.num_frames,
            }
        )
    payload = {
        "schema_version": "rlinf.pi05-recap-matched-cohort.v1",
        "seed": args.seed,
        "matching": "exact per LIBERO-10 task and success/failure outcome",
        "cells": cells,
        "teacher": teacher_records,
        "cosmos": [episode.to_dict() for episode in selected_cosmos],
        "summary": {
            "episodes_per_source": len(selected_teacher),
            "successes_per_source": sum(e.success for e in selected_teacher),
            "failures_per_source": sum(not e.success for e in selected_teacher),
            "teacher_frames": sum(e.num_frames for e in selected_teacher),
            "cosmos_frames": sum(e.num_frames for e in selected_cosmos),
        },
    }
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = output_root / "cohort_manifest.json"
    manifest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    print(manifest)


if __name__ == "__main__":
    main()
