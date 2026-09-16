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

"""Materialize sharded PI0.5 LeRobot rollouts as Cosmos-style HDF5 episodes."""

from __future__ import annotations

import argparse
import io
import json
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
    parser.add_argument("--source-root", type=Path, required=True)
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
    return parser.parse_args()


def _episode_table(episode: Episode):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(
        episode.data_path,
        columns=["episode_index", "state", "actions", "image", "wrist_image", "is_success"],
    )
    return table.filter(pc.equal(table["episode_index"], episode.episode_index))


def _episode_success(episode: Episode) -> bool:
    table = _episode_table(episode)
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


def _write_episode(episode: Episode, *, suite: str, episode_id: int, output: Path) -> bool:
    import h5py

    table = _episode_table(episode)
    success = _episode_success(episode)
    states = np.asarray(table["state"].to_pylist(), dtype=np.float32)
    actions = np.asarray(table["actions"].to_pylist(), dtype=np.float32)
    if states.shape[0] != episode.length or actions.shape[0] != episode.length:
        raise ValueError(f"Frame count mismatch for {episode.data_path}")
    proprios = np.stack(
        [cosmos_proprio_from_openpi_state(state) for state in states]
    ).astype(np.float32)
    primary = [_jpeg(item["bytes"]) for item in table["image"].to_pylist()]
    wrist = [_jpeg(item["bytes"]) for item in table["wrist_image"].to_pylist()]
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if not args_overwrite:
            return success
        output.unlink()
    temporary = output.with_suffix(".partial.hdf5")
    temporary.unlink(missing_ok=True)
    vlen = h5py.vlen_dtype(np.dtype("uint8"))
    with h5py.File(temporary, "x") as target:
        target.attrs.update(
            {
                "task_description": episode.task_description,
                "success": success,
                "source_format": "pi05_teacher_lerobot_v3",
                "image_orientation": "openpi",
                "action_representation": "openpi_signed_minus1_plus1",
                "source_episode_index": int(episode.episode_index),
                "source_dataset": str(episode.data_path.parent.parent.parent),
            }
        )
        target.create_dataset("actions", data=actions)
        target.create_dataset("proprio", data=proprios)
        primary_ds = target.create_dataset("primary_images_jpeg", (episode.length,), dtype=vlen)
        wrist_ds = target.create_dataset("wrist_images_jpeg", (episode.length,), dtype=vlen)
        for i, (primary_item, wrist_item) in enumerate(zip(primary, wrist, strict=True)):
            primary_ds[i] = primary_item
            wrist_ds[i] = wrist_item
    temporary.replace(output)
    return success


def main() -> None:
    global args_overwrite
    args = parse_args()
    args_overwrite = args.overwrite
    shard_roots = sorted(args.source_root.glob("rank_*/id_*"))
    if not shard_roots and (args.source_root / "meta/info.json").is_file():
        shard_roots = [args.source_root]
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

            task_table = pq.read_table(data_path, columns=["episode_index", "task_index"])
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
        for episode in episodes:
                episode_id = 10000 + count
                output = output_dir / (
                    f"episode_data--suite={args.suite}--spatial_teacher"
                    f"--task={episode.task_id}--ep={episode_id}"
                    f"--success={{success}}--regen_demo.hdf5"
                )
                success = _episode_success(episode)
                output = Path(str(output).format(success=success))
                _write_episode(
                    episode,
                    suite=args.suite,
                    episode_id=episode_id,
                    output=output,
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
        "source_root": str(args.source_root.resolve()),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "materialization_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
