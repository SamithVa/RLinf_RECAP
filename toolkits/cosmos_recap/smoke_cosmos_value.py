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

"""Run frozen Cosmos value inference twice on one real LeRobot LIBERO frame."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from rlinf.data.cosmos_recap import (  # noqa: E402
    CosmosValueAdapter,
    CosmosValuePaths,
    cosmos_proprio_from_openpi_state,
    lerobot_v3_fingerprint,
    read_lerobot_v3_episodes,
    stable_sample_seed,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/LIBERO_LeRobot_v3/libero_10"),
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
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument("--num-denoising-steps", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/cosmos_recap_phase1_20260810/"
            "cosmos_value_runtime_smoke.json"
        ),
    )
    args = parser.parse_args()
    if args.episode_index < 0 or args.frame_index < 0:
        parser.error("episode and frame indices must be non-negative")
    if args.num_denoising_steps < 1:
        parser.error("--num-denoising-steps must be positive")
    return args


def _atomic_write_json(path: Path, payload: dict) -> None:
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


def _read_packed_video_frame(path: Path, frame_index: int) -> np.ndarray:
    """Decode the nearest RGB frame at an absolute packed-video index."""

    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        time_base = float(stream.time_base)
        rate = stream.average_rate or stream.guessed_rate
        if rate is None:
            raise RuntimeError(f"Packed video has no frame rate: {path}")
        fps = float(rate)
        target_pts = int((frame_index / fps) / time_base)
        container.seek(target_pts, stream=stream, backward=True, any_frame=False)
        closest = None
        closest_difference = float("inf")
        for frame in container.decode(video=0):
            current_index = int(round(float(frame.pts * time_base) * fps))
            difference = abs(current_index - frame_index)
            if difference < closest_difference:
                closest = frame
                closest_difference = difference
            if current_index > frame_index and difference > closest_difference:
                break
            if current_index > frame_index + 5:
                break
        if closest is None or closest_difference > 1:
            raise RuntimeError(
                f"Could not decode packed frame {frame_index} from {path}"
            )
        return np.ascontiguousarray(
            closest.to_ndarray(format="rgb24"),
            dtype=np.uint8,
        )


def _read_openpi_state(episode, frame_index: int) -> np.ndarray:
    """Read one exact episode-local state from its packed Parquet shard."""

    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(
        episode.data_path,
        columns=["episode_index", "frame_index", "observation.state"],
    )
    mask = pc.and_(
        pc.equal(table["episode_index"], episode.episode_index),
        pc.equal(table["frame_index"], frame_index),
    )
    rows = table.filter(mask).select(["observation.state"]).to_pylist()
    if len(rows) != 1:
        raise RuntimeError(
            f"Expected one state row for episode={episode.episode_index}, "
            f"frame={frame_index}; found {len(rows)}"
        )
    state = np.asarray(rows[0]["observation.state"], dtype=np.float32)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise RuntimeError(f"Invalid OpenPI state from packed Parquet: {state}")
    return state


def _max_abs_difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))


def main() -> None:
    """Load the real checkpoint, infer twice, validate, and save evidence."""

    args = parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["DETERMINISTIC"] = "true"

    import torch
    import transformers

    if not torch.cuda.is_available():
        raise RuntimeError("Cosmos runtime smoke requires CUDA")
    if args.episode_index >= len(
        episodes := read_lerobot_v3_episodes(args.dataset)
    ):
        raise IndexError(
            f"episode_index={args.episode_index} is outside {len(episodes)} episodes"
        )
    episode = episodes[args.episode_index]
    if episode.episode_index != args.episode_index:
        raise RuntimeError("LeRobot episode metadata is not indexed contiguously")
    if args.frame_index >= episode.length:
        raise IndexError(
            f"frame_index={args.frame_index} is outside episode length "
            f"{episode.length}"
        )

    info = json.loads(
        (args.dataset / "meta" / "info.json").read_text(encoding="utf-8")
    )
    fps = float(info["fps"])
    primary_absolute_index = (
        round(episode.primary_from_timestamp * fps) + args.frame_index
    )
    wrist_absolute_index = (
        round(episode.wrist_from_timestamp * fps) + args.frame_index
    )
    primary_image = _read_packed_video_frame(
        episode.primary_video_path,
        primary_absolute_index,
    )
    wrist_image = _read_packed_video_frame(
        episode.wrist_video_path,
        wrist_absolute_index,
    )
    openpi_state = _read_openpi_state(episode, args.frame_index)
    proprio = cosmos_proprio_from_openpi_state(openpi_state)
    fingerprint = lerobot_v3_fingerprint(args.dataset)
    sample_identity = (
        f"{fingerprint}:{episode.suite}:episode-{episode.episode_index:06d}"
    )
    sample_seed = stable_sample_seed(
        args.seed,
        sample_identity,
        args.frame_index,
    )

    paths = CosmosValuePaths.from_local_assets(
        args.policy_dir,
        args.base_model_dir,
    )
    adapter = CosmosValueAdapter(
        paths,
        num_denoising_steps=args.num_denoising_steps,
        deterministic_tokenizer=True,
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    try:
        adapter.load()
        memory_after_load = torch.cuda.memory_allocated()
        forward_seconds = []
        outputs = []
        for _ in range(2):
            torch.cuda.synchronize()
            started = time.perf_counter()
            output = adapter.predict(
                primary_image=primary_image,
                wrist_image=wrist_image,
                proprio=proprio,
                task_description=episode.task_description,
                seed=sample_seed,
                include_future_visual_latent=True,
            )
            torch.cuda.synchronize()
            forward_seconds.append(time.perf_counter() - started)
            outputs.append(output)

        first, second = outputs
        if first.future_visual_latent is None or second.future_visual_latent is None:
            raise RuntimeError("Cosmos smoke expected future visual latents")
        value_difference = abs(first.value - second.value)
        raw_value_difference = abs(first.raw_value - second.raw_value)
        action_difference = _max_abs_difference(first.actions, second.actions)
        latent_difference = _max_abs_difference(
            first.future_visual_latent,
            second.future_visual_latent,
        )
        reproducible = all(
            difference <= 1e-6
            for difference in (
                value_difference,
                raw_value_difference,
                action_difference,
                latent_difference,
            )
        )
        if not reproducible:
            raise RuntimeError(
                "Cosmos repeated-seed inference is not reproducible: "
                f"value={value_difference}, raw={raw_value_difference}, "
                f"action={action_difference}, latent={latent_difference}"
            )

        payload = {
            "status": "passed",
            "runtime_boundary": "rlinf.data.cosmos_recap.CosmosValueAdapter",
            "offline": {
                "hf_hub_offline": os.environ["HF_HUB_OFFLINE"],
                "transformers_offline": os.environ["TRANSFORMERS_OFFLINE"],
                "hf_datasets_offline": os.environ["HF_DATASETS_OFFLINE"],
                "deterministic_tokenizer": os.environ["DETERMINISTIC"],
            },
            "assets": paths.to_dict(),
            "asset_sizes_bytes": {
                name: Path(path).stat().st_size
                for name, path in paths.to_dict().items()
            },
            "dataset": str(args.dataset.resolve()),
            "dataset_fingerprint": fingerprint,
            "sample": {
                "suite": episode.suite,
                "episode_index": episode.episode_index,
                "frame_index": args.frame_index,
                "task_id": episode.task_id,
                "task_description": episode.task_description,
                "base_seed": args.seed,
                "sample_seed": sample_seed,
                "primary_video": str(episode.primary_video_path),
                "primary_absolute_frame": primary_absolute_index,
                "wrist_video": str(episode.wrist_video_path),
                "wrist_absolute_frame": wrist_absolute_index,
                "primary_image_shape": list(primary_image.shape),
                "wrist_image_shape": list(wrist_image.shape),
                "primary_image_sha256": hashlib.sha256(primary_image).hexdigest(),
                "wrist_image_sha256": hashlib.sha256(wrist_image).hexdigest(),
                "openpi_state": openpi_state.tolist(),
                "cosmos_proprio": proprio.tolist(),
            },
            "runtime": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "cosmos_policy": importlib.metadata.version("cosmos-policy"),
                "cuda": torch.version.cuda,
                "device": torch.cuda.get_device_name(),
                "num_denoising_steps": args.num_denoising_steps,
                "parameter_count": adapter.parameter_count,
                "t5_cached_tasks": len(adapter.available_tasks),
                "load_seconds": adapter.load_seconds,
                "forward_seconds": forward_seconds,
                "memory_after_load_bytes": memory_after_load,
                "peak_memory_bytes": torch.cuda.max_memory_allocated(),
            },
            "output": {
                "raw_value": first.raw_value,
                "normalized_value": first.value,
                "action_shape": list(first.actions.shape),
                "action_dtype": str(first.actions.dtype),
                "action_min": float(first.actions.min()),
                "action_max": float(first.actions.max()),
                "future_visual_latent_shape": list(
                    first.future_visual_latent.shape
                ),
                "future_visual_latent_dtype": str(
                    first.future_visual_latent.dtype
                ),
                "future_visual_latent_min": float(
                    first.future_visual_latent.min()
                ),
                "future_visual_latent_max": float(
                    first.future_visual_latent.max()
                ),
                "finite": True,
            },
            "reproducibility": {
                "passed": reproducible,
                "value_max_abs_difference": value_difference,
                "raw_value_max_abs_difference": raw_value_difference,
                "action_max_abs_difference": action_difference,
                "future_visual_latent_max_abs_difference": latent_difference,
                "tolerance": 1e-6,
            },
        }
        _atomic_write_json(args.output, payload)
        print(json.dumps(payload, indent=2))
        print(f"Report: {args.output}")
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
