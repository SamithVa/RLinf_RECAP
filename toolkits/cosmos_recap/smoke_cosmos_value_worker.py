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

"""Launch a Cosmos value actor through RLinf and run one real-frame RPC."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from rlinf.data.cosmos_recap import (  # noqa: E402
    cosmos_proprio_from_openpi_state,
    lerobot_v3_fingerprint,
    read_lerobot_v3_episodes,
    stable_sample_seed,
)
from rlinf.scheduler import Cluster, PackedPlacementStrategy  # noqa: E402
from rlinf.workers.value import CosmosValueWorker  # noqa: E402
from toolkits.cosmos_recap.smoke_cosmos_value import (  # noqa: E402
    _read_openpi_state,
    _read_packed_video_frame,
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
    parser.add_argument(
        "--cosmos-python",
        type=Path,
        default=Path(".venv/cosmos/bin/python"),
    )
    parser.add_argument("--gpu-rank", type=int, default=0)
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=195)
    parser.add_argument("--num-denoising-steps", type=int, default=5)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/cosmos_recap_phase1_20260810/"
            "cosmos_value_worker_smoke.json"
        ),
    )
    args = parser.parse_args()
    if args.gpu_rank < 0:
        parser.error("--gpu-rank must be non-negative")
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


def _reset_cluster_singleton() -> None:
    """Disconnect the local smoke cluster and reset RLinf's process singleton."""

    import ray

    if ray.is_initialized():
        ray.shutdown()
    if hasattr(Cluster, "_instance"):
        instance = getattr(Cluster, "_instance")
        if instance is not None:
            instance._has_initialized = False
        delattr(Cluster, "_instance")
    Cluster.NAMESPACE = Cluster.SYS_NAME


def main() -> None:
    """Launch the heterogeneous-interpreter worker and validate one RPC."""

    args = parse_args()
    # Keep the virtual-environment launcher path intact. Resolving this symlink
    # would hand Ray the base interpreter and silently discard the venv's
    # site-packages.
    cosmos_python = args.cosmos_python.expanduser().absolute()
    if not cosmos_python.is_file():
        raise FileNotFoundError(f"Cosmos interpreter is missing: {cosmos_python}")
    policy_dir = args.policy_dir.expanduser().resolve()
    base_model_dir = args.base_model_dir.expanduser().resolve()
    dataset = args.dataset.expanduser().resolve()

    episodes = read_lerobot_v3_episodes(dataset)
    if args.episode_index >= len(episodes):
        raise IndexError(args.episode_index)
    episode = episodes[args.episode_index]
    if args.frame_index >= episode.length:
        raise IndexError(args.frame_index)
    info = json.loads((dataset / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = float(info["fps"])
    primary_index = round(episode.primary_from_timestamp * fps) + args.frame_index
    wrist_index = round(episode.wrist_from_timestamp * fps) + args.frame_index
    primary = _read_packed_video_frame(episode.primary_video_path, primary_index)
    wrist = _read_packed_video_frame(episode.wrist_video_path, wrist_index)
    state = _read_openpi_state(episode, args.frame_index)
    proprio = cosmos_proprio_from_openpi_state(state)
    fingerprint = lerobot_v3_fingerprint(dataset)
    sample_seed = stable_sample_seed(
        args.seed,
        f"{fingerprint}:{episode.suite}:episode-{episode.episode_index:06d}",
        args.frame_index,
    )

    cluster_cfg = {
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
    worker_cfg = {
        "cosmos_value": {
            "policy_dir": str(policy_dir),
            "base_model_dir": str(base_model_dir),
            "python_interpreter_path": str(cosmos_python),
            "num_denoising_steps": args.num_denoising_steps,
            "deterministic_tokenizer": True,
            "startup_timeout_seconds": 180,
            "request_timeout_seconds": 300,
        }
    }

    from omegaconf import OmegaConf

    _reset_cluster_singleton()
    worker_group = None
    cluster_started = time.perf_counter()
    try:
        cluster = Cluster(cluster_cfg=OmegaConf.create(cluster_cfg))
        placement = PackedPlacementStrategy(
            args.gpu_rank,
            args.gpu_rank,
            node_group="cosmos_value",
        )
        worker_group = CosmosValueWorker.create_group(
            OmegaConf.create(worker_cfg)
        ).launch(
            cluster=cluster,
            placement_strategy=placement,
            name="CosmosValueSmokeWorker",
            isolate_gpu=True,
            catch_system_failure=False,
        )
        actor_launch_seconds = time.perf_counter() - cluster_started

        initialize_started = time.perf_counter()
        health = worker_group.initialize().wait()[0]
        initialize_rpc_seconds = time.perf_counter() - initialize_started
        expected_prefix = cosmos_python.parent.parent
        runtime_health = health["runtime"]
        actual_prefix = Path(runtime_health["python_prefix"]).absolute()
        if actual_prefix != expected_prefix:
            raise RuntimeError(
                "Cosmos actor used the wrong virtual environment: "
                f"expected prefix {expected_prefix}, got {actual_prefix} "
                f"({runtime_health['python_executable']})"
            )
        if runtime_health["cuda_device_count"] != 1:
            raise RuntimeError(
                "Cosmos subprocess must see exactly one isolated GPU, got "
                f"{runtime_health['cuda_device_count']}"
            )

        request = {
            "primary_images": primary[None],
            "wrist_images": wrist[None],
            "proprios": proprio[None],
            "task_descriptions": [episode.task_description],
            "seeds": np.asarray([sample_seed], dtype=np.int64),
            "include_future_visual_latent": True,
        }
        rpc_started = time.perf_counter()
        response = worker_group.predict_batch(**request).wait()[0]
        rpc_seconds = time.perf_counter() - rpc_started
        expected_shapes = {
            "raw_values": (1,),
            "values": (1,),
            "actions": (1, 16, 7),
            "seeds": (1,),
            "future_visual_latents": (1, 16, 2, 28, 28),
        }
        for name, expected_shape in expected_shapes.items():
            if response[name].shape != expected_shape:
                raise RuntimeError(
                    f"Worker response {name} has shape {response[name].shape}, "
                    f"expected {expected_shape}"
                )
            if not np.isfinite(response[name]).all():
                raise RuntimeError(f"Worker response {name} contains non-finite data")
        value = float(response["values"][0])
        if not 0.0 <= value <= 1.0:
            raise RuntimeError(f"Worker value is outside [0, 1]: {value}")
        if int(response["seeds"][0]) != sample_seed:
            raise RuntimeError("Worker response seed does not match the request")

        shutdown = worker_group.shutdown().wait()[0]
        payload = {
            "status": "passed",
            "driver": {
                "python_executable": str(Path(sys.executable).absolute()),
                "python_version": sys.version.split()[0],
            },
            "worker": health,
            "placement": {
                "node_group": "cosmos_value",
                "gpu_rank": args.gpu_rank,
                "isolated_gpu": True,
                "architecture": "RLinf Ray Worker -> Cosmos subprocess IPC",
            },
            "sample": {
                "dataset": str(dataset),
                "dataset_fingerprint": fingerprint,
                "suite": episode.suite,
                "episode_index": episode.episode_index,
                "frame_index": args.frame_index,
                "task_description": episode.task_description,
                "sample_seed": sample_seed,
            },
            "timing": {
                "actor_launch_seconds": actor_launch_seconds,
                "initialize_rpc_seconds": initialize_rpc_seconds,
                "predict_rpc_seconds": rpc_seconds,
                "worker_predict_seconds": float(response["latency_seconds"]),
            },
            "response": {
                "raw_value": float(response["raw_values"][0]),
                "value": value,
                "action_shape": list(response["actions"].shape),
                "action_min": float(response["actions"].min()),
                "action_max": float(response["actions"].max()),
                "future_visual_latent_shape": list(
                    response["future_visual_latents"].shape
                ),
                "future_visual_latent_min": float(
                    response["future_visual_latents"].min()
                ),
                "future_visual_latent_max": float(
                    response["future_visual_latents"].max()
                ),
                "finite": True,
            },
            "shutdown": shutdown,
        }
        _atomic_write_json(args.output, payload)
        print(json.dumps(payload, indent=2))
        print(f"Report: {args.output}")
    finally:
        if worker_group is not None:
            worker_group._close()
        _reset_cluster_singleton()


if __name__ == "__main__":
    main()
