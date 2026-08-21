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

"""Persistent Cosmos inference server launched by an RLinf value worker."""

from __future__ import annotations

import argparse
import ctypes
import os
import signal
import socket
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .cosmos_value import (
    CosmosValueAdapter,
    CosmosValuePaths,
    validate_cosmos_value_batch,
)
from .ipc import receive_message, send_message


def _set_parent_death_signal(expected_parent_pid: int) -> None:
    """Ask Linux to terminate this GPU process when its owner disappears."""

    if not sys.platform.startswith("linux"):
        return
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    if libc.prctl(1, signal.SIGTERM) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    if os.getppid() != expected_parent_pid:
        raise RuntimeError("Cosmos parent exited before child initialization")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket-path", type=Path, required=True)
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--base-model-dir", type=Path, required=True)
    parser.add_argument("--num-denoising-steps", type=int, default=5)
    parser.add_argument("--parent-pid", type=int, required=True)
    parser.add_argument(
        "--deterministic-tokenizer",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args()
    if args.num_denoising_steps < 1:
        parser.error("--num-denoising-steps must be positive")
    return args


def _runtime_health(adapter: CosmosValueAdapter) -> dict[str, Any]:
    """Return evidence about the isolated interpreter, GPU, and model."""

    import torch

    return {
        "ready": adapter.is_loaded,
        "pid": os.getpid(),
        "parent_pid": os.getppid(),
        "python_executable": str(Path(sys.executable).absolute()),
        "python_prefix": str(Path(sys.prefix).absolute()),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count(),
        "cuda_device_name": torch.cuda.get_device_name(0),
        "cuda_memory_allocated_bytes": torch.cuda.memory_allocated(0),
        "parameter_count": adapter.parameter_count,
        "load_seconds": adapter.load_seconds,
        "available_tasks": len(adapter.available_tasks),
        "assets": adapter.paths.to_dict(),
        "transport": "unix-socket/pickle-v4",
    }


def _predict_batch(
    adapter: CosmosValueAdapter,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Validate and execute one homogeneous request sequentially."""

    primary, wrist, states, tasks, seeds = validate_cosmos_value_batch(
        payload["primary_images"],
        payload["wrist_images"],
        payload["proprios"],
        payload["task_descriptions"],
        payload["seeds"],
    )
    include_latent = bool(payload.get("include_future_visual_latent", True))
    started = time.perf_counter()
    predictions = [
        adapter.predict(
            primary_image=primary[index],
            wrist_image=wrist[index],
            proprio=states[index],
            task_description=tasks[index],
            seed=int(seeds[index]),
            include_future_visual_latent=include_latent,
        )
        for index in range(len(tasks))
    ]
    response: dict[str, Any] = {
        "raw_values": np.asarray(
            [prediction.raw_value for prediction in predictions],
            dtype=np.float32,
        ),
        "values": np.asarray(
            [prediction.value for prediction in predictions],
            dtype=np.float32,
        ),
        "actions": np.stack(
            [prediction.actions for prediction in predictions],
        ).astype(np.float32, copy=False),
        "seeds": seeds.copy(),
        "latency_seconds": time.perf_counter() - started,
    }
    if include_latent:
        latents = [prediction.future_visual_latent for prediction in predictions]
        if any(latent is None for latent in latents):
            raise RuntimeError("Cosmos adapter omitted a requested visual latent")
        response["future_visual_latents"] = np.stack(latents).astype(
            np.float32,
            copy=False,
        )
    else:
        response["future_visual_latents"] = None
    return response


def _predict_world_pilot_batch(
    adapter: CosmosValueAdapter,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Execute paired WAM inference without decoding/returning Cosmos value."""

    primary, wrist, states, tasks, seeds = validate_cosmos_value_batch(
        payload["primary_images"],
        payload["wrist_images"],
        payload["proprios"],
        payload["task_descriptions"],
        payload["seeds"],
    )
    started = time.perf_counter()
    predictions = [
        adapter.predict_world_pilot(
            primary_image=primary[index],
            wrist_image=wrist[index],
            proprio=states[index],
            task_description=tasks[index],
            seed=int(seeds[index]),
        )
        for index in range(len(tasks))
    ]
    return {
        "actions": np.stack([item.actions for item in predictions]).astype(
            np.float32, copy=False
        ),
        "future_visual_latents": np.stack(
            [item.future_visual_latent for item in predictions]
        ).astype(np.float32, copy=False),
        "seeds": seeds.copy(),
        "latency_seconds": time.perf_counter() - started,
    }


def _serve(connection: socket.socket, adapter: CosmosValueAdapter) -> None:
    """Serve one owning Worker until it requests a graceful shutdown."""

    while True:
        request = receive_message(connection)
        try:
            command = request["command"]
            if command == "health":
                result = _runtime_health(adapter)
            elif command == "predict_batch":
                result = _predict_batch(adapter, request["payload"])
            elif command == "predict_world_pilot_batch":
                result = _predict_world_pilot_batch(adapter, request["payload"])
            elif command == "shutdown":
                send_message(
                    connection,
                    {"ok": True, "result": {"shutdown": True, "pid": os.getpid()}},
                )
                return
            else:
                raise ValueError(f"Unknown Cosmos IPC command: {command!r}")
            send_message(connection, {"ok": True, "result": result})
        except Exception as exc:  # noqa: BLE001
            send_message(
                connection,
                {
                    "ok": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )


def main() -> None:
    """Load Cosmos, publish a private Unix socket, and process requests."""

    args = _parse_args()
    _set_parent_death_signal(args.parent_pid)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    if args.deterministic_tokenizer:
        os.environ["DETERMINISTIC"] = "true"

    paths = CosmosValuePaths.from_local_assets(args.policy_dir, args.base_model_dir)
    adapter = CosmosValueAdapter(
        paths,
        num_denoising_steps=args.num_denoising_steps,
        deterministic_tokenizer=args.deterministic_tokenizer,
    )
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        adapter.load()
        args.socket_path.parent.mkdir(parents=True, exist_ok=True)
        listener.bind(str(args.socket_path))
        os.chmod(args.socket_path, 0o600)
        listener.listen(1)
        connection, _ = listener.accept()
        with connection:
            _serve(connection, adapter)
    finally:
        listener.close()
        adapter.close()
        args.socket_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
