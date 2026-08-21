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

"""Lifecycle client for the isolated Python 3.10 Cosmos runtime."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, BinaryIO, Mapping

import numpy as np

from .cosmos_value import CosmosValuePaths, validate_cosmos_value_batch
from .ipc import receive_message, send_message


class CosmosValueSubprocessClient:
    """Own a persistent Cosmos server without depending on RLinf Worker state.

    This client is shared by the standalone value Worker and the opt-in online
    rollout Worker. The server runs in the dedicated Python 3.10 environment,
    inherits the owning process's CUDA visibility, and exits when its owner dies.
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        """Create an unloaded client from an explicit Cosmos configuration."""

        self.config = config
        self._process: subprocess.Popen[bytes] | None = None
        self._connection: socket.socket | None = None
        self._runtime_dir: Path | None = None
        self._log_path: Path | None = None
        self._log_handle: BinaryIO | None = None
        self._runtime_health: dict[str, Any] | None = None

    @property
    def ready(self) -> bool:
        """Return whether the server has completed initialization."""

        return self._runtime_health is not None

    def _log_tail(self, max_chars: int = 12_000) -> str:
        if self._log_handle is not None:
            self._log_handle.flush()
        if self._log_path is None or not self._log_path.is_file():
            return ""
        text = self._log_path.read_text(encoding="utf-8", errors="replace")
        return text[-max_chars:]

    def _rpc(self, command: str, payload: dict[str, Any] | None = None) -> Any:
        if self._connection is None or self._process is None:
            raise RuntimeError("Cosmos subprocess is not initialized")
        if self._process.poll() is not None:
            raise RuntimeError(
                f"Cosmos subprocess exited with code {self._process.returncode}.\n"
                f"{self._log_tail()}"
            )
        try:
            send_message(
                self._connection,
                {"command": command, "payload": payload or {}},
            )
            response = receive_message(self._connection)
        except (ConnectionError, OSError, ValueError) as exc:
            raise RuntimeError(
                f"Cosmos IPC {command!r} failed: {exc}.\n{self._log_tail()}"
            ) from exc
        if not response.get("ok", False):
            raise RuntimeError(
                f"Cosmos {command!r} failed with {response.get('error_type')}: "
                f"{response.get('error')}\n{response.get('traceback', '')}"
            )
        return response["result"]

    def initialize(self) -> dict[str, Any]:
        """Start the configured interpreter and load the local checkpoint."""

        if self.ready:
            return self.health()
        policy_dir = self.config.get("policy_dir")
        base_model_dir = self.config.get("base_model_dir")
        python_interpreter = self.config.get("python_interpreter_path")
        if not policy_dir or not base_model_dir or not python_interpreter:
            raise ValueError(
                "Cosmos policy_dir, base_model_dir, and "
                "python_interpreter_path are required"
            )
        paths = CosmosValuePaths.from_local_assets(policy_dir, base_model_dir)
        python_path = Path(python_interpreter).expanduser().absolute()
        if not python_path.is_file():
            raise FileNotFoundError(f"Cosmos interpreter is missing: {python_path}")

        startup_timeout = float(self.config.get("startup_timeout_seconds", 180.0))
        request_timeout = float(self.config.get("request_timeout_seconds", 300.0))
        if startup_timeout <= 0 or request_timeout <= 0:
            raise ValueError("Cosmos IPC timeouts must be positive")

        repo_root = Path(__file__).resolve().parents[3]
        runtime_dir = Path(tempfile.mkdtemp(prefix=f"rlinf-cosmos-{os.getpid()}-"))
        socket_path = runtime_dir / "runtime.sock"
        log_path = runtime_dir / "runtime.log"
        log_handle = log_path.open("wb")
        env = os.environ.copy()
        env.update(
            {
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "DETERMINISTIC": "true",
                "PYTHONUNBUFFERED": "1",
            }
        )
        existing_pythonpath = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            f"{repo_root}{os.pathsep}{existing_pythonpath}"
            if existing_pythonpath
            else str(repo_root)
        )
        command = [
            str(python_path),
            "-m",
            "rlinf.data.cosmos_recap.cosmos_value_server",
            "--socket-path",
            str(socket_path),
            "--policy-dir",
            str(Path(paths.policy_checkpoint).parent),
            "--base-model-dir",
            str(Path(paths.tokenizer_checkpoint).parents[1]),
            "--num-denoising-steps",
            str(int(self.config.get("num_denoising_steps", 5))),
            "--parent-pid",
            str(os.getpid()),
        ]
        if not bool(self.config.get("deterministic_tokenizer", True)):
            command.append("--no-deterministic-tokenizer")

        self._runtime_dir = runtime_dir
        self._log_path = log_path
        self._log_handle = log_handle
        try:
            self._process = subprocess.Popen(  # noqa: S603
                command,
                cwd=repo_root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                close_fds=True,
            )
            deadline = time.monotonic() + startup_timeout
            connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            while True:
                return_code = self._process.poll()
                if return_code is not None:
                    raise RuntimeError(
                        f"Cosmos subprocess exited with code {return_code}.\n"
                        f"{self._log_tail()}"
                    )
                if socket_path.exists():
                    try:
                        connection.connect(str(socket_path))
                        break
                    except ConnectionRefusedError:
                        pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Timed out waiting for Cosmos subprocess startup.\n"
                        f"{self._log_tail()}"
                    )
                time.sleep(0.1)
            connection.settimeout(request_timeout)
            self._connection = connection
            runtime_health = self._rpc("health")
            expected_prefix = python_path.parent.parent
            actual_prefix = Path(runtime_health["python_prefix"]).absolute()
            if actual_prefix != expected_prefix:
                raise RuntimeError(
                    "Cosmos subprocess used the wrong virtual environment: "
                    f"expected {expected_prefix}, got {actual_prefix}"
                )
            if runtime_health["parent_pid"] != os.getpid():
                raise RuntimeError("Cosmos subprocess reports the wrong owner PID")
            self._runtime_health = runtime_health
        except Exception:
            self.close(graceful=False)
            raise
        return dict(runtime_health)

    def health(self) -> dict[str, Any]:
        """Return current server health metadata."""

        runtime_health = self._rpc("health")
        self._runtime_health = runtime_health
        return dict(runtime_health)

    def predict_batch(
        self,
        *,
        primary_images: np.ndarray,
        wrist_images: np.ndarray,
        proprios: np.ndarray,
        task_descriptions: list[str] | tuple[str, ...],
        seeds: np.ndarray | list[int] | tuple[int, ...],
        include_future_visual_latent: bool = True,
    ) -> dict[str, Any]:
        """Validate a batch and execute it in the isolated server."""

        primary, wrist, states, tasks, seed_batch = validate_cosmos_value_batch(
            primary_images,
            wrist_images,
            proprios,
            task_descriptions,
            seeds,
        )
        return self._rpc(
            "predict_batch",
            {
                "primary_images": primary,
                "wrist_images": wrist,
                "proprios": states,
                "task_descriptions": tasks,
                "seeds": seed_batch,
                "include_future_visual_latent": include_future_visual_latent,
            },
        )

    def predict_world_pilot_batch(
        self,
        *,
        primary_images: np.ndarray,
        wrist_images: np.ndarray,
        proprios: np.ndarray,
        task_descriptions: list[str] | tuple[str, ...],
        seeds: np.ndarray | list[int] | tuple[int, ...],
    ) -> dict[str, Any]:
        """Request paired future latent/actions without a value response."""

        primary, wrist, states, tasks, seed_batch = validate_cosmos_value_batch(
            primary_images,
            wrist_images,
            proprios,
            task_descriptions,
            seeds,
        )
        return self._rpc(
            "predict_world_pilot_batch",
            {
                "primary_images": primary,
                "wrist_images": wrist,
                "proprios": states,
                "task_descriptions": tasks,
                "seeds": seed_batch,
            },
        )

    def close(self, *, graceful: bool = True) -> dict[str, Any]:
        """Stop the child and remove its private IPC directory."""

        process = self._process
        connection = self._connection
        result: dict[str, Any] = {"shutdown": True, "was_ready": False}
        if process is not None:
            result["pid"] = process.pid
            result["was_ready"] = self.ready
        if graceful and connection is not None and process is not None:
            try:
                result.update(self._rpc("shutdown"))
            except RuntimeError as exc:
                result["graceful_error"] = str(exc)
        if connection is not None:
            connection.close()
        if process is not None and process.poll() is None:
            try:
                process.wait(timeout=30 if graceful else 1)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
        if self._log_handle is not None:
            self._log_handle.close()
        if self._runtime_dir is not None and self._runtime_dir.is_dir():
            shutil.rmtree(self._runtime_dir)
        self._process = None
        self._connection = None
        self._runtime_dir = None
        self._log_path = None
        self._log_handle = None
        self._runtime_health = None
        return result


__all__ = ["CosmosValueSubprocessClient"]
