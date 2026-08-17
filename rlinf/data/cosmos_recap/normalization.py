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

"""OpenPI-compatible normalization statistics for LeRobot v3 datasets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

NORM_STATS_SCHEMA_VERSION = "rlinf.cosmos-recap.lerobot-v3-norm-stats.v1"


def lerobot_v3_fingerprint(dataset_dir: str | Path) -> str:
    """Hash LeRobot v3 metadata and data-shard identities."""

    dataset_dir = Path(dataset_dir).expanduser().resolve()
    digest = hashlib.sha256()
    metadata_paths = [
        dataset_dir / "meta" / "info.json",
        dataset_dir / "meta" / "tasks.parquet",
        *sorted((dataset_dir / "meta" / "episodes").glob("chunk-*/*.parquet")),
    ]
    for path in metadata_paths:
        if not path.is_file():
            raise FileNotFoundError(f"Required LeRobot v3 metadata is missing: {path}")
        relative = path.relative_to(dataset_dir).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(path.read_bytes())
    for path in sorted((dataset_dir / "data").glob("chunk-*/*.parquet")):
        relative = path.relative_to(dataset_dir).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(str(path.stat().st_size).encode("ascii"))
    return digest.hexdigest()


def _normalize_task_indices(task_indices) -> tuple[int, ...] | None:
    if task_indices is None:
        return None
    normalized = tuple(sorted({int(index) for index in task_indices}))
    if not normalized:
        raise ValueError("task_indices must contain at least one task")
    if normalized[0] < 0:
        raise ValueError("task_indices must be non-negative")
    return normalized


def _summarize(values: np.ndarray) -> dict[str, list[float]]:
    return {
        "mean": values.mean(axis=0, dtype=np.float64).tolist(),
        "std": values.std(axis=0, dtype=np.float64).tolist(),
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
    }


def compute_lerobot_v3_norm_stats(
    dataset_dir: str | Path,
    *,
    task_indices=None,
) -> dict[str, Any]:
    """Compute exact OpenPI q01/q99 statistics from LeRobot v3 Parquet data.

    Args:
        dataset_dir: One suite root, for example ``LIBERO_LeRobot_v3/libero_10``.
        task_indices: Optional subset of source task ids.

    Returns:
        JSON-serializable statistics containing ``norm_stats.state`` and
        ``norm_stats.actions`` in the format consumed by OpenPI.
    """

    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - dependency error is explicit
        raise ImportError(
            "pyarrow is required to compute LeRobot v3 statistics"
        ) from exc

    root = Path(dataset_dir).expanduser().resolve()
    info_path = root / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"LeRobot v3 info.json is missing: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    selected_tasks = _normalize_task_indices(task_indices)
    available_tasks = set(range(int(info["total_tasks"])))
    if selected_tasks is not None:
        unknown = set(selected_tasks) - available_tasks
        if unknown:
            raise ValueError(f"Unknown task indices: {sorted(unknown)}")

    state_chunks: list[np.ndarray] = []
    action_chunks: list[np.ndarray] = []
    episode_ids: set[int] = set()
    data_paths = sorted((root / "data").glob("chunk-*/*.parquet"))
    if not data_paths:
        raise FileNotFoundError(
            f"No LeRobot v3 Parquet shards found below {root / 'data'}"
        )
    for path in data_paths:
        columns = ["observation.state", "action", "episode_index", "task_index"]
        table = pq.read_table(path, columns=columns)
        if selected_tasks is not None:
            mask = pc.is_in(
                table["task_index"],
                value_set=pa.array(selected_tasks, type=table["task_index"].type),
            )
            table = table.filter(mask)
        if table.num_rows == 0:
            continue
        states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        if states.ndim != 2 or states.shape[1] != 8:
            raise ValueError(
                f"Expected state shape [N, 8] in {path}, got {states.shape}"
            )
        if actions.ndim != 2 or actions.shape[1] != 7:
            raise ValueError(
                f"Expected action shape [N, 7] in {path}, got {actions.shape}"
            )
        state_chunks.append(states)
        action_chunks.append(actions)
        episode_ids.update(int(index) for index in table["episode_index"].to_pylist())

    if not state_chunks:
        raise ValueError("No transitions matched the requested task indices")
    states = np.concatenate(state_chunks, axis=0)
    actions = np.concatenate(action_chunks, axis=0)
    return {
        "schema_version": NORM_STATS_SCHEMA_VERSION,
        "dataset_fingerprint": lerobot_v3_fingerprint(root),
        "dataset_path": str(root),
        "task_indices": list(selected_tasks) if selected_tasks is not None else None,
        "num_transitions": int(states.shape[0]),
        "num_trajectories": len(episode_ids),
        "norm_stats": {
            "state": _summarize(states),
            "actions": _summarize(actions),
        },
    }


__all__ = [
    "NORM_STATS_SCHEMA_VERSION",
    "compute_lerobot_v3_norm_stats",
    "lerobot_v3_fingerprint",
]
