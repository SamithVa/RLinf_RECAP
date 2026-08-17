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

"""Deterministic four-suite LIBERO few-shot data for PI0.5 SFT.

This module deliberately supports only LIBERO-Spatial, LIBERO-Object,
LIBERO-Goal, and LIBERO-10. LIBERO-90 is outside the experiment contract and
is rejected before any of its metadata is read.
"""

from __future__ import annotations

import bisect
import hashlib
import json
from collections import OrderedDict, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .contracts import LIBERO_SUITES, LeRobotV3Episode, read_lerobot_v3_episodes
from .lerobot_io import PackedLeRobotV3FrameReader
from .normalization import lerobot_v3_fingerprint

FEWSHOT_SCHEMA_VERSION = "rlinf.cosmos-recap.libero-fewshot.v1"
FEWSHOT_NORM_SCHEMA_VERSION = "rlinf.cosmos-recap.libero-fewshot-norm.v1"


def _mapping_to_dict(mapping: Mapping[str, Any] | Any) -> dict[str, Any]:
    if not hasattr(mapping, "items"):
        raise TypeError(f"Expected a mapping, got {type(mapping).__name__}")
    return {str(key): value for key, value in mapping.items()}


def validate_fewshot_suite_config(
    suites: Mapping[str, Any] | Any,
) -> dict[str, int]:
    """Validate and normalize the explicit per-suite episode counts."""

    suites = _mapping_to_dict(suites)
    expected = set(LIBERO_SUITES)
    actual = set(suites)
    if actual != expected:
        missing = sorted(expected - actual)
        unsupported = sorted(actual - expected)
        raise ValueError(
            "Few-shot suites must be exactly "
            f"{list(LIBERO_SUITES)}; missing={missing}, unsupported={unsupported}. "
            "libero_90 is intentionally unsupported."
        )

    counts: dict[str, int] = {}
    for suite in LIBERO_SUITES:
        suite_config = suites[suite]
        if not hasattr(suite_config, "get"):
            raise TypeError(f"Configuration for {suite} must be a mapping")
        value = suite_config.get("episodes_per_task")
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(
                f"{suite}.episodes_per_task must be an integer, got {value!r}"
            )
        if value < 1:
            raise ValueError(f"{suite}.episodes_per_task must be positive, got {value}")
        counts[suite] = value
    return counts


def _selection_seed(seed: int, suite: str, task_id: int) -> int:
    digest = hashlib.sha256(f"{seed}:{suite}:{task_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="little", signed=False)


def select_fewshot_episode_ids(
    episodes: Sequence[LeRobotV3Episode],
    *,
    suite: str,
    episodes_per_task: int,
    seed: int,
    excluded_episode_ids: Sequence[int] = (),
) -> dict[int, list[int]]:
    """Select a deterministic, task-balanced episode subset for one suite.

    Exclusions are applied after reproducing the seeded base selection. This
    preserves every originally selected, valid episode and deterministically
    replaces only excluded selections from the same task.
    """

    if suite not in LIBERO_SUITES:
        raise ValueError(
            f"Unsupported LIBERO suite {suite!r}; libero_90 is intentionally excluded"
        )
    if isinstance(episodes_per_task, bool) or not isinstance(episodes_per_task, int):
        raise TypeError("episodes_per_task must be an integer")
    if episodes_per_task < 1:
        raise ValueError("episodes_per_task must be positive")

    excluded_ids: set[int] = set()
    for episode_id in excluded_episode_ids:
        if isinstance(episode_id, bool) or not isinstance(episode_id, int):
            raise TypeError("excluded episode ids must be integers")
        if episode_id < 0:
            raise ValueError("excluded episode ids must be non-negative")
        excluded_ids.add(episode_id)

    by_task: dict[int, list[int]] = defaultdict(list)
    seen_episode_ids: set[int] = set()
    for episode in episodes:
        if episode.suite != suite:
            raise ValueError(
                f"Episode {episode.episode_index} belongs to {episode.suite}, not {suite}"
            )
        if episode.episode_index in seen_episode_ids:
            raise ValueError(
                f"Duplicate episode index in {suite}: {episode.episode_index}"
            )
        seen_episode_ids.add(episode.episode_index)
        by_task[episode.task_id].append(episode.episode_index)

    unknown_excluded_ids = excluded_ids - seen_episode_ids
    if unknown_excluded_ids:
        raise ValueError(
            f"Excluded episode ids do not exist in {suite}: "
            f"{sorted(unknown_excluded_ids)}"
        )

    if len(by_task) != 10:
        raise ValueError(f"{suite} must contain exactly 10 tasks, got {len(by_task)}")

    selected: dict[int, list[int]] = {}
    for task_id in sorted(by_task):
        candidates = np.asarray(sorted(by_task[task_id]), dtype=np.int64)
        eligible_count = sum(
            int(episode_id) not in excluded_ids for episode_id in candidates
        )
        if eligible_count < episodes_per_task:
            raise ValueError(
                f"{suite} task {task_id} has only {eligible_count} eligible episodes; "
                f"requested {episodes_per_task}"
            )
        rng = np.random.default_rng(_selection_seed(seed, suite, task_id))
        base_chosen = [
            int(value)
            for value in rng.choice(
                candidates, size=episodes_per_task, replace=False
            ).tolist()
        ]
        chosen = [
            episode_id
            for episode_id in base_chosen
            if episode_id not in excluded_ids
        ]
        replacement_count = episodes_per_task - len(chosen)
        if replacement_count:
            replacement_candidates = np.asarray(
                [
                    int(episode_id)
                    for episode_id in candidates
                    if int(episode_id) not in excluded_ids
                    and int(episode_id) not in base_chosen
                ],
                dtype=np.int64,
            )
            replacements = rng.choice(
                replacement_candidates,
                size=replacement_count,
                replace=False,
            )
            chosen.extend(int(value) for value in replacements.tolist())
        selected[task_id] = sorted(chosen)
    return selected


def _excluded_episode_ids_by_suite(
    value: Mapping[str, Any] | Any | None,
) -> dict[str, list[int]]:
    """Validate explicit episode exclusions and fill omitted suites with lists."""

    if value is None:
        value = {}
    exclusions = _mapping_to_dict(value)
    unsupported = sorted(set(exclusions) - set(LIBERO_SUITES))
    if unsupported:
        raise ValueError(f"Unsupported exclusion suites: {unsupported}")

    normalized: dict[str, list[int]] = {}
    for suite in LIBERO_SUITES:
        episode_ids = exclusions.get(suite, ())
        if isinstance(episode_ids, (str, bytes)) or not isinstance(
            episode_ids, Sequence
        ):
            raise TypeError(f"Excluded episode ids for {suite} must be a sequence")
        normalized_ids: list[int] = []
        for episode_id in episode_ids:
            if isinstance(episode_id, bool) or not isinstance(episode_id, int):
                raise TypeError(f"Excluded episode ids for {suite} must be integers")
            if episode_id < 0:
                raise ValueError(
                    f"Excluded episode ids for {suite} must be non-negative"
                )
            normalized_ids.append(episode_id)
        if len(set(normalized_ids)) != len(normalized_ids):
            raise ValueError(f"Duplicate excluded episode ids for {suite}")
        normalized[suite] = sorted(normalized_ids)
    return normalized


def _summarize(values: np.ndarray) -> dict[str, list[float]]:
    return {
        "mean": values.mean(axis=0, dtype=np.float64).tolist(),
        "std": values.std(axis=0, dtype=np.float64).tolist(),
        "q01": np.quantile(values, 0.01, axis=0).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).tolist(),
    }


def _validate_libero_gripper_contract(
    states: np.ndarray, actions: np.ndarray
) -> None:
    """Validate the local LeRobot gripper convention used by PI0.5 SFT.

    The NVIDIA LIBERO-v3 conversion stores a binary action where ``1`` means
    open and ``0`` means closed. Its 8D state stores the two opposing gripper
    joint positions, so an open gripper has a larger ``state[6] - state[7]``
    aperture. Evaluation converts this binary coordinate to LIBERO's signed
    command only after OpenPI action unnormalization.
    """
    gripper_actions = actions[:, -1]
    is_closed = np.isclose(gripper_actions, 0.0, atol=1e-6)
    is_open = np.isclose(gripper_actions, 1.0, atol=1e-6)
    if not np.all(is_closed | is_open):
        unexpected = np.unique(gripper_actions[~(is_closed | is_open)])[:5]
        raise ValueError(
            "Few-shot LIBERO gripper actions must be binary 0/1; "
            f"found {unexpected.tolist()}."
        )
    if not np.any(is_closed) or not np.any(is_open):
        raise ValueError(
            "Few-shot LIBERO data must contain both open and closed gripper labels."
        )

    aperture = states[:, 6] - states[:, 7]
    open_aperture = float(aperture[is_open].mean())
    closed_aperture = float(aperture[is_closed].mean())
    if open_aperture <= closed_aperture:
        raise ValueError(
            "Few-shot LIBERO gripper semantics are reversed or ambiguous: "
            f"label-1 aperture={open_aperture:.6f}, "
            f"label-0 aperture={closed_aperture:.6f}."
        )


def _read_selected_arrays(
    dataset_root: Path,
    selected_by_suite: Mapping[str, set[int]],
) -> tuple[
    np.ndarray, np.ndarray, dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]
]:
    try:
        import pyarrow as pa
        import pyarrow.compute as pc
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - explicit runtime dependency
        raise ImportError("pyarrow is required for LIBERO few-shot SFT") from exc

    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    episode_chunks: dict[
        tuple[str, int], list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    ] = defaultdict(list)

    for suite in LIBERO_SUITES:
        selected_ids = selected_by_suite[suite]
        suite_root = dataset_root / suite
        paths = sorted((suite_root / "data").glob("chunk-*/*.parquet"))
        if not paths:
            raise FileNotFoundError(f"No data shards found below {suite_root / 'data'}")
        for path in paths:
            table = pq.read_table(
                path,
                columns=[
                    "episode_index",
                    "frame_index",
                    "observation.state",
                    "action",
                ],
            )
            mask = pc.is_in(
                table["episode_index"],
                value_set=pa.array(
                    sorted(selected_ids), type=table["episode_index"].type
                ),
            )
            table = table.filter(mask)
            if table.num_rows == 0:
                continue
            episode_ids = np.asarray(table["episode_index"].to_pylist(), dtype=np.int64)
            frame_ids = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
            states = np.asarray(
                table["observation.state"].to_pylist(), dtype=np.float32
            )
            actions = np.asarray(table["action"].to_pylist(), dtype=np.float32)
            if states.ndim != 2 or states.shape[1] != 8:
                raise ValueError(
                    f"Expected [N, 8] states in {path}, got {states.shape}"
                )
            if actions.ndim != 2 or actions.shape[1] != 7:
                raise ValueError(
                    f"Expected [N, 7] actions in {path}, got {actions.shape}"
                )
            if not np.isfinite(states).all() or not np.isfinite(actions).all():
                raise ValueError(f"Non-finite state/action values in {path}")
            all_states.append(states)
            all_actions.append(actions)
            for episode_id in np.unique(episode_ids):
                row_mask = episode_ids == episode_id
                episode_chunks[(suite, int(episode_id))].append(
                    (frame_ids[row_mask], states[row_mask], actions[row_mask])
                )

    missing = {
        (suite, episode_id)
        for suite, selected_ids in selected_by_suite.items()
        for episode_id in selected_ids
        if (suite, episode_id) not in episode_chunks
    }
    if missing:
        raise ValueError(
            f"Selected episodes missing from data shards: {sorted(missing)}"
        )

    episode_arrays: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for key, chunks in episode_chunks.items():
        frame_ids = np.concatenate([chunk[0] for chunk in chunks])
        states = np.concatenate([chunk[1] for chunk in chunks])
        actions = np.concatenate([chunk[2] for chunk in chunks])
        order = np.argsort(frame_ids, kind="stable")
        frame_ids = frame_ids[order]
        if not np.array_equal(frame_ids, np.arange(frame_ids.size, dtype=np.int64)):
            raise ValueError(f"Episode frames are not contiguous: {key}")
        episode_arrays[key] = (
            np.ascontiguousarray(states[order]),
            np.ascontiguousarray(actions[order]),
        )

    states = np.concatenate(all_states, axis=0)
    actions = np.concatenate(all_actions, axis=0)
    _validate_libero_gripper_contract(states, actions)
    return states, actions, episode_arrays


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _check_existing_json(
    path: Path, expected: Mapping[str, Any], overwrite: bool
) -> bool:
    if not path.exists():
        return False
    try:
        actual = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        if overwrite:
            return False
        raise ValueError(f"Existing few-shot asset is unreadable: {path}") from exc
    if actual == expected:
        return True
    if not overwrite:
        raise ValueError(
            f"Existing few-shot asset does not match the requested selection: {path}. "
            "Use a new assets directory or explicitly set overwrite=true."
        )
    return False


def prepare_libero_fewshot_assets(
    dataset_root: str | Path,
    config: Mapping[str, Any] | Any,
) -> dict[str, Any]:
    """Select episodes and write a manifest plus selection-only norm stats."""

    dataset_root = Path(dataset_root).expanduser().resolve()
    config = _mapping_to_dict(config)
    if config.get("selection_mode") != "per_task":
        raise ValueError("few_shot.selection_mode must be 'per_task'")
    seed = int(config.get("seed", 42))
    if seed < 0:
        raise ValueError("few_shot.seed must be non-negative")
    counts = validate_fewshot_suite_config(config.get("suites", {}))
    exclusions = _excluded_episode_ids_by_suite(
        config.get("excluded_episode_ids", {})
    )
    manifest_path = Path(config["manifest_path"]).expanduser().resolve()
    norm_stats_path = Path(config["norm_stats_path"]).expanduser().resolve()
    if norm_stats_path.name != "norm_stats.json":
        raise ValueError("few_shot.norm_stats_path must end with norm_stats.json")
    norm_manifest_path = norm_stats_path.with_name("norm_stats.manifest.json")
    overwrite = bool(config.get("overwrite", False))

    suite_episodes: dict[str, list[LeRobotV3Episode]] = {}
    selected_by_suite: dict[str, set[int]] = {}
    suite_payloads: dict[str, Any] = {}
    source_fingerprints: dict[str, str] = {}
    for suite in LIBERO_SUITES:
        suite_root = dataset_root / suite
        episodes = read_lerobot_v3_episodes(suite_root)
        selected_by_task = select_fewshot_episode_ids(
            episodes,
            suite=suite,
            episodes_per_task=counts[suite],
            seed=seed,
            excluded_episode_ids=exclusions[suite],
        )
        selected_ids = {
            episode_id
            for episode_ids in selected_by_task.values()
            for episode_id in episode_ids
        }
        selected_episodes = [
            episode for episode in episodes if episode.episode_index in selected_ids
        ]
        suite_episodes[suite] = selected_episodes
        selected_by_suite[suite] = selected_ids
        source_fingerprints[suite] = lerobot_v3_fingerprint(suite_root)
        suite_payloads[suite] = {
            "episodes_per_task": counts[suite],
            "excluded_episode_ids": exclusions[suite],
            "available_episodes": len(episodes),
            "selected_episode_count": len(selected_episodes),
            "selected_frame_count": sum(
                episode.length for episode in selected_episodes
            ),
            "source_fingerprint": source_fingerprints[suite],
            "tasks": {
                str(task_id): {
                    "episode_ids": episode_ids,
                    "episode_count": len(episode_ids),
                }
                for task_id, episode_ids in selected_by_task.items()
            },
        }

    canonical_selection = {
        "seed": seed,
        "selection_mode": "per_task",
        "source_fingerprints": source_fingerprints,
        "suites": suite_payloads,
    }
    selection_fingerprint = hashlib.sha256(
        json.dumps(canonical_selection, sort_keys=True).encode("utf-8")
    ).hexdigest()
    manifest = {
        "schema_version": FEWSHOT_SCHEMA_VERSION,
        "dataset_root": str(dataset_root),
        "seed": seed,
        "selection_mode": "per_task",
        "excluded_suites": ["libero_90"],
        "selection_fingerprint": selection_fingerprint,
        "selected_episode_count": sum(
            payload["selected_episode_count"] for payload in suite_payloads.values()
        ),
        "selected_frame_count": sum(
            payload["selected_frame_count"] for payload in suite_payloads.values()
        ),
        "suites": suite_payloads,
    }

    states, actions, _ = _read_selected_arrays(dataset_root, selected_by_suite)
    if states.shape[0] != manifest["selected_frame_count"]:
        raise ValueError(
            "Selected frame count mismatch between metadata and Parquet data: "
            f"{manifest['selected_frame_count']} != {states.shape[0]}"
        )
    norm_stats = {
        "norm_stats": {
            "state": _summarize(states),
            "actions": _summarize(actions),
        }
    }
    norm_manifest = {
        "schema_version": FEWSHOT_NORM_SCHEMA_VERSION,
        "selection_fingerprint": selection_fingerprint,
        "selected_episode_count": manifest["selected_episode_count"],
        "selected_frame_count": manifest["selected_frame_count"],
        "state_dim": int(states.shape[1]),
        "action_dim": int(actions.shape[1]),
        "manifest_path": str(manifest_path),
    }

    assets = (
        (manifest_path, manifest),
        (norm_stats_path, norm_stats),
        (norm_manifest_path, norm_manifest),
    )
    for path, payload in assets:
        if not _check_existing_json(path, payload, overwrite):
            _atomic_write_json(path, payload)
    return manifest


def load_libero_fewshot_manifest(
    manifest_path: str | Path,
    *,
    dataset_root: str | Path,
    config: Mapping[str, Any] | Any,
) -> dict[str, Any]:
    """Load a prepared manifest and ensure it matches the active config."""

    path = Path(manifest_path).expanduser().resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != FEWSHOT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported few-shot manifest schema: {path}")
    if Path(manifest["dataset_root"]).resolve() != Path(dataset_root).resolve():
        raise ValueError("Few-shot manifest dataset_root does not match the config")
    config = _mapping_to_dict(config)
    counts = validate_fewshot_suite_config(config.get("suites", {}))
    exclusions = _excluded_episode_ids_by_suite(
        config.get("excluded_episode_ids", {})
    )
    if manifest.get("selection_mode") != config.get("selection_mode"):
        raise ValueError("Few-shot manifest selection_mode does not match the config")
    if int(manifest.get("seed", -1)) != int(config.get("seed", 42)):
        raise ValueError("Few-shot manifest seed does not match the config")
    for suite, count in counts.items():
        if int(manifest["suites"][suite]["episodes_per_task"]) != count:
            raise ValueError(
                f"Few-shot manifest episode count does not match {suite} config"
            )
        if manifest["suites"][suite].get("excluded_episode_ids", []) != exclusions[
            suite
        ]:
            raise ValueError(
                f"Few-shot manifest exclusions do not match {suite} config"
            )
    if manifest.get("excluded_suites") != ["libero_90"]:
        raise ValueError("Few-shot manifest must explicitly exclude libero_90")
    return manifest


class LiberoV3FewShotDataset:
    """Frame dataset over a prepared, task-balanced four-suite subset."""

    def __init__(
        self,
        *,
        dataset_root: str | Path,
        manifest: Mapping[str, Any],
        action_horizon: int,
        max_open_files: int = 2,
    ) -> None:
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.action_horizon = int(action_horizon)
        self.max_open_files = int(max_open_files)
        if self.action_horizon < 1:
            raise ValueError("action_horizon must be positive")
        if self.max_open_files < 1:
            raise ValueError("max_open_files must be positive")

        selected_by_suite: dict[str, set[int]] = {}
        episodes: list[LeRobotV3Episode] = []
        for suite in LIBERO_SUITES:
            selected_ids = {
                int(episode_id)
                for task in manifest["suites"][suite]["tasks"].values()
                for episode_id in task["episode_ids"]
            }
            selected_by_suite[suite] = selected_ids
            suite_episodes = read_lerobot_v3_episodes(self.dataset_root / suite)
            episodes.extend(
                episode
                for episode in suite_episodes
                if episode.episode_index in selected_ids
            )
        self.episodes = tuple(episodes)
        if len(self.episodes) != int(manifest["selected_episode_count"]):
            raise ValueError("Few-shot dataset episode count does not match manifest")
        self._cumulative_frames = np.cumsum(
            [episode.length for episode in self.episodes], dtype=np.int64
        )
        if int(self._cumulative_frames[-1]) != int(manifest["selected_frame_count"]):
            raise ValueError("Few-shot dataset frame count does not match manifest")

        _, _, self._episode_arrays = _read_selected_arrays(
            self.dataset_root, selected_by_suite
        )
        for episode in self.episodes:
            states, actions = self._episode_arrays[
                (episode.suite, episode.episode_index)
            ]
            if states.shape[0] != episode.length or actions.shape[0] != episode.length:
                raise ValueError(
                    f"Episode length mismatch for {episode.suite}/{episode.episode_index}"
                )
        self._frame_readers: OrderedDict[str, PackedLeRobotV3FrameReader] = (
            OrderedDict()
        )

    def __len__(self) -> int:
        return int(self._cumulative_frames[-1])

    def _resolve_index(self, index: int) -> tuple[LeRobotV3Episode, int]:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        episode_position = bisect.bisect_right(self._cumulative_frames, index)
        start = (
            0
            if episode_position == 0
            else int(self._cumulative_frames[episode_position - 1])
        )
        return self.episodes[episode_position], index - start

    def _frame_reader(self, suite: str) -> PackedLeRobotV3FrameReader:
        reader = self._frame_readers.pop(suite, None)
        if reader is None:
            reader = PackedLeRobotV3FrameReader(
                self.dataset_root / suite,
                max_open_files=self.max_open_files,
            )
        self._frame_readers[suite] = reader
        return reader

    def __getitem__(self, index: int) -> dict[str, Any]:
        episode, frame_index = self._resolve_index(int(index))
        states, actions = self._episode_arrays[(episode.suite, episode.episode_index)]
        stop = min(frame_index + self.action_horizon, episode.length)
        action_chunk = actions[frame_index:stop]
        if action_chunk.shape[0] < self.action_horizon:
            action_chunk = np.concatenate(
                (
                    action_chunk,
                    np.repeat(
                        action_chunk[-1:],
                        self.action_horizon - action_chunk.shape[0],
                        axis=0,
                    ),
                ),
                axis=0,
            )
        reader = self._frame_reader(episode.suite)
        return {
            "image": reader.read(episode, frame_index, "primary"),
            "wrist_image": reader.read(episode, frame_index, "wrist"),
            "state": np.ascontiguousarray(states[frame_index]),
            "actions": np.ascontiguousarray(action_chunk),
            "prompt": episode.task_description,
        }

    def close(self) -> None:
        for reader in self._frame_readers.values():
            reader.close()
        self._frame_readers.clear()

    def __getstate__(self):
        self.close()
        state = self.__dict__.copy()
        state["_frame_readers"] = OrderedDict()
        return state

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def build_openpi_libero_fewshot_dataloader(
    cfg: Any,
    *,
    world_size: int,
    rank: int,
) -> tuple[Any, Any]:
    """Build the OpenPI PyTorch dataloader for the dedicated few-shot worker."""

    import openpi.training.data_loader as openpi_data_loader
    import openpi.transforms as transforms
    import torch

    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    data_cfg = cfg.data
    fewshot_cfg = data_cfg.few_shot
    dataset_root = Path(data_cfg.train_data_paths).expanduser().resolve()
    manifest = load_libero_fewshot_manifest(
        fewshot_cfg.manifest_path,
        dataset_root=dataset_root,
        config=fewshot_cfg,
    )
    first_suite_path = dataset_root / LIBERO_SUITES[0]
    openpi_config = get_openpi_config(
        cfg.actor.model.openpi.config_name,
        model_path=cfg.actor.model.model_path,
        batch_size=cfg.actor.micro_batch_size * world_size,
        repo_id=str(first_suite_path),
        data_kwargs=cfg.actor.model.get("openpi_data"),
    )
    openpi_data_config = openpi_config.data.create(
        openpi_config.assets_dirs, openpi_config.model
    )
    if openpi_data_config.norm_stats is None:
        raise ValueError("Few-shot OpenPI normalization statistics were not loaded")

    base_dataset = LiberoV3FewShotDataset(
        dataset_root=dataset_root,
        manifest=manifest,
        action_horizon=openpi_config.model.action_horizon,
        max_open_files=int(fewshot_cfg.get("max_open_files", 2)),
    )
    transformed_dataset = openpi_data_loader.TransformedDataset(
        base_dataset,
        [
            *openpi_data_config.repack_transforms.inputs,
            *openpi_data_config.data_transforms.inputs,
            transforms.Normalize(
                openpi_data_config.norm_stats,
                use_quantiles=openpi_data_config.use_quantile_norm,
            ),
            *openpi_data_config.model_transforms.inputs,
        ],
    )

    sampler = None
    if torch.distributed.is_initialized():
        sampler = torch.utils.data.distributed.DistributedSampler(
            transformed_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=int(fewshot_cfg.seed),
            drop_last=True,
        )
    torch_loader = openpi_data_loader.TorchDataLoader(
        transformed_dataset,
        local_batch_size=int(cfg.actor.micro_batch_size),
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=int(data_cfg.get("num_workers", 0)),
        seed=int(fewshot_cfg.seed),
        framework="pytorch",
    )
    loader = openpi_data_loader.DataLoaderImpl(openpi_data_config, torch_loader)
    return loader, openpi_data_config


__all__ = [
    "FEWSHOT_NORM_SCHEMA_VERSION",
    "FEWSHOT_SCHEMA_VERSION",
    "LiberoV3FewShotDataset",
    "build_openpi_libero_fewshot_dataloader",
    "load_libero_fewshot_manifest",
    "prepare_libero_fewshot_assets",
    "select_fewshot_episode_ids",
    "validate_fewshot_suite_config",
]
