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

"""Identity and task contracts for NVIDIA LIBERO datasets.

The Cosmos rollout dataset and the LeRobot dataset assign unrelated numeric
task identifiers. Joining them by integer id silently attaches values or RECAP
labels to the wrong language task. This module deliberately makes normalized
task text the join key and retains source ids only as provenance.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

LIBERO_SUITES = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
)

# The released LeRobot LIBERO-10 task table is ordered by dataset task index,
# while the standard LIBERO benchmark follows the benchmark task order.  Keep
# the text mapping in one dependency-free place so cache provenance never
# silently treats those two numeric namespaces as interchangeable.
LIBERO10_BENCHMARK_TASK_DESCRIPTIONS = (
    "put both the alphabet soup and the tomato sauce in the basket",
    "put both the cream cheese box and the butter in the basket",
    "turn on the stove and put the moka pot on it",
    "put the black bowl in the bottom drawer of the cabinet and close it",
    "put the white mug on the left plate and put the yellow and white mug on the right plate",
    "pick up the book and place it in the back compartment of the caddy",
    "put the white mug on the plate and put the chocolate pudding to the right of the plate",
    "put both the alphabet soup and the cream cheese box in the basket",
    "put both moka pots on the stove",
    "put the yellow and white mug in the microwave and close it",
)

_COSMOS_EPISODE_PATTERN = re.compile(
    r"^episode_data--suite=(?P<suite>.+?)--.+?--task=(?P<task_id>\d+)"
    r"--ep=(?P<episode_id>\d+)--success=(?P<success>True|False)"
    r"--regen_demo\.hdf5$"
)
_NON_ALNUM_PATTERN = re.compile(r"[^a-z0-9]+")


@dataclass(frozen=True)
class CosmosEpisodeIdentity:
    """Identity encoded in a Cosmos rollout filename."""

    suite: str
    task_id: int
    episode_id: int
    success: bool


@dataclass(frozen=True)
class LiberoTaskMapping:
    """One language task and its ids in the two source datasets."""

    suite: str
    description: str
    normalized_description: str
    cosmos_task_id: int
    lerobot_task_id: int

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""

        return asdict(self)


@dataclass(frozen=True)
class LeRobotV3Episode:
    """One episode's stable identity and packed-file locations in LeRobot v3."""

    suite: str
    episode_index: int
    length: int
    task_id: int
    task_description: str
    data_path: Path
    dataset_from_index: int
    dataset_to_index: int
    primary_video_path: Path
    primary_from_timestamp: float
    primary_to_timestamp: float
    wrist_video_path: Path
    wrist_from_timestamp: float
    wrist_to_timestamp: float

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""

        payload = asdict(self)
        for key in ("data_path", "primary_video_path", "wrist_video_path"):
            payload[key] = str(payload[key])
        return payload


def normalize_task_description(description: str) -> str:
    """Normalize a task description for cross-dataset identity matching.

    Args:
        description: Natural-language LIBERO task description.

    Returns:
        Lowercase ASCII-alphanumeric words separated by one space.
    """

    normalized = unicodedata.normalize("NFKC", str(description)).casefold()
    return _NON_ALNUM_PATTERN.sub(" ", normalized).strip()


LIBERO10_BENCHMARK_ID_BY_DESCRIPTION = {
    normalize_task_description(description): index
    for index, description in enumerate(LIBERO10_BENCHMARK_TASK_DESCRIPTIONS)
}


def libero10_benchmark_task_id(description: str) -> int:
    """Return the standard LIBERO-10 id for an exact language task.

    Args:
        description: LIBERO language instruction from either dataset.

    Returns:
        The benchmark task id in the standard ``libero_10`` ordering.

    Raises:
        ValueError: If the description is not one of the ten LIBERO-10 tasks.
    """

    normalized = normalize_task_description(description)
    try:
        return LIBERO10_BENCHMARK_ID_BY_DESCRIPTION[normalized]
    except KeyError as error:
        raise ValueError(
            "Unknown LIBERO-10 task description; cannot derive benchmark id: "
            f"{description!r}"
        ) from error


def parse_cosmos_episode_filename(path: str | Path) -> CosmosEpisodeIdentity:
    """Parse suite, task, episode, and outcome from a rollout filename.

    Args:
        path: HDF5 rollout path or basename.

    Returns:
        Parsed immutable episode identity.

    Raises:
        ValueError: If the filename does not follow the released dataset schema.
    """

    name = Path(path).name
    match = _COSMOS_EPISODE_PATTERN.fullmatch(name)
    if match is None:
        raise ValueError(f"Unsupported Cosmos episode filename: {name}")
    return CosmosEpisodeIdentity(
        suite=match.group("suite"),
        task_id=int(match.group("task_id")),
        episode_id=int(match.group("episode_id")),
        success=match.group("success") == "True",
    )


def _resolve_cosmos_episode_dir(path: str | Path) -> Path:
    root = Path(path).expanduser().resolve()
    episode_dir = root / "all_episodes" if (root / "all_episodes").is_dir() else root
    if not episode_dir.is_dir():
        raise FileNotFoundError(
            f"Cosmos episode directory does not exist: {episode_dir}"
        )
    return episode_dir


def _read_cosmos_tasks(
    path: str | Path,
    suites: tuple[str, ...],
) -> dict[tuple[str, str], tuple[int, str]]:
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - dependency error is explicit
        raise ImportError("h5py is required to inspect Cosmos rollout tasks") from exc

    episode_dir = _resolve_cosmos_episode_dir(path)
    requested = set(suites)
    by_source_id: dict[tuple[str, int], str] = {}
    for episode_path in sorted(episode_dir.glob("*.hdf5")):
        identity = parse_cosmos_episode_filename(episode_path)
        if identity.suite not in requested:
            continue
        source_key = (identity.suite, identity.task_id)
        with h5py.File(episode_path, "r") as episode:
            raw_description = episode.attrs.get("task_description")
        if raw_description is None:
            raise ValueError(f"task_description is missing from {episode_path}")
        if isinstance(raw_description, bytes):
            raw_description = raw_description.decode("utf-8")
        description = str(raw_description).strip()
        previous = by_source_id.setdefault(source_key, description)
        if normalize_task_description(previous) != normalize_task_description(
            description
        ):
            raise ValueError(
                "Cosmos task id has inconsistent descriptions: "
                f"{source_key}: {previous!r} vs {description!r}"
            )

    tasks: dict[tuple[str, str], tuple[int, str]] = {}
    for (suite, task_id), description in by_source_id.items():
        normalized = normalize_task_description(description)
        key = (suite, normalized)
        if key in tasks:
            raise ValueError(f"Duplicate normalized Cosmos task description: {key}")
        tasks[key] = (task_id, description)
    return tasks


def _task_description_column(column_names: list[str]) -> str:
    for candidate in ("task", "description", "__index_level_0__"):
        if candidate in column_names:
            return candidate
    candidates = [name for name in column_names if name != "task_index"]
    if len(candidates) != 1:
        raise ValueError(
            "Cannot identify the task-description column in tasks.parquet: "
            f"{column_names}"
        )
    return candidates[0]


def _read_lerobot_tasks(
    path: str | Path,
    suites: tuple[str, ...],
) -> dict[tuple[str, str], tuple[int, str]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - dependency error is explicit
        raise ImportError("pyarrow is required to inspect LeRobot v3 tasks") from exc

    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"LeRobot root does not exist: {root}")
    tasks: dict[tuple[str, str], tuple[int, str]] = {}
    for suite in suites:
        task_path = root / suite / "meta" / "tasks.parquet"
        if not task_path.is_file():
            raise FileNotFoundError(f"LeRobot task metadata is missing: {task_path}")
        table = pq.read_table(task_path)
        description_column = _task_description_column(table.column_names)
        for row in table.select(["task_index", description_column]).to_pylist():
            description = str(row[description_column]).strip()
            normalized = normalize_task_description(description)
            key = (suite, normalized)
            if key in tasks:
                raise ValueError(
                    f"Duplicate normalized LeRobot task description: {key}"
                )
            tasks[key] = (int(row["task_index"]), description)
    return tasks


def read_lerobot_v3_episodes(
    path: str | Path,
    *,
    continue_on_error: bool = False,
    rejected_episodes: list[dict[str, object]] | None = None,
) -> list[LeRobotV3Episode]:
    """Read and validate packed episode locations for one LeRobot v3 suite.

    Args:
        path: Suite root containing ``meta/info.json`` and ``meta/episodes``.

    Returns:
        Episodes sorted by their stable ``episode_index``.

    Args:
        path: Suite root containing ``meta/info.json`` and metadata shards.
        continue_on_error: When true, reject malformed individual episode rows
            and continue reading the remaining episodes. The default remains
            fail-fast so existing callers retain strict validation semantics.
        rejected_episodes: Optional list populated with structured rejection
            records when ``continue_on_error`` is enabled.
    """

    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - dependency error is explicit
        raise ImportError("pyarrow is required to inspect LeRobot v3 episodes") from exc

    root = Path(path).expanduser().resolve()
    info_path = root / "meta" / "info.json"
    task_path = root / "meta" / "tasks.parquet"
    if not info_path.is_file() or not task_path.is_file():
        raise FileNotFoundError(f"LeRobot v3 metadata is incomplete below {root}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    task_table = pq.read_table(task_path)
    description_column = _task_description_column(task_table.column_names)
    task_by_description: dict[str, tuple[int, str]] = {}
    for row in task_table.select(["task_index", description_column]).to_pylist():
        description = str(row[description_column]).strip()
        normalized = normalize_task_description(description)
        if normalized in task_by_description:
            raise ValueError(
                f"Duplicate normalized LeRobot task description: {normalized}"
            )
        task_by_description[normalized] = (int(row["task_index"]), description)

    episode_paths = sorted((root / "meta" / "episodes").glob("chunk-*/*.parquet"))
    if not episode_paths:
        raise FileNotFoundError(f"LeRobot v3 episode metadata is missing below {root}")
    primary_key = "observation.images.image"
    wrist_key = "observation.images.wrist_image"
    episodes = []
    issues = rejected_episodes if rejected_episodes is not None else []
    for episode_path in episode_paths:
        columns = [
            "episode_index",
            "tasks",
            "length",
            "data/chunk_index",
            "data/file_index",
            "dataset_from_index",
            "dataset_to_index",
            f"videos/{primary_key}/chunk_index",
            f"videos/{primary_key}/file_index",
            f"videos/{primary_key}/from_timestamp",
            f"videos/{primary_key}/to_timestamp",
            f"videos/{wrist_key}/chunk_index",
            f"videos/{wrist_key}/file_index",
            f"videos/{wrist_key}/from_timestamp",
            f"videos/{wrist_key}/to_timestamp",
        ]
        table = pq.read_table(episode_path, columns=columns)
        for row in table.to_pylist():
            episode_index = row.get("episode_index", "unknown")
            try:
                descriptions = row["tasks"]
                if not isinstance(descriptions, list) or len(descriptions) != 1:
                    raise ValueError(
                        f"Episode {episode_index} must contain exactly one task"
                    )
                normalized = normalize_task_description(descriptions[0])
                if normalized not in task_by_description:
                    raise ValueError(
                        f"Unknown task description in {episode_path}: "
                        f"{descriptions[0]!r}"
                    )
                task_id, canonical_description = task_by_description[normalized]
                length = int(row["length"])
                dataset_from = int(row["dataset_from_index"])
                dataset_to = int(row["dataset_to_index"])
                if dataset_to - dataset_from != length:
                    raise ValueError(
                        f"Episode {episode_index} length/range mismatch: "
                        f"length={length}, range=[{dataset_from}, {dataset_to})"
                    )

                data_path = root / str(info["data_path"]).format(
                    chunk_index=int(row["data/chunk_index"]),
                    file_index=int(row["data/file_index"]),
                )

                def video_path(video_key: str) -> Path:
                    return root / str(info["video_path"]).format(
                        video_key=video_key,
                        chunk_index=int(row[f"videos/{video_key}/chunk_index"]),
                        file_index=int(row[f"videos/{video_key}/file_index"]),
                    )

                primary_path = video_path(primary_key)
                wrist_path = video_path(wrist_key)
                for required_path in (data_path, primary_path, wrist_path):
                    if not required_path.is_file():
                        raise FileNotFoundError(
                            "Packed LeRobot episode dependency is missing: "
                            f"{required_path}"
                        )
                episodes.append(
                    LeRobotV3Episode(
                        suite=root.name,
                        episode_index=int(episode_index),
                        length=length,
                        task_id=task_id,
                        task_description=canonical_description,
                        data_path=data_path,
                        dataset_from_index=dataset_from,
                        dataset_to_index=dataset_to,
                        primary_video_path=primary_path,
                        primary_from_timestamp=float(
                            row[f"videos/{primary_key}/from_timestamp"]
                        ),
                        primary_to_timestamp=float(
                            row[f"videos/{primary_key}/to_timestamp"]
                        ),
                        wrist_video_path=wrist_path,
                        wrist_from_timestamp=float(
                            row[f"videos/{wrist_key}/from_timestamp"]
                        ),
                        wrist_to_timestamp=float(
                            row[f"videos/{wrist_key}/to_timestamp"]
                        ),
                    )
                )
            except Exception as exc:  # noqa: BLE001
                if not continue_on_error:
                    raise
                issues.append(
                    {
                        "path": str(episode_path),
                        "episode_index": episode_index,
                        "stage": "episode_metadata",
                        "status": "isolated",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    episodes.sort(key=lambda episode: episode.episode_index)
    expected_indices = list(range(int(info["total_episodes"])))
    actual_indices = [episode.episode_index for episode in episodes]
    if actual_indices != expected_indices:
        message = "LeRobot v3 episode indices are not contiguous or complete"
        if not continue_on_error:
            raise ValueError(message)
        issues.append(
            {
                "path": str(root / "meta" / "info.json"),
                "stage": "dataset_metadata",
                "status": "isolated",
                "error": message,
            }
        )
    if sum(episode.length for episode in episodes) != int(info["total_frames"]):
        message = "LeRobot v3 episode lengths do not match meta/info.json"
        if not continue_on_error:
            raise ValueError(message)
        issues.append(
            {
                "path": str(root / "meta" / "info.json"),
                "stage": "dataset_metadata",
                "status": "isolated",
                "error": message,
            }
        )
    if not episodes:
        raise ValueError(f"No valid LeRobot v3 episodes remain below {root}")
    return episodes


def build_libero_task_mapping(
    cosmos_path: str | Path,
    lerobot_path: str | Path,
    *,
    suites: tuple[str, ...] = LIBERO_SUITES,
) -> list[LiberoTaskMapping]:
    """Build a strict text-based task mapping between the two datasets.

    Args:
        cosmos_path: Released Cosmos dataset root or its ``all_episodes`` folder.
        lerobot_path: Root containing LeRobot v3 suite folders.
        suites: Suite names to include.

    Returns:
        Mappings sorted by suite and Cosmos task id.

    Raises:
        ValueError: If either dataset has missing or unmatched task descriptions.
    """

    unknown = set(suites) - set(LIBERO_SUITES)
    if unknown:
        raise ValueError(f"Unsupported LIBERO suites: {sorted(unknown)}")
    cosmos_tasks = _read_cosmos_tasks(cosmos_path, suites)
    lerobot_tasks = _read_lerobot_tasks(lerobot_path, suites)
    cosmos_keys = set(cosmos_tasks)
    lerobot_keys = set(lerobot_tasks)
    if cosmos_keys != lerobot_keys:
        missing_in_lerobot = sorted(cosmos_keys - lerobot_keys)
        missing_in_cosmos = sorted(lerobot_keys - cosmos_keys)
        raise ValueError(
            "LIBERO task descriptions do not form a bijection; "
            f"missing_in_lerobot={missing_in_lerobot}, "
            f"missing_in_cosmos={missing_in_cosmos}"
        )

    mappings = []
    for suite, normalized in cosmos_keys:
        cosmos_id, cosmos_description = cosmos_tasks[(suite, normalized)]
        lerobot_id, lerobot_description = lerobot_tasks[(suite, normalized)]
        if normalize_task_description(cosmos_description) != normalize_task_description(
            lerobot_description
        ):
            raise AssertionError("Normalized task descriptions unexpectedly differ")
        mappings.append(
            LiberoTaskMapping(
                suite=suite,
                description=cosmos_description,
                normalized_description=normalized,
                cosmos_task_id=cosmos_id,
                lerobot_task_id=lerobot_id,
            )
        )
    return sorted(mappings, key=lambda item: (item.suite, item.cosmos_task_id))
