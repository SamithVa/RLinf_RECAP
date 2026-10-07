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

"""Calibrate Cosmos rollout values and write frame-aligned RECAP sidecars."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from rlinf.data.cosmos_recap import (  # noqa: E402
    COSMOS_ADVANTAGE_SCHEMA_VERSION,
    CosmosRolloutEpisode,
    IsotonicModel,
    compute_n_step_advantage,
    compute_n_step_advantage_from_dense_rewards,
    compute_raw_progress_advantage,
    compute_task_threshold,
    cosmos_advantage_sidecar_path,
    cosmos_rollout_cache_path,
    cosmos_rollout_fingerprint,
    fit_isotonic_increasing,
    make_advantage_labels,
    make_dense_rewards_from_targets,
    make_evo_normalized_targets,
    make_exact_top_fraction_labels,
    make_rewards_and_returns,
    normalize_minus_one_zero,
    normalize_task_description,
    read_cosmos_rollout_episodes,
    stable_episode_split,
    stable_sample_seed,
    validate_cosmos_rollout_cache,
)


@dataclass(frozen=True)
class CachedEpisode:
    """One complete source/cache pair used for offline RECAP labels."""

    episode: CosmosRolloutEpisode
    cache_path: Path
    values: np.ndarray
    split: str

    @property
    def task_key(self) -> tuple[str, str]:
        return (
            self.episode.suite,
            normalize_task_description(self.episode.task_description),
        )


def parse_args() -> argparse.Namespace:
    """Parse RECAP sidecar arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("datasets/LIBERO-Cosmos-Policy"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("datasets/derived/cosmos_recap/rollout_cache_v1"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/derived/cosmos_recap/advantages"),
    )
    parser.add_argument("--tag", default="recap_n10_q30_fail300")
    parser.add_argument(
        "--suite",
        choices=("all", "libero_spatial", "libero_object", "libero_goal", "libero_10"),
        default="all",
    )
    parser.add_argument("--task-id", type=int, action="append")
    parser.add_argument("--episode-id", type=int, action="append")
    parser.add_argument("--source-name", action="append")
    parser.add_argument(
        "--selection-manifest",
        type=Path,
        help="Matched-cohort JSON manifest whose selected records choose source files.",
    )
    parser.add_argument("--selection-manifest-key", default="cosmos")
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--lookahead", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--failure-reward", type=float, default=-300.0)
    parser.add_argument(
        "--target-scheme",
        choices=("starvla_fixed_failure", "evo_task_relative"),
        default="starvla_fixed_failure",
        help="Return/target construction; the default preserves existing artifacts.",
    )
    parser.add_argument(
        "--failure-coef",
        type=float,
        default=1.0,
        help="Evo task-relative failure cost as a multiple of task max length.",
    )
    parser.add_argument(
        "--value-source",
        choices=("calibrated", "raw"),
        default="calibrated",
        help=(
            "calibrated uses per-task isotonic values with the target-scheme "
            "rewards; raw uses V(t+N) - V(t) on uncalibrated Cosmos progress "
            "values with outcome-dependent terminal values"
        ),
    )
    parser.add_argument("--raw-success-terminal", type=float, default=1.0)
    parser.add_argument("--raw-failure-terminal", type=float, default=0.0)
    parser.add_argument("--positive-fraction", type=float, default=0.3)
    parser.add_argument(
        "--label-rule",
        choices=("starvla", "top_fraction"),
        default="starvla",
        help=(
            "starvla fits thresholds on failed training episodes and forces "
            "successful frames positive; top_fraction thresholds all training "
            "frames and labels every frame only by its advantage"
        ),
    )
    parser.add_argument(
        "--threshold-tie-policy",
        choices=("inclusive", "exact"),
        default="inclusive",
        help=(
            "inclusive preserves advantage >= threshold; exact deterministically "
            "selects exactly the requested fraction from the threshold-fitting "
            "population"
        ),
    )
    parser.add_argument(
        "--threshold-population",
        choices=("train", "all"),
        default="train",
        help=(
            "Episodes used to fit task thresholds. 'all' reproduces Evo-RL's "
            "per-task threshold over every inferred frame."
        ),
    )
    parser.add_argument(
        "--intervention-positive",
        action="store_true",
        help=(
            "Force frames flagged in the source episode's 'intervention' dataset "
            "positive (pi*0.6 treats expert corrections as positive); all other "
            "frames keep their advantage-based labels"
        ),
    )
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if not args.tag or "/" in args.tag:
        parser.error("--tag must be a non-empty path component")
    if args.lookahead < 1:
        parser.error("--lookahead must be positive")
    if not 0.0 < args.gamma <= 1.0:
        parser.error("--gamma must be in (0, 1]")
    if args.target_scheme == "starvla_fixed_failure" and args.failure_reward >= 0.0:
        parser.error("--failure-reward must be negative")
    if not np.isfinite(args.failure_coef) or args.failure_coef < 0.0:
        parser.error("--failure-coef must be finite and non-negative")
    if args.target_scheme == "evo_task_relative" and not np.isclose(args.gamma, 1.0):
        parser.error("--target-scheme=evo_task_relative requires --gamma=1.0")
    if not 0.0 < args.positive_fraction < 1.0:
        parser.error("--positive-fraction must be in (0, 1)")
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation-fraction must be in (0, 1)")
    if args.max_episodes < 0:
        parser.error("--max-episodes must be non-negative")
    for name in ("task_id", "episode_id"):
        values = getattr(args, name)
        if values and min(values) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    return args


def _import_h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - explicit runtime dependency
        raise ImportError("h5py is required to write RECAP sidecars") from exc
    return h5py


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def _discover(args: argparse.Namespace) -> tuple[list[CachedEpisode], str]:
    h5py = _import_h5py()
    fingerprint = cosmos_rollout_fingerprint(args.source_dir)
    source_names = set(args.source_name) if args.source_name else None
    if args.selection_manifest is not None:
        manifest = json.loads(args.selection_manifest.read_text(encoding="utf-8"))
        if args.selection_manifest_key not in manifest:
            raise ValueError(
                "Selection manifest has no cohort "
                f"{args.selection_manifest_key!r}: {args.selection_manifest}"
            )
        manifest_names = {
            Path(record["path"]).name
            for record in manifest[args.selection_manifest_key]
        }
        source_names = (
            manifest_names
            if source_names is None
            else source_names.intersection(manifest_names)
        )
    episodes = read_cosmos_rollout_episodes(
        args.source_dir,
        suites=None if args.suite == "all" else {args.suite},
        task_ids=set(args.task_id) if args.task_id else None,
        episode_ids=set(args.episode_id) if args.episode_id else None,
        source_names=source_names,
    )
    if args.max_episodes:
        episodes = episodes[: args.max_episodes]
    cached = []
    task_ids_by_text: dict[tuple[str, str], set[int]] = {}
    for episode in episodes:
        task_key = (
            episode.suite,
            normalize_task_description(episode.task_description),
        )
        task_ids_by_text.setdefault(task_key, set()).add(episode.task_id)
        cache_path = cosmos_rollout_cache_path(args.cache_dir, episode.path)
        if not cache_path.is_file():
            raise FileNotFoundError(f"Complete rollout cache is missing: {cache_path}")
        validate_cosmos_rollout_cache(
            cache_path,
            episode=episode,
            dataset_fingerprint=fingerprint,
        )
        with h5py.File(cache_path, "r") as cache:
            values = np.asarray(cache["value"], dtype=np.float32)
        split = stable_episode_split(
            episode.path.name,
            seed=args.seed,
            validation_fraction=args.validation_fraction,
        )
        cached.append(CachedEpisode(episode, cache_path, values, split))
    ambiguous = {
        key: sorted(ids) for key, ids in task_ids_by_text.items() if len(ids) != 1
    }
    if ambiguous:
        raise ValueError(f"Task text maps to multiple rollout ids: {ambiguous}")
    if not cached:
        raise ValueError("No complete rollout caches matched the requested selection")
    return cached, fingerprint


def _task_name(task_key: tuple[str, str], episodes: list[CachedEpisode]) -> str:
    selected = [episode for episode in episodes if episode.task_key == task_key]
    task_ids = {episode.episode.task_id for episode in selected}
    if len(task_ids) != 1:
        raise ValueError(f"Task key has inconsistent numeric ids: {task_key}")
    return f"{task_key[0]}/task_{next(iter(task_ids)):02d}"


def _cache_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_intervention(path: Path, num_frames: int) -> np.ndarray:
    """Return the per-frame intervention flags of a rollout (all False if absent)."""

    h5py = _import_h5py()
    with h5py.File(path, "r") as source:
        if "intervention" not in source:
            return np.zeros(num_frames, dtype=np.bool_)
        flags = np.asarray(source["intervention"], dtype=np.bool_)
    if flags.shape != (num_frames,):
        raise ValueError(f"intervention has shape {flags.shape}, expected {num_frames}")
    return flags


def _label_diagnostics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize label balance by outcome and frames tied at the threshold."""

    def rates(subset: list[dict[str, Any]]) -> dict[str, Any]:
        frames = sum(row["frames"] for row in subset)
        if not frames:
            return {"frames": 0, "positive_rate": None, "threshold_tie_rate": None}
        return {
            "frames": frames,
            "positive_rate": sum(row["positives"] for row in subset) / frames,
            "threshold_tie_rate": sum(row["tied"] for row in subset) / frames,
        }

    def by_outcome(subset: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "all": rates(subset),
            "success": rates([row for row in subset if row["success"]]),
            "failure": rates([row for row in subset if not row["success"]]),
        }

    return {
        "overall": by_outcome(rows),
        "tasks": {
            task: by_outcome([row for row in rows if row["task"] == task])
            for task in sorted({row["task"] for row in rows})
        },
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Compute calibration, continuous advantages, and binary labels."""

    h5py = _import_h5py()
    episodes, fingerprint = _discover(args)
    rewards_by_name: dict[str, np.ndarray] = {}
    returns_by_name: dict[str, np.ndarray] = {}
    normalized_targets_by_name: dict[str, np.ndarray] = {}
    task_max_frames = {
        task_key: max(
            episode.episode.num_frames
            for episode in episodes
            if episode.task_key == task_key
        )
        for task_key in {episode.task_key for episode in episodes}
    }
    if args.target_scheme == "starvla_fixed_failure":
        all_returns = []
        for cached in episodes:
            rewards, returns = make_rewards_and_returns(
                cached.episode.num_frames,
                success=cached.episode.success,
                gamma=args.gamma,
                failure_reward=args.failure_reward,
            )
            rewards_by_name[cached.episode.path.name] = rewards
            returns_by_name[cached.episode.path.name] = returns
            all_returns.append(returns)
        concatenated_returns = np.concatenate(all_returns)
        return_min = float(concatenated_returns.min())
        return_max = float(concatenated_returns.max())
        normalized_targets_by_name = {
            name: normalize_minus_one_zero(returns, return_min, return_max)
            for name, returns in returns_by_name.items()
        }
        reward_units = "raw_fixed_failure_return"
        return_units = "raw_fixed_failure_return"
    else:
        return_min = -1.0
        return_max = 0.0
        for cached in episodes:
            name = cached.episode.path.name
            targets = make_evo_normalized_targets(
                cached.episode.num_frames,
                success=cached.episode.success,
                task_max_frames=task_max_frames[cached.task_key],
                failure_coef=args.failure_coef,
            )
            normalized_targets_by_name[name] = targets
            returns_by_name[name] = targets
            rewards_by_name[name] = make_dense_rewards_from_targets(targets)
        reward_units = "normalized_target_delta"
        return_units = "normalized_value_target"

    models: dict[tuple[str, str], IsotonicModel] = {}
    thresholds: dict[tuple[str, str], float] = {}
    task_provenance: dict[tuple[str, str], dict[str, Any]] = {}
    episode_outputs: dict[str, dict[str, np.ndarray]] = {}
    exact_labels_by_name: dict[str, np.ndarray] = {}
    for task_key in sorted({episode.task_key for episode in episodes}):
        task_episodes = [
            episode for episode in episodes if episode.task_key == task_key
        ]
        train_episodes = [
            episode for episode in task_episodes if episode.split == "train"
        ]
        if not train_episodes:
            raise RuntimeError(f"No train-split calibration episodes for {task_key}")
        train_values = np.concatenate([episode.values for episode in train_episodes])
        train_targets = np.concatenate(
            [
                normalized_targets_by_name[episode.episode.path.name]
                for episode in train_episodes
            ]
        )
        model = fit_isotonic_increasing(train_values, train_targets)
        models[task_key] = model
        train_advantages = []
        failure_advantages = []
        all_advantages = []
        all_failure_advantages = []
        for episode in task_episodes:
            name = episode.episode.path.name
            calibrated = model.predict(episode.values)
            if args.value_source == "raw":
                n_step = compute_raw_progress_advantage(
                    episode.values,
                    success=episode.episode.success,
                    lookahead=args.lookahead,
                    success_terminal_value=args.raw_success_terminal,
                    failure_terminal_value=args.raw_failure_terminal,
                )
            elif args.target_scheme == "starvla_fixed_failure":
                n_step = compute_n_step_advantage(
                    rewards_by_name[name],
                    returns_by_name[name],
                    calibrated,
                    lookahead=args.lookahead,
                    gamma=args.gamma,
                    return_min=return_min,
                    return_max=return_max,
                )
            else:
                n_step = compute_n_step_advantage_from_dense_rewards(
                    rewards_by_name[name],
                    calibrated,
                    lookahead=args.lookahead,
                )
            normalized_return = normalized_targets_by_name[name]
            episode_outputs[name] = {
                "rewards": rewards_by_name[name],
                "returns": returns_by_name[name],
                "normalized_return": normalized_return,
                "value_target": normalized_return,
                "calibrated_value": calibrated,
                "value_next": n_step.value_next,
                "reward_sum_raw": n_step.reward_sum_raw,
                "num_valid_rewards": n_step.num_valid_rewards,
                "advantage_continuous": n_step.continuous,
            }
            all_advantages.append(n_step.continuous)
            if not episode.episode.success:
                all_failure_advantages.append(n_step.continuous)
            if episode.split == "train":
                train_advantages.append(n_step.continuous)
                if not episode.episode.success:
                    failure_advantages.append(n_step.continuous)
        threshold_advantages = (
            all_advantages if args.threshold_population == "all" else train_advantages
        )
        threshold_failure_advantages = (
            all_failure_advantages
            if args.threshold_population == "all"
            else failure_advantages
        )
        threshold = compute_task_threshold(
            threshold_failure_advantages,
            threshold_advantages,
            positive_fraction=args.positive_fraction,
            label_rule=args.label_rule,
        )
        thresholds[task_key] = threshold
        task_provenance[task_key] = {
            "name": _task_name(task_key, episodes),
            "description": task_episodes[0].episode.task_description,
            "task_id": task_episodes[0].episode.task_id,
            "task_max_frames": task_max_frames[task_key],
            "train_episodes": [episode.episode.path.name for episode in train_episodes],
            "validation_episodes": [
                episode.episode.path.name
                for episode in task_episodes
                if episode.split == "validation"
            ],
            "threshold_source": (
                "all_episodes"
                if args.label_rule == "top_fraction"
                and args.threshold_population == "all"
                else "all_train"
                if args.label_rule == "top_fraction"
                else "failure_episodes"
                if threshold_failure_advantages and args.threshold_population == "all"
                else "failure_train"
                if threshold_failure_advantages
                else "all_episodes"
                if args.threshold_population == "all"
                else "all_train"
            ),
            "threshold_population": args.threshold_population,
            "label_rule": args.label_rule,
            "threshold_tie_policy": args.threshold_tie_policy,
        }
        if args.threshold_tie_policy == "exact":
            ranking_pool = (
                task_episodes if args.threshold_population == "all" else train_episodes
            )
            if args.label_rule == "starvla":
                ranking_episodes = [
                    episode for episode in ranking_pool if not episode.episode.success
                ]
            else:
                ranking_episodes = ranking_pool
            if ranking_episodes:
                ranking_values = np.concatenate(
                    [
                        episode_outputs[episode.episode.path.name][
                            "advantage_continuous"
                        ]
                        for episode in ranking_episodes
                    ]
                )
                tie_breakers = np.concatenate(
                    [
                        np.asarray(
                            [
                                stable_sample_seed(
                                    args.seed,
                                    episode.episode.path.name,
                                    frame_index,
                                )
                                for frame_index in range(episode.episode.num_frames)
                            ],
                            dtype=np.int64,
                        )
                        for episode in ranking_episodes
                    ]
                )
                ranking_labels = make_exact_top_fraction_labels(
                    ranking_values,
                    positive_fraction=args.positive_fraction,
                    tie_breaker=tie_breakers,
                )
                offset = 0
                for episode in ranking_episodes:
                    name = episode.episode.path.name
                    stop = offset + episode.episode.num_frames
                    exact_labels_by_name[name] = ranking_labels[offset:stop]
                    offset = stop

    output_root = args.output_dir / args.tag
    output_root.mkdir(parents=True, exist_ok=True)
    calibration_path = output_root / "calibration.hdf5"
    if calibration_path.exists() and not args.overwrite:
        raise FileExistsError(
            f"Calibration already exists; use --overwrite: {calibration_path}"
        )
    temporary_calibration = output_root / "calibration.partial.hdf5"
    temporary_calibration.unlink(missing_ok=True)
    with h5py.File(temporary_calibration, "w") as calibration:
        calibration.attrs["schema_version"] = COSMOS_ADVANTAGE_SCHEMA_VERSION
        calibration.attrs["dataset_fingerprint"] = fingerprint
        calibration.attrs["return_min"] = return_min
        calibration.attrs["return_max"] = return_max
        calibration.attrs["lookahead"] = args.lookahead
        calibration.attrs["gamma"] = args.gamma
        calibration.attrs["failure_reward"] = args.failure_reward
        calibration.attrs["failure_coef"] = args.failure_coef
        calibration.attrs["failure_reward_active"] = (
            args.target_scheme == "starvla_fixed_failure"
        )
        calibration.attrs["failure_coef_active"] = (
            args.target_scheme == "evo_task_relative"
        )
        calibration.attrs["target_scheme"] = args.target_scheme
        calibration.attrs["reward_units"] = reward_units
        calibration.attrs["return_units"] = return_units
        calibration.attrs["value_source"] = args.value_source
        calibration.attrs["raw_success_terminal"] = args.raw_success_terminal
        calibration.attrs["raw_failure_terminal"] = args.raw_failure_terminal
        calibration.attrs["positive_fraction"] = args.positive_fraction
        calibration.attrs["label_rule"] = args.label_rule
        calibration.attrs["threshold_population"] = args.threshold_population
        calibration.attrs["validation_fraction"] = args.validation_fraction
        calibration.attrs["seed"] = args.seed
        for task_key, model in models.items():
            provenance = task_provenance[task_key]
            group = calibration.require_group(provenance["name"])
            group.attrs["task_description"] = provenance["description"]
            group.attrs["advantage_threshold"] = thresholds[task_key]
            group.attrs["threshold_source"] = provenance["threshold_source"]
            group.attrs["label_rule"] = provenance["label_rule"]
            group.attrs["threshold_tie_policy"] = provenance["threshold_tie_policy"]
            group.attrs["threshold_population"] = provenance["threshold_population"]
            group.attrs["task_max_frames"] = provenance["task_max_frames"]
            group.attrs["train_episodes_json"] = json.dumps(
                provenance["train_episodes"]
            )
            group.attrs["validation_episodes_json"] = json.dumps(
                provenance["validation_episodes"]
            )
            group.create_dataset("block_max_x", data=model.block_max_x)
            group.create_dataset("block_values", data=model.block_values)
    os.replace(temporary_calibration, calibration_path)

    summaries = []
    diagnostic_rows = []
    for cached in episodes:
        episode = cached.episode
        name = episode.path.name
        output = episode_outputs[name]
        threshold = thresholds[cached.task_key]
        labels = exact_labels_by_name.get(name)
        if labels is None:
            labels = make_advantage_labels(
                output["advantage_continuous"],
                success=episode.success,
                threshold=threshold,
                label_rule=args.label_rule,
            )
        intervention = _read_intervention(episode.path, episode.num_frames)
        if args.intervention_positive:
            labels = np.asarray(labels, dtype=np.bool_) | intervention
        sidecar_path = cosmos_advantage_sidecar_path(
            args.output_dir,
            args.tag,
            episode.path,
        )
        if sidecar_path.exists() and not args.overwrite:
            raise FileExistsError(
                f"Advantage sidecar already exists; use --overwrite: {sidecar_path}"
            )
        sidecar_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_sidecar = sidecar_path.with_name(
            f"{sidecar_path.stem}.partial{sidecar_path.suffix}"
        )
        temporary_sidecar.unlink(missing_ok=True)
        with h5py.File(temporary_sidecar, "w") as sidecar:
            sidecar.attrs["schema_version"] = COSMOS_ADVANTAGE_SCHEMA_VERSION
            sidecar.attrs["dataset_fingerprint"] = fingerprint
            sidecar.attrs["source_episode"] = name
            sidecar.attrs["source_episode_path"] = str(episode.path)
            sidecar.attrs["cosmos_cache_path"] = str(cached.cache_path)
            sidecar.attrs["cosmos_cache_sha256"] = _cache_sha256(cached.cache_path)
            sidecar.attrs["suite"] = episode.suite
            sidecar.attrs["task_id"] = episode.task_id
            sidecar.attrs["episode_id"] = episode.episode_id
            sidecar.attrs["success"] = episode.success
            sidecar.attrs["task_description"] = episode.task_description
            sidecar.attrs["split"] = cached.split
            sidecar.attrs["lookahead"] = args.lookahead
            sidecar.attrs["gamma"] = args.gamma
            sidecar.attrs["failure_reward"] = args.failure_reward
            sidecar.attrs["failure_coef"] = args.failure_coef
            sidecar.attrs["failure_reward_active"] = (
                args.target_scheme == "starvla_fixed_failure"
            )
            sidecar.attrs["failure_coef_active"] = (
                args.target_scheme == "evo_task_relative"
            )
            sidecar.attrs["target_scheme"] = args.target_scheme
            sidecar.attrs["reward_units"] = reward_units
            sidecar.attrs["return_units"] = return_units
            sidecar.attrs["task_max_frames"] = task_max_frames[cached.task_key]
            sidecar.attrs["value_source"] = args.value_source
            sidecar.attrs["raw_success_terminal"] = args.raw_success_terminal
            sidecar.attrs["raw_failure_terminal"] = args.raw_failure_terminal
            sidecar.attrs["positive_fraction"] = args.positive_fraction
            sidecar.attrs["label_rule"] = args.label_rule
            sidecar.attrs["threshold_tie_policy"] = args.threshold_tie_policy
            sidecar.attrs["threshold_population"] = args.threshold_population
            sidecar.attrs["advantage_threshold"] = threshold
            sidecar.attrs["return_min"] = return_min
            sidecar.attrs["return_max"] = return_max
            sidecar.create_dataset("cosmos_value", data=cached.values)
            for field, values in output.items():
                sidecar.create_dataset(field, data=values)
            sidecar.attrs["intervention_positive"] = args.intervention_positive
            sidecar.create_dataset("intervention", data=intervention)
            sidecar.create_dataset("advantage", data=labels, dtype=np.bool_)
        os.replace(temporary_sidecar, sidecar_path)
        diagnostic_rows.append(
            {
                "task": task_provenance[cached.task_key]["name"],
                "success": episode.success,
                "frames": episode.num_frames,
                "positives": int(labels.sum()),
                "tied": int(
                    np.isclose(
                        output["advantage_continuous"], threshold, rtol=0.0, atol=1e-6
                    ).sum()
                ),
            }
        )
        summaries.append(
            {
                # Keep both names for compatibility with the released StarVLA
                # visualization scripts and RLinf's explicit provenance key.
                "episode": name,
                "source_episode": name,
                "suite": episode.suite,
                "task_id": episode.task_id,
                "success": episode.success,
                "split": cached.split,
                "frames": episode.num_frames,
                "num_frames": episode.num_frames,
                "positive_frames": int(labels.sum()),
                "positive_rate": float(labels.mean()),
                "advantage_min": float(output["advantage_continuous"].min()),
                "advantage_max": float(output["advantage_continuous"].max()),
                "sidecar": str(sidecar_path),
            }
        )

    all_advantages = np.concatenate(
        [
            episode_outputs[episode.episode.path.name]["advantage_continuous"]
            for episode in episodes
        ]
    )
    label_diagnostics = _label_diagnostics(diagnostic_rows)
    payload = {
        "schema_version": COSMOS_ADVANTAGE_SCHEMA_VERSION,
        "status": "passed",
        "tag": args.tag,
        "dataset_fingerprint": fingerprint,
        "parameters": {
            "source_dir": str(args.source_dir),
            "cache_dir": str(args.cache_dir),
            "lookahead": args.lookahead,
            "gamma": args.gamma,
            "failure_reward": (
                args.failure_reward
                if args.target_scheme == "starvla_fixed_failure"
                else None
            ),
            "failure_coef": (
                args.failure_coef if args.target_scheme == "evo_task_relative" else None
            ),
            "target_scheme": args.target_scheme,
            "reward_units": reward_units,
            "return_units": return_units,
            "value_source": args.value_source,
            "raw_success_terminal": args.raw_success_terminal,
            "raw_failure_terminal": args.raw_failure_terminal,
            "positive_fraction": args.positive_fraction,
            "label_rule": args.label_rule,
            "threshold_tie_policy": args.threshold_tie_policy,
            "threshold_population": args.threshold_population,
            "intervention_positive": args.intervention_positive,
            "validation_fraction": args.validation_fraction,
            "seed": args.seed,
            "return_min": return_min,
            "return_max": return_max,
        },
        "counts": {
            "episodes": len(episodes),
            "success_episodes": sum(episode.episode.success for episode in episodes),
            "failure_episodes": sum(
                not episode.episode.success for episode in episodes
            ),
            "train_episodes": sum(episode.split == "train" for episode in episodes),
            "validation_episodes": sum(
                episode.split == "validation" for episode in episodes
            ),
            "frames": sum(episode.episode.num_frames for episode in episodes),
        },
        "tasks": {
            task_provenance[key]["name"]: {
                **task_provenance[key],
                "advantage_threshold": thresholds[key],
                "isotonic_blocks": len(models[key].block_values),
            }
            for key in sorted(models)
        },
        "calibration": str(calibration_path),
        "advantage": {
            "min": float(all_advantages.min()),
            "max": float(all_advantages.max()),
            "mean": float(all_advantages.mean()),
            "std": float(all_advantages.std()),
        },
        "label_diagnostics": label_diagnostics,
        "episodes": summaries,
    }
    manifest_path = args.manifest or (output_root / "manifest.json")
    _atomic_write_json(manifest_path, _json_safe(payload))
    print(json.dumps(_json_safe(payload), indent=2))
    print(f"Manifest: {manifest_path}")
    return payload


def main() -> None:
    """Resolve local paths and compute immutable sidecars."""

    args = parse_args()
    args.source_dir = args.source_dir.expanduser().resolve()
    args.cache_dir = args.cache_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.manifest is not None:
        args.manifest = args.manifest.expanduser().absolute()
    run(args)


if __name__ == "__main__":
    main()
