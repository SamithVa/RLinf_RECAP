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

"""Numerically compare RLinf RECAP sidecars with the StarVLA reference code."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from rlinf.data.cosmos_recap import (  # noqa: E402
    cosmos_advantage_sidecar_path,
    cosmos_rollout_cache_path,
    read_cosmos_rollout_episodes,
)


def parse_args() -> argparse.Namespace:
    """Parse reference-alignment arguments."""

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
        "--advantage-dir",
        type=Path,
        default=Path("datasets/derived/cosmos_recap/advantages"),
    )
    parser.add_argument("--tag", default="recap_n10_q30_fail300")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--task-id", type=int, default=8)
    parser.add_argument("--episode-id", type=int, action="append", required=True)
    parser.add_argument("--lookahead", type=int, default=10)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--failure-reward", type=float, default=-300.0)
    parser.add_argument("--positive-fraction", type=float, default=0.3)
    parser.add_argument(
        "--starvla-root",
        type=Path,
        default=Path("starVLA_pi05"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/cosmos_recap_phase1_20260810/"
            "recap_task8_pair_starvla_alignment.json"
        ),
    )
    return parser.parse_args()


def _load_reference(root: Path) -> ModuleType:
    root = root.expanduser().resolve()
    sys.path.insert(0, str(root))
    path = (
        root
        / "examples/simBenchmarks/LIBERO/train_files/openpi/"
        "compute_cosmos_advantages.py"
    )
    spec = importlib.util.spec_from_file_location("starvla_recap_reference", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load StarVLA reference: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _max_abs(left: np.ndarray, right: np.ndarray) -> float:
    return float(
        np.max(
            np.abs(
                np.asarray(left, dtype=np.float64)
                - np.asarray(right, dtype=np.float64)
            )
        )
    )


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


def main() -> None:
    """Recompute with StarVLA and require exact practical agreement."""

    args = parse_args()
    import h5py

    reference = _load_reference(args.starvla_root)
    episodes = read_cosmos_rollout_episodes(
        args.source_dir,
        suites={args.suite},
        task_ids={args.task_id},
        episode_ids=set(args.episode_id),
    )
    if len(episodes) != len(set(args.episode_id)):
        raise ValueError("Selected episode ids are ambiguous or incomplete")
    references = []
    for episode in episodes:
        cache_path = cosmos_rollout_cache_path(args.cache_dir, episode.path)
        with h5py.File(cache_path, "r") as cache:
            values = np.asarray(cache["value"], dtype=np.float32)
        references.append(
            reference.Episode(
                source_path=episode.path,
                cache_path=cache_path,
                suite=episode.suite,
                task_id=episode.task_id,
                episode_id=episode.episode_id,
                success=episode.success,
                values=values,
            )
        )

    rewards = {}
    returns = {}
    for episode in references:
        reward, episode_return = reference.make_rewards_and_returns(
            episode,
            gamma=args.gamma,
            failure_reward=args.failure_reward,
        )
        rewards[episode.name] = reward
        returns[episode.name] = episode_return
    all_returns = np.concatenate(list(returns.values()))
    return_min = float(all_returns.min())
    return_max = float(all_returns.max())
    model = reference.fit_isotonic_increasing(
        np.concatenate([episode.values for episode in references]),
        np.concatenate(
            [
                reference.normalize_minus_one_zero(
                    returns[episode.name],
                    return_min,
                    return_max,
                )
                for episode in references
            ]
        ),
    )

    reference_outputs = {}
    failure_advantages = []
    for episode in references:
        calibrated = model.predict(episode.values)
        advantage, value_next, reward_sum_raw, num_valid = (
            reference._compute_advantage(
                rewards[episode.name],
                returns[episode.name],
                calibrated,
                lookahead=args.lookahead,
                gamma=args.gamma,
                return_min=return_min,
                return_max=return_max,
            )
        )
        reference_outputs[episode.name] = {
            "calibrated_value": calibrated,
            "advantage_continuous": advantage,
            "value_next": value_next,
            "reward_sum_raw": reward_sum_raw,
            "num_valid_rewards": num_valid,
        }
        if not episode.success:
            failure_advantages.append(advantage)
    threshold = reference._quantile_threshold(
        np.concatenate(failure_advantages),
        args.positive_fraction,
    )

    calibration_path = args.advantage_dir / args.tag / "calibration.hdf5"
    with h5py.File(calibration_path, "r") as calibration:
        group = calibration[f"{args.suite}/task_{args.task_id:02d}"]
        comparisons = {
            "block_max_x": _max_abs(group["block_max_x"][:], model.block_max_x),
            "block_values": _max_abs(group["block_values"][:], model.block_values),
            "threshold": abs(float(group.attrs["advantage_threshold"]) - threshold),
        }

    episode_reports = []
    for episode in references:
        sidecar_path = cosmos_advantage_sidecar_path(
            args.advantage_dir,
            args.tag,
            episode.source_path,
        )
        expected = reference_outputs[episode.name]
        expected_labels = (
            np.ones(episode.num_frames, dtype=np.bool_)
            if episode.success
            else expected["advantage_continuous"] >= threshold
        )
        with h5py.File(sidecar_path, "r") as sidecar:
            field_differences = {
                field: _max_abs(sidecar[field][:], values)
                for field, values in expected.items()
            }
            actual_labels = np.asarray(sidecar["advantage"], dtype=np.bool_)
        if not np.array_equal(actual_labels, expected_labels):
            raise RuntimeError(f"RECAP labels differ for {episode.name}")
        advantage = expected["advantage_continuous"]
        episode_reports.append(
            {
                "source_episode": episode.name,
                "success": episode.success,
                "field_max_abs_differences": field_differences,
                "positive_frames": int(expected_labels.sum()),
                "positive_rate": float(expected_labels.mean()),
                "threshold_ties": int((advantage == threshold).sum()),
                "strictly_above_threshold": int((advantage > threshold).sum()),
            }
        )
        comparisons.update(
            {
                f"{episode.episode_id}/{field}": difference
                for field, difference in field_differences.items()
            }
        )

    tolerance = 1e-7
    passed = all(value <= tolerance for value in comparisons.values())
    if not passed:
        raise RuntimeError(f"StarVLA RECAP alignment failed: {comparisons}")
    payload = {
        "status": "passed",
        "reference": str(args.starvla_root.expanduser().resolve()),
        "tolerance": tolerance,
        "return_min": return_min,
        "return_max": return_max,
        "advantage_threshold": threshold,
        "max_abs_differences": comparisons,
        "episodes": episode_reports,
        "tie_semantics": (
            "StarVLA uses advantage >= percentile70; threshold ties are positive"
        ),
    }
    _atomic_write_json(args.output, payload)
    print(json.dumps(payload, indent=2))
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
