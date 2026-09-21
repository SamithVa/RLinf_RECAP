#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Build deterministic task/outcome-matched rollout-source cohorts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from rlinf.data.cosmos_recap.rollouts import (  # noqa: E402
    CosmosRolloutEpisode,
    cosmos_rollout_fingerprint,
    read_cosmos_rollout_episodes,
)


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-source-dir", type=Path, required=True)
    parser.add_argument("--cosmos-source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-failure-fraction", type=float, default=0.2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 0.0 <= args.max_failure_fraction < 1.0:
        parser.error("--max-failure-fraction must be in [0, 1)")
    return args


def _stable_rank(seed: int, episode: CosmosRolloutEpisode) -> bytes:
    return hashlib.sha256(f"{seed}:{episode.path.name}".encode()).digest()


def select_failure_capped_reference(
    episodes: Sequence[CosmosRolloutEpisode],
    *,
    max_failure_fraction: float,
    seed: int,
) -> list[CosmosRolloutEpisode]:
    """Reproduce the World Pilot loader's deterministic failure cap."""

    successes = [episode for episode in episodes if episode.success]
    failures = [episode for episode in episodes if not episode.success]
    max_failures = int(
        len(successes)
        * float(max_failure_fraction)
        / max(1e-12, 1.0 - float(max_failure_fraction))
    )
    max_failures = min(max_failures, len(failures))
    failures_by_task: dict[int, list[CosmosRolloutEpisode]] = defaultdict(list)
    for episode in failures:
        failures_by_task[episode.task_id].append(episode)
    quotas = {
        task_id: max_failures * len(task_failures) / max(1, len(failures))
        for task_id, task_failures in failures_by_task.items()
    }
    counts = {task_id: int(quota) for task_id, quota in quotas.items()}
    remainder = max_failures - sum(counts.values())
    for task_id in sorted(
        quotas,
        key=lambda value: (-(quotas[value] - counts[value]), value),
    )[:remainder]:
        counts[task_id] += 1
    selected_failures = []
    for task_id, task_failures in failures_by_task.items():
        selected_failures.extend(
            sorted(task_failures, key=lambda item: _stable_rank(seed, item))[
                : counts[task_id]
            ]
        )
    return sorted(successes + selected_failures, key=lambda item: item.path.name)


def select_matched_sources(
    reference: Sequence[CosmosRolloutEpisode],
    cosmos: Sequence[CosmosRolloutEpisode],
    *,
    seed: int,
) -> tuple[
    list[CosmosRolloutEpisode], list[CosmosRolloutEpisode], list[dict[str, Any]]
]:
    """Match Cosmos to a reference cohort in every task/outcome cell."""

    selected_reference = []
    selected_cosmos = []
    cells = []
    for task_id in range(10):
        for success in (True, False):
            reference_cell = [
                episode
                for episode in reference
                if episode.task_id == task_id and episode.success == success
            ]
            cosmos_cell = [
                episode
                for episode in cosmos
                if episode.task_id == task_id and episode.success == success
            ]
            count = min(len(reference_cell), len(cosmos_cell))
            if count == 0:
                raise ValueError(
                    "Empty matched task/outcome cell: "
                    f"task_id={task_id}, success={success}"
                )
            reference_choice = sorted(
                reference_cell, key=lambda item: _stable_rank(seed, item)
            )[:count]
            cosmos_choice = sorted(
                cosmos_cell, key=lambda item: _stable_rank(seed, item)
            )[:count]
            selected_reference.extend(reference_choice)
            selected_cosmos.extend(cosmos_choice)
            cells.append(
                {
                    "task_id": task_id,
                    "success": success,
                    "selected_per_source": count,
                    "self_available": len(reference_cell),
                    "cosmos_available": len(cosmos_cell),
                }
            )
    return selected_reference, selected_cosmos, cells


def main() -> None:
    args = _args()
    self_source = args.self_source_dir.expanduser().resolve()
    cosmos_source = args.cosmos_source_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"Cohort manifest exists; use --overwrite: {output}")
    suites = {str(args.suite)}
    all_self = read_cosmos_rollout_episodes(self_source, suites=suites)
    all_cosmos = read_cosmos_rollout_episodes(cosmos_source, suites=suites)
    reference = select_failure_capped_reference(
        all_self,
        max_failure_fraction=float(args.max_failure_fraction),
        seed=int(args.seed),
    )
    selected_self, selected_cosmos, cells = select_matched_sources(
        reference,
        all_cosmos,
        seed=int(args.seed),
    )
    payload = {
        "schema_version": "rlinf.recap-rollout-source-match.v1",
        "seed": int(args.seed),
        "suite": str(args.suite),
        "max_failure_fraction": float(args.max_failure_fraction),
        "matching": "exact per task and success/failure outcome",
        "source_fingerprints": {
            "self": cosmos_rollout_fingerprint(self_source),
            "cosmos": cosmos_rollout_fingerprint(cosmos_source),
        },
        "cells": cells,
        "self": [episode.to_dict() for episode in selected_self],
        "cosmos": [episode.to_dict() for episode in selected_cosmos],
        "summary": {
            "episodes_per_source": len(selected_self),
            "successes_per_source": sum(item.success for item in selected_self),
            "failures_per_source": sum(not item.success for item in selected_self),
            "self_frames": sum(item.num_frames for item in selected_self),
            "cosmos_frames": sum(item.num_frames for item in selected_cosmos),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    print(output)


if __name__ == "__main__":
    main()
