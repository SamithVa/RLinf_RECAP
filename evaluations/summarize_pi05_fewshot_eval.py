#!/usr/bin/env python3
# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Summarize a local PI0.5 LIBERO checkpoint evaluation run."""

from __future__ import annotations

import argparse
import csv
import fcntl
import io
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SUPPORTED_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
DEFAULT_STEPS = (1000, 2000, 3000, 4000, 5000)


def _atomic_write_text(path: Path, content: str) -> None:
    """Replace a report atomically so readers never observe partial output."""
    fd, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
    )
    temporary_path = Path(temporary_name)
    try:
        os.fchmod(fd, (path.stat().st_mode & 0o777) if path.exists() else 0o644)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as output_file:
            output_file.write(content)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


@contextmanager
def _summary_lock(eval_root: Path):
    """Serialize discovery and report writes across concurrent launchers."""
    lock_path = eval_root / ".summary.lock"
    with lock_path.open("a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _discover_suites(eval_root: Path) -> tuple[str, ...]:
    """Return the canonical union of requested and already-created suites."""
    raw_suites = os.environ.get("RLINF_PI05_FEWSHOT_EVAL_SUITES", "").strip()
    requested = set()
    if raw_suites:
        requested = {value.strip() for value in raw_suites.split(",") if value.strip()}
        unsupported = sorted(requested - set(SUPPORTED_SUITES))
        if unsupported:
            raise ValueError(f"Unsupported LIBERO suites: {unsupported}")

    discovered = {suite for suite in SUPPORTED_SUITES if (eval_root / suite).is_dir()}
    selected = requested | discovered
    if not selected:
        return SUPPORTED_SUITES
    return tuple(suite for suite in SUPPORTED_SUITES if suite in selected)


def _discover_steps(eval_root: Path, suites: tuple[str, ...]) -> tuple[int, ...]:
    """Return the sorted union of requested and already-created steps."""
    steps = set()
    raw_steps = os.environ.get("RLINF_PI05_FEWSHOT_EVAL_STEPS")
    if raw_steps:
        steps.update(
            int(value.strip()) for value in raw_steps.split(",") if value.strip()
        )

    for suite in suites:
        for target_dir in (eval_root / suite).glob("global_step_*"):
            try:
                steps.add(int(target_dir.name.removeprefix("global_step_")))
            except ValueError:
                continue
    return tuple(sorted(steps)) or DEFAULT_STEPS


def collect_rows(
    eval_root: Path,
    steps: tuple[int, ...],
    suites: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Collect one stable row for every expected suite/checkpoint pair."""
    rows = []
    for step in steps:
        label = f"global_step_{step}"
        for suite in suites:
            target_dir = eval_root / suite / label
            result_path = target_dir / "eval_metrics.json"
            if (target_dir / "COMPLETED").is_file() and result_path.is_file():
                with result_path.open(encoding="utf-8") as result_file:
                    result = json.load(result_file)
                if result.get("schema_version") == 2 and result.get("task_results"):
                    row = {
                        "suite": suite,
                        "label": label,
                        "step": step,
                        "status": "completed",
                        "elapsed_seconds": result.get("elapsed_seconds"),
                        "checkpoint_path": result.get("checkpoint_path"),
                        **result.get("metrics", {}),
                    }
                else:
                    row = {
                        "suite": suite,
                        "label": label,
                        "step": step,
                        "status": "stale",
                        "checkpoint_path": result.get("checkpoint_path", ""),
                    }
            else:
                row = {
                    "suite": suite,
                    "label": label,
                    "step": step,
                    "status": (
                        "failed" if (target_dir / "FAILED").is_file() else "pending"
                    ),
                    "checkpoint_path": "",
                }
            rows.append(row)
    return rows


def collect_task_rows(
    eval_root: Path,
    steps: tuple[int, ...],
    suites: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Collect one row per completed suite/checkpoint/task evaluation."""
    rows = []
    for step in steps:
        label = f"global_step_{step}"
        for suite in suites:
            target_dir = eval_root / suite / label
            result_path = target_dir / "eval_metrics.json"
            if not (target_dir / "COMPLETED").is_file() or not result_path.is_file():
                continue
            with result_path.open(encoding="utf-8") as result_file:
                result = json.load(result_file)
            if result.get("schema_version") != 2:
                continue
            for task_result in result.get("task_results", []):
                rows.append(
                    {
                        "suite": suite,
                        "label": label,
                        "step": step,
                        "checkpoint_path": result.get("checkpoint_path", ""),
                        **task_result,
                    }
                )
    return rows


def _write_long_outputs(eval_root: Path, rows: list[dict[str, Any]]) -> None:
    _atomic_write_text(
        eval_root / "summary.json",
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n",
    )

    preferred_columns = [
        "suite",
        "label",
        "step",
        "status",
        "eval/success_once",
        "eval/num_trajectories",
        "eval/success_at_end",
        "eval/episode_len",
        "eval/return",
        "elapsed_seconds",
        "checkpoint_path",
    ]
    discovered_columns = sorted({key for row in rows for key in row})
    columns = preferred_columns + [
        column for column in discovered_columns if column not in preferred_columns
    ]
    summary_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        summary_buffer,
        fieldnames=columns,
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerows(rows)
    _atomic_write_text(eval_root / "summary.csv", summary_buffer.getvalue())


def _matrix_rows(
    rows: list[dict[str, Any]],
    steps: tuple[int, ...],
    suites: tuple[str, ...],
    mean_column: str,
) -> list[dict[str, Any]]:
    by_pair = {(row["step"], row["suite"]): row for row in rows}
    matrix = []
    for step in steps:
        matrix_row: dict[str, Any] = {"step": step}
        completed_values = []
        for suite in suites:
            row = by_pair[(step, suite)]
            success = row.get("eval/success_once")
            matrix_row[suite] = success if row["status"] == "completed" else ""
            if row["status"] == "completed" and success is not None:
                completed_values.append(float(success))
        matrix_row[mean_column] = (
            sum(completed_values) / len(completed_values)
            if len(completed_values) == len(suites)
            else ""
        )
        matrix.append(matrix_row)
    return matrix


def _write_matrix_outputs(
    eval_root: Path,
    rows: list[dict[str, Any]],
    steps: tuple[int, ...],
    suites: tuple[str, ...],
) -> None:
    mean_column = (
        "four_suite_mean" if suites == SUPPORTED_SUITES else "selected_suite_mean"
    )
    matrix = _matrix_rows(rows, steps, suites, mean_column)
    columns = ["step", *suites, mean_column]
    matrix_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(matrix_buffer, fieldnames=columns)
    writer.writeheader()
    writer.writerows(matrix)
    _atomic_write_text(
        eval_root / "success_once_matrix.csv",
        matrix_buffer.getvalue(),
    )

    completed = sum(row["status"] == "completed" for row in rows)
    markdown_lines = [
        "# PI0.5 LIBERO evaluation",
        "",
        f"Completed: {completed}/{len(rows)} suite/checkpoint evaluations.",
        "",
        "| Step | "
        + " | ".join(suite.removeprefix("libero_") for suite in suites)
        + " | Mean |",
        "| ---: | " + " | ".join("---:" for _ in suites) + " | ---: |",
    ]
    for row in matrix:
        values = []
        for column in [*suites, mean_column]:
            value = row[column]
            values.append(f"{100 * float(value):.1f}%" if value != "" else "pending")
        markdown_lines.append(f"| {row['step']} | " + " | ".join(values) + " |")
    markdown_lines.append("")
    _atomic_write_text(eval_root / "summary.md", "\n".join(markdown_lines))


def _write_task_outputs(eval_root: Path, task_rows: list[dict[str, Any]]) -> None:
    """Write machine-readable and readable per-task success reports."""
    _atomic_write_text(
        eval_root / "task_success_rates.json",
        json.dumps(task_rows, indent=2, ensure_ascii=False) + "\n",
    )

    columns = [
        "suite",
        "label",
        "step",
        "task_id",
        "task_name",
        "language",
        "num_successes",
        "num_trajectories",
        "success_rate",
        "checkpoint_path",
    ]
    task_buffer = io.StringIO(newline="")
    writer = csv.DictWriter(
        task_buffer,
        fieldnames=columns,
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerows(task_rows)
    _atomic_write_text(
        eval_root / "task_success_rates.csv",
        task_buffer.getvalue(),
    )

    markdown_lines = [
        "# Per-task LIBERO success rates",
        "",
        "Each rate is backed by the exact success and trajectory counts.",
        "",
    ]
    current_group = None
    for row in task_rows:
        group = (row["step"], row["suite"])
        if group != current_group:
            if current_group is not None:
                markdown_lines.append("")
            markdown_lines.extend(
                [
                    f"## Step {row['step']} - {row['suite']}",
                    "",
                    "| Task | Success | Rate | Instruction |",
                    "| ---: | ---: | ---: | --- |",
                ]
            )
            current_group = group
        markdown_lines.append(
            f"| {row['task_id']} | {row['num_successes']}/"
            f"{row['num_trajectories']} | "
            f"{100.0 * float(row['success_rate']):.2f}% | "
            f"{row['language']} |"
        )
    if not task_rows:
        markdown_lines.append("No task-level results are complete yet.")
    markdown_lines.append("")
    _atomic_write_text(
        eval_root / "task_success_rates.md",
        "\n".join(markdown_lines),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("eval_root", type=Path)
    args = parser.parse_args()
    eval_root = args.eval_root.expanduser().resolve()
    eval_root.mkdir(parents=True, exist_ok=True)
    with _summary_lock(eval_root):
        suites = _discover_suites(eval_root)
        steps = _discover_steps(eval_root, suites)
        rows = collect_rows(eval_root, steps, suites)
        task_rows = collect_task_rows(eval_root, steps, suites)
        _write_long_outputs(eval_root, rows)
        _write_matrix_outputs(eval_root, rows, steps, suites)
        _write_task_outputs(eval_root, task_rows)
    completed = sum(row["status"] == "completed" for row in rows)
    print(
        f"Updated {eval_root / 'summary.csv'} and per-task report "
        f"({completed}/{len(rows)} complete)"
    )


if __name__ == "__main__":
    main()
