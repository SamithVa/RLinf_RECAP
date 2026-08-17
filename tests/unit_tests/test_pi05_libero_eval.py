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

"""Unit tests for the local PI0.5 LIBERO evaluation reports."""

import json
from pathlib import Path

from evaluations.summarize_pi05_fewshot_eval import (
    _atomic_write_text,
    _discover_steps,
    _discover_suites,
    collect_task_rows,
)


def _write_result(
    eval_root: Path,
    *,
    suite: str,
    step: int,
    task_results: list[dict],
) -> None:
    target_dir = eval_root / suite / f"global_step_{step}"
    target_dir.mkdir(parents=True)
    (target_dir / "eval_metrics.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "suite": suite,
                "step": step,
                "checkpoint_path": f"/checkpoints/global_step_{step}/weights.pt",
                "metrics": {"eval/success_once": 0.5},
                "task_results": task_results,
            }
        ),
        encoding="utf-8",
    )
    (target_dir / "COMPLETED").touch()


def test_discover_steps_uses_selected_suite_directories(tmp_path, monkeypatch):
    """Discover checkpoint steps without relying on hard-coded schedules."""
    monkeypatch.delenv("RLINF_PI05_FEWSHOT_EVAL_STEPS", raising=False)
    _write_result(
        tmp_path,
        suite="libero_spatial",
        step=6000,
        task_results=[],
    )
    _write_result(
        tmp_path,
        suite="libero_spatial",
        step=2000,
        task_results=[],
    )

    assert _discover_steps(tmp_path, ("libero_spatial",)) == (2000, 6000)


def test_discover_steps_unions_parallel_launcher_steps(tmp_path, monkeypatch):
    """Do not let one launcher's step subset hide another launcher's results."""
    monkeypatch.setenv("RLINF_PI05_FEWSHOT_EVAL_STEPS", "12000,14000")
    _write_result(
        tmp_path,
        suite="libero_spatial",
        step=2000,
        task_results=[],
    )

    assert _discover_steps(tmp_path, ("libero_spatial",)) == (2000, 12000, 14000)


def test_discover_suites_unions_requested_and_existing(tmp_path, monkeypatch):
    """Retain suites already written by another launcher."""
    (tmp_path / "libero_spatial").mkdir()
    monkeypatch.setenv("RLINF_PI05_FEWSHOT_EVAL_SUITES", "libero_goal")

    assert _discover_suites(tmp_path) == ("libero_spatial", "libero_goal")


def test_atomic_write_text_replaces_complete_document(tmp_path):
    """Replace a report without leaving temporary fragments behind."""
    report_path = tmp_path / "summary.json"
    report_path.write_text("stale", encoding="utf-8")

    _atomic_write_text(report_path, '{"status": "complete"}\n')

    assert json.loads(report_path.read_text(encoding="utf-8")) == {"status": "complete"}
    assert list(tmp_path.iterdir()) == [report_path]


def test_collect_task_rows_keeps_counts_and_identity(tmp_path):
    """Keep per-task counts and language labels in the global report."""
    task_result = {
        "task_id": 3,
        "task_name": "pick_up_the_bowl",
        "language": "pick up the bowl",
        "num_successes": 7,
        "num_trajectories": 10,
        "success_rate": 0.7,
    }
    _write_result(
        tmp_path,
        suite="libero_goal",
        step=2000,
        task_results=[task_result],
    )

    rows = collect_task_rows(tmp_path, (2000,), ("libero_goal",))

    assert rows == [
        {
            "suite": "libero_goal",
            "label": "global_step_2000",
            "step": 2000,
            "checkpoint_path": "/checkpoints/global_step_2000/weights.pt",
            **task_result,
        }
    ]
