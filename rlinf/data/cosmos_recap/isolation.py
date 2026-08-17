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

"""Small, deterministic helpers for isolating bad Cosmos data artifacts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any


def describe_exception(exc: BaseException) -> str:
    """Return a compact, stable exception description for manifests."""

    return f"{type(exc).__name__}: {exc}"


def record_isolation_issue(
    issues: list[dict[str, Any]],
    *,
    path: str | Path,
    stage: str,
    exc: BaseException,
    **identity: Any,
) -> dict[str, Any]:
    """Append and return one structured rejected-artifact record."""

    issue = {
        "path": str(Path(path).expanduser()),
        "stage": str(stage),
        "status": "isolated",
        "error": describe_exception(exc),
        **identity,
    }
    issues.append(issue)
    return issue


def quarantine_file(
    path: str | Path,
    quarantine_dir: str | Path,
    *,
    relative_to: str | Path | None = None,
) -> Path | None:
    """Move one invalid cache artifact into a non-consumable quarantine path.

    The original relative layout is retained when ``relative_to`` is given.
    The ``.invalid`` suffix keeps quarantined files out of normal cache globs.
    Existing quarantine files are never overwritten.

    Args:
        path: Candidate artifact to move.
        quarantine_dir: Root directory for rejected artifacts.
        relative_to: Optional root used to preserve the source layout.

    Returns:
        The quarantine path, or ``None`` when ``path`` no longer exists.
    """

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        return None
    root = Path(quarantine_dir).expanduser().resolve()
    if relative_to is None:
        relative = Path(source.name)
    else:
        try:
            relative = source.relative_to(Path(relative_to).expanduser().resolve())
        except ValueError:
            relative = Path(source.name)
    destination = root / relative
    destination = destination.with_name(destination.name + ".invalid")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        stem = destination.name
        index = 1
        while True:
            candidate = destination.with_name(f"{stem}.{index}")
            if not candidate.exists():
                destination = candidate
                break
            index += 1
    os.replace(source, destination)
    return destination


def manifest_status(*, fatal: bool, issue_count: int) -> str:
    """Return the manifest status while distinguishing isolated failures."""

    if fatal:
        return "failed"
    if issue_count:
        return "passed_with_isolations"
    return "passed"


__all__ = [
    "describe_exception",
    "manifest_status",
    "quarantine_file",
    "record_isolation_issue",
]
