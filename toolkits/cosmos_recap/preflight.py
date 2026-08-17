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

"""Validate local datasets and checkpoints for Cosmos-conditioned RECAP."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rlinf.data.cosmos_recap import (
    LIBERO_SUITES,
    build_libero_task_mapping,
    inspect_pi05_checkpoint,
    parse_cosmos_episode_filename,
    read_lerobot_v3_episodes,
)


@dataclass
class ValidationMessages:
    """Errors and warnings accumulated during validation."""

    errors: list[str]
    warnings: list[str]

    @classmethod
    def create(cls) -> "ValidationMessages":
        """Create an empty message collection."""

        return cls(errors=[], warnings=[])


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("datasets"))
    parser.add_argument("--model-root", type=Path, default=Path("model"))
    parser.add_argument(
        "--norm-stats",
        type=Path,
        default=Path("datasets/derived/cosmos_recap/libero_10/norm_stats.json"),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path(
            "model/openpi-assets/.cache/openpi/big_vision/paligemma_tokenizer.model"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/cosmos_recap_phase1_20260810/asset_manifest.json"),
    )
    parser.add_argument(
        "--allow-missing-derived",
        action="store_true",
        help="Report missing norm stats/tokenizer as warnings instead of errors.",
    )
    return parser.parse_args()


def _path_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "exists": path.exists(),
        "is_symlink": path.is_symlink(),
        "resolved_path": str(path.resolve(strict=False)),
    }


def _validate_hfd_manifest(
    root: Path,
    messages: ValidationMessages,
) -> dict[str, Any]:
    manifest_path = root / ".hfd" / "manifest"
    result = {
        "path": str(root),
        "manifest": str(manifest_path),
        "file_count": 0,
        "total_bytes": 0,
        "missing": [],
        "size_mismatches": [],
    }
    if not manifest_path.is_file():
        messages.warnings.append(f"HFD manifest is absent: {manifest_path}")
        return result
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            size_text, relative = line.split("\t", maxsplit=1)
            expected_size = int(size_text)
        except ValueError as exc:
            messages.errors.append(
                f"Malformed HFD manifest line in {manifest_path}: {line}"
            )
            raise ValueError(messages.errors[-1]) from exc
        path = root / relative
        result["file_count"] += 1
        result["total_bytes"] += expected_size
        if not path.is_file():
            result["missing"].append(relative)
        elif path.stat().st_size != expected_size:
            result["size_mismatches"].append(
                {
                    "path": relative,
                    "expected": expected_size,
                    "actual": path.stat().st_size,
                }
            )
    if result["missing"]:
        messages.errors.append(
            f"HFD files are missing below {root}: {result['missing']}"
        )
    if result["size_mismatches"]:
        messages.errors.append(
            f"HFD files have unexpected sizes below {root}: {result['size_mismatches']}"
        )
    aria2_markers = sorted(root.rglob("*.aria2"))
    if aria2_markers:
        messages.warnings.append(
            "aria2 control files remain although manifest sizes pass: "
            + ", ".join(str(path) for path in aria2_markers)
        )
    return result


def _scan_cosmos_rollouts(
    root: Path,
    messages: ValidationMessages,
) -> dict[str, Any]:
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - dependency error is explicit
        raise ImportError("h5py is required for Cosmos dataset preflight") from exc

    episode_dir = root / "all_episodes"
    files = sorted(episode_dir.glob("*.hdf5"))
    if not files:
        messages.errors.append(f"No Cosmos rollout HDF5 files found in {episode_dir}")
        return {}
    suites = defaultdict(
        lambda: {
            "episodes": 0,
            "frames": 0,
            "success_episodes": 0,
            "failure_episodes": 0,
            "success_frames": 0,
            "failure_frames": 0,
        }
    )
    for path in files:
        identity = parse_cosmos_episode_filename(path)
        with h5py.File(path, "r") as episode:
            required = {
                "actions": (None, 7),
                "proprio": (None, 9),
                "primary_images_jpeg": (None,),
                "wrist_images_jpeg": (None,),
            }
            for key, expected_shape in required.items():
                if key not in episode:
                    messages.errors.append(f"Dataset {key!r} is missing from {path}")
                    continue
                actual = episode[key].shape
                if len(actual) != len(expected_shape) or any(
                    expected is not None and expected != current
                    for current, expected in zip(actual, expected_shape, strict=True)
                ):
                    messages.errors.append(
                        f"Dataset {key!r} has shape {actual} in {path}; "
                        f"expected {expected_shape}"
                    )
            frames = int(episode["actions"].shape[0])
            attribute_success = bool(episode.attrs.get("success"))
            if attribute_success != identity.success:
                messages.errors.append(f"Filename/attribute success mismatch: {path}")
            if "task_description" not in episode.attrs:
                messages.errors.append(f"task_description is missing from {path}")
        suite = suites[identity.suite]
        suite["episodes"] += 1
        suite["frames"] += frames
        outcome = "success" if identity.success else "failure"
        suite[f"{outcome}_episodes"] += 1
        suite[f"{outcome}_frames"] += frames
    return {
        "path": str(root),
        "episode_count": len(files),
        "frame_count": sum(item["frames"] for item in suites.values()),
        "suites": dict(sorted(suites.items())),
    }


def _scan_lerobot_v3(root: Path, messages: ValidationMessages) -> dict[str, Any]:
    suites = {}
    for suite_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        info_path = suite_dir / "meta" / "info.json"
        tasks_path = suite_dir / "meta" / "tasks.parquet"
        if not info_path.is_file() or not tasks_path.is_file():
            continue
        info = json.loads(info_path.read_text(encoding="utf-8"))
        data_files = sorted((suite_dir / "data").glob("chunk-*/*.parquet"))
        primary_videos = sorted(
            (suite_dir / "videos" / "observation.images.image").glob("chunk-*/*.mp4")
        )
        wrist_videos = sorted(
            (suite_dir / "videos" / "observation.images.wrist_image").glob(
                "chunk-*/*.mp4"
            )
        )
        if not data_files:
            messages.errors.append(f"LeRobot Parquet shards are missing: {suite_dir}")
        if not primary_videos or not wrist_videos:
            messages.errors.append(f"LeRobot video shards are missing: {suite_dir}")
        episodes = read_lerobot_v3_episodes(suite_dir)
        suites[suite_dir.name] = {
            "path": str(suite_dir),
            "codebase_version": info.get("codebase_version"),
            "episodes": int(info["total_episodes"]),
            "frames": int(info["total_frames"]),
            "tasks": int(info["total_tasks"]),
            "fps": info.get("fps"),
            "data_files": len(data_files),
            "primary_video_files": len(primary_videos),
            "wrist_video_files": len(wrist_videos),
            "episode_metadata_count": len(episodes),
            "episode_metadata_frames": sum(episode.length for episode in episodes),
        }
    missing_suites = (set(LIBERO_SUITES) | {"libero_90"}) - set(suites)
    if missing_suites:
        messages.errors.append(f"LeRobot suites are missing: {sorted(missing_suites)}")
    return {
        "path": str(root),
        "episode_count": sum(item["episodes"] for item in suites.values()),
        "frame_count": sum(item["frames"] for item in suites.values()),
        "suites": suites,
    }


def _load_norm_stats(path: Path, messages: ValidationMessages) -> dict[str, Any]:
    if not path.is_file():
        messages.errors.append(f"OpenPI normalization statistics are missing: {path}")
        return _path_record(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    manifest_path = path.with_name("norm_stats.manifest.json")
    if not manifest_path.is_file():
        messages.errors.append(f"Normalization provenance is missing: {manifest_path}")
        provenance = {}
    else:
        provenance = json.loads(manifest_path.read_text(encoding="utf-8"))
    norm_stats = payload.get("norm_stats", {})
    for group, width in (("state", 8), ("actions", 7)):
        if group not in norm_stats:
            messages.errors.append(f"norm_stats.{group} is missing from {path}")
            continue
        for statistic in ("mean", "std", "q01", "q99"):
            values = norm_stats[group].get(statistic)
            if values is None or len(values) != width:
                messages.errors.append(
                    f"norm_stats.{group}.{statistic} must have width {width}: {path}"
                )
    return {
        **_path_record(path),
        "manifest_path": str(manifest_path),
        "schema_version": provenance.get("schema_version"),
        "dataset_fingerprint": provenance.get("dataset_fingerprint"),
        "task_indices": provenance.get("task_indices"),
        "num_transitions": provenance.get("num_transitions"),
        "num_trajectories": provenance.get("num_trajectories"),
    }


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


def run_preflight(args: argparse.Namespace) -> dict[str, Any]:
    """Run the complete local asset validation."""

    messages = ValidationMessages.create()
    data_root = args.data_root.expanduser().resolve()
    model_root = args.model_root.expanduser().resolve()
    cosmos_dataset = data_root / "LIBERO-Cosmos-Policy"
    lerobot_dataset = data_root / "LIBERO_LeRobot_v3"
    pi05_model = model_root / "pi05_true_base_starvla"
    required_models = {
        "pi05_true_base_starvla": pi05_model,
        "cosmos_policy": model_root / "Cosmos-Policy-LIBERO-Predict2-2B",
        "cosmos_predict2_base": model_root / "Cosmos-Predict2-2B-Video2World",
        "opd_student": model_root / "RLinf-OpenVLAOFT-LIBERO-130-Base-Lora",
        "opd_teacher": model_root / "RLinf-OpenVLAOFT-LIBERO-130",
    }
    for name, path in required_models.items():
        if not path.exists():
            messages.errors.append(f"Required model {name!r} is missing: {path}")

    model_manifests = {
        name: _validate_hfd_manifest(path, messages)
        for name, path in required_models.items()
        if path.exists()
    }
    pi05_inspection = inspect_pi05_checkpoint(pi05_model) if pi05_model.exists() else {}
    if pi05_inspection and pi05_inspection["tensor_count"] != 813:
        messages.errors.append(
            "Unexpected PI0.5 tensor count: "
            f"{pi05_inspection['tensor_count']} (expected 813)"
        )
    if pi05_inspection.get("conversion_errors"):
        messages.errors.extend(pi05_inspection["conversion_errors"])

    derived_errors_start = len(messages.errors)
    norm_stats = _load_norm_stats(args.norm_stats.expanduser().resolve(), messages)
    tokenizer = args.tokenizer.expanduser().resolve()
    if not tokenizer.is_file():
        messages.errors.append(f"PaliGemma tokenizer is missing: {tokenizer}")
    if args.allow_missing_derived and len(messages.errors) > derived_errors_start:
        derived_errors = messages.errors[derived_errors_start:]
        del messages.errors[derived_errors_start:]
        messages.warnings.extend(derived_errors)

    task_mapping = build_libero_task_mapping(cosmos_dataset, lerobot_dataset)
    identity_mismatches = [
        item for item in task_mapping if item.cosmos_task_id != item.lerobot_task_id
    ]
    payload = {
        "schema_version": "rlinf.cosmos-recap.asset-manifest.v1",
        "ready": not messages.errors,
        "paths": {
            "data_root": _path_record(data_root),
            "model_root": _path_record(model_root),
            "cosmos_dataset": _path_record(cosmos_dataset),
            "lerobot_dataset": _path_record(lerobot_dataset),
            "tokenizer": _path_record(tokenizer),
        },
        "datasets": {
            "cosmos_policy": _scan_cosmos_rollouts(cosmos_dataset, messages),
            "lerobot_v3": _scan_lerobot_v3(lerobot_dataset, messages),
        },
        "models": {
            "manifests": model_manifests,
            "pi05": pi05_inspection,
        },
        "normalization": norm_stats,
        "task_mapping": {
            "join_key": "normalized task description",
            "count": len(task_mapping),
            "numeric_id_mismatch_count": len(identity_mismatches),
            "items": [item.to_dict() for item in task_mapping],
        },
        "errors": messages.errors,
        "warnings": messages.warnings,
    }
    payload["ready"] = not payload["errors"]
    return payload


def main() -> None:
    """Validate assets, write a manifest, and return a useful exit status."""

    args = parse_args()
    payload = run_preflight(args)
    _atomic_write_json(args.output, payload)
    status = "READY" if payload["ready"] else "NOT READY"
    print(f"Cosmos-RECAP preflight: {status}")
    print(f"Manifest: {args.output}")
    print(
        f"Task mappings: {payload['task_mapping']['count']} "
        f"({payload['task_mapping']['numeric_id_mismatch_count']} id mismatches)"
    )
    for warning in payload["warnings"]:
        print(f"WARNING: {warning}")
    for error in payload["errors"]:
        print(f"ERROR: {error}")
    if payload["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
