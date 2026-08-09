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

"""Plot OPD checkpoint success rate against training step."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

REPORT_DIR = Path(__file__).resolve().parent
REPO_ROOT = REPORT_DIR.parents[1]
DEFAULT_SUMMARY = (
    REPO_ROOT / "logs/eval/opd_spatial_full_20260804/summary.csv"
)
STEP_PATTERN = re.compile(r"^global_step_(\d+)$")
Z_95 = 1.959963984540054


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_SUMMARY,
        help="Evaluation summary.csv produced by the OPD sweep.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPORT_DIR,
        help="Directory for the figure, plot data, and export manifest.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    """Return a file's SHA-256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        for chunk in iter(lambda: input_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wilson_interval(successes: int, total: int) -> tuple[float, float]:
    """Compute the two-sided 95% Wilson score interval."""
    proportion = successes / total
    denominator = 1.0 + Z_95**2 / total
    center = (proportion + Z_95**2 / (2.0 * total)) / denominator
    radius = (
        Z_95
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + Z_95**2 / (4.0 * total**2)
        )
        / denominator
    )
    return center - radius, center + radius


def load_results(summary_path: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Load completed baseline/checkpoint rows and the teacher row."""
    checkpoints: list[dict[str, object]] = []
    teacher: dict[str, object] | None = None

    with summary_path.open(newline="", encoding="utf-8") as summary_file:
        for source_row in csv.DictReader(summary_file):
            if source_row["status"] != "completed":
                continue
            label = source_row["label"]
            if label == "baseline":
                step = 0
                series = "baseline"
            elif match := STEP_PATTERN.match(label):
                step = int(match.group(1))
                series = "checkpoint"
            elif label == "teacher":
                step = None
                series = "teacher"
            else:
                continue

            total = int(round(float(source_row["eval/num_trajectories"])))
            success_rate = float(source_row["eval/success_once"])
            successes = int(round(success_rate * total))
            ci_low, ci_high = wilson_interval(successes, total)
            row: dict[str, object] = {
                "series": series,
                "label": label,
                "step": step,
                "successes": successes,
                "num_trajectories": total,
                "success_rate": successes / total,
                "ci_95_low": ci_low,
                "ci_95_high": ci_high,
                "success_at_end": float(source_row["eval/success_at_end"]),
                "reward": float(source_row["eval/reward"]),
            }
            if series == "teacher":
                teacher = row
            else:
                checkpoints.append(row)

    checkpoints.sort(key=lambda row: int(row["step"]))
    if not checkpoints or checkpoints[0]["series"] != "baseline":
        raise ValueError("summary.csv does not contain a completed baseline")
    if teacher is None:
        raise ValueError("summary.csv does not contain a completed teacher")
    return checkpoints, teacher


def write_plot_data(
    output_path: Path,
    checkpoints: list[dict[str, object]],
    teacher: dict[str, object],
) -> None:
    """Write the exact values used by the chart."""
    fieldnames = [
        "series",
        "label",
        "step",
        "successes",
        "num_trajectories",
        "success_rate",
        "ci_95_low",
        "ci_95_high",
        "success_at_end",
        "reward",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in [*checkpoints, teacher]:
            writer.writerow(row)


def render_chart(
    output_dir: Path,
    checkpoints: list[dict[str, object]],
    teacher: dict[str, object],
) -> list[Path]:
    """Render deterministic PNG, SVG, and PDF exports."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titleweight": "bold",
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "svg.hashsalt": "opd-spatial-full-20260804",
        }
    )

    steps = [int(row["step"]) for row in checkpoints]
    rates = [100.0 * float(row["success_rate"]) for row in checkpoints]
    ci_lows = [100.0 * float(row["ci_95_low"]) for row in checkpoints]
    ci_highs = [100.0 * float(row["ci_95_high"]) for row in checkpoints]
    yerr = [
        [rate - low for rate, low in zip(rates, ci_lows, strict=True)],
        [high - rate for rate, high in zip(rates, ci_highs, strict=True)],
    ]
    teacher_rate = 100.0 * float(teacher["success_rate"])
    teacher_low = 100.0 * float(teacher["ci_95_low"])
    teacher_high = 100.0 * float(teacher["ci_95_high"])

    fig, ax = plt.subplots(figsize=(10.0, 5.8), constrained_layout=True)
    ax.axhspan(
        teacher_low,
        teacher_high,
        color="#DC2626",
        alpha=0.065,
        linewidth=0,
        zorder=0,
    )
    ax.axhline(
        teacher_rate,
        color="#C2413B",
        linestyle=(0, (6, 4)),
        linewidth=2.0,
        label=f"Teacher upper bound ({teacher_rate:.1f}%)",
        zorder=1,
    )
    ax.errorbar(
        steps,
        rates,
        yerr=yerr,
        color="#2563EB",
        marker="o",
        markersize=6.5,
        markerfacecolor="white",
        markeredgewidth=2.0,
        linewidth=2.4,
        capsize=3.5,
        elinewidth=1.1,
        label="OPD student (95% Wilson CI)",
        zorder=3,
    )

    best_index = max(range(len(rates)), key=rates.__getitem__)
    ax.scatter(
        [steps[best_index]],
        [rates[best_index]],
        marker="*",
        s=190,
        color="#F59E0B",
        edgecolor="#92400E",
        linewidth=0.8,
        label=f"Best checkpoint: step {steps[best_index]}",
        zorder=5,
    )

    for step, rate in zip(steps, rates, strict=True):
        offset = -17 if step in {40, 50, 60, 80} else 10
        ax.annotate(
            f"{rate:.1f}",
            (step, rate),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=9.5,
            color="#1E3A8A",
            fontweight="bold" if step == steps[best_index] else "normal",
            zorder=6,
        )

    ax.text(
        1.5,
        teacher_rate + 0.55,
        f"Teacher {teacher_rate:.1f}%",
        color="#9F2D27",
        fontsize=10,
        fontweight="bold",
        va="bottom",
    )
    ax.text(
        steps[best_index] - 1.0,
        rates[best_index] + 1.7,
        f"Best {rates[best_index]:.1f}%",
        color="#92400E",
        fontsize=10,
        fontweight="bold",
        ha="right",
        va="bottom",
    )

    ax.set_title("OPD Success Rate vs. Training Step on LIBERO-Spatial")
    ax.set_xlabel("Training step (baseline = 0)")
    ax.set_ylabel("Success rate, success_once (%)")
    ax.set_xticks(steps)
    ax.set_xlim(-3, max(steps) + 4)
    ax.set_ylim(68, 97)
    ax.set_yticks([70, 75, 80, 85, 90, 95])
    ax.grid(axis="y", color="#CBD5E1", alpha=0.7, linewidth=0.8)
    ax.grid(axis="x", visible=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=9.5)
    ax.text(
        0.0,
        -0.19,
        "Each point uses 500 fixed evaluation trajectories; shaded band is the teacher's 95% Wilson CI.",
        transform=ax.transAxes,
        fontsize=9,
        color="#475569",
    )

    output_paths = [
        output_dir / "opd_success_vs_step.png",
        output_dir / "opd_success_vs_step.svg",
        output_dir / "opd_success_vs_step.pdf",
    ]
    fig.savefig(
        output_paths[0],
        dpi=240,
        facecolor="white",
        metadata={"Software": "matplotlib", "Title": "OPD success vs. step"},
    )
    fig.savefig(
        output_paths[1],
        facecolor="white",
        metadata={
            "Title": "OPD success vs. step",
            "Creator": "matplotlib",
            "Date": None,
        },
    )
    fig.savefig(
        output_paths[2],
        facecolor="white",
        metadata={
            "Title": "OPD success vs. step",
            "Author": "RLinf OPD experiment",
            "Creator": "matplotlib",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)
    return output_paths


def write_manifest(
    output_path: Path,
    summary_path: Path,
    plot_data_path: Path,
    figure_paths: list[Path],
) -> None:
    """Write export provenance and file digests."""
    manifest = {
        "source": {
            "path": str(summary_path.resolve()),
            "sha256": sha256(summary_path),
        },
        "metric": "eval/success_once",
        "confidence_interval": "two-sided 95% Wilson score interval",
        "teacher_treatment": "horizontal dashed reference line with CI band",
        "exports": [
            {
                "path": path.name,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in [plot_data_path, *figure_paths]
        ],
    }
    with output_path.open("w", encoding="utf-8") as output_file:
        json.dump(manifest, output_file, ensure_ascii=False, indent=2)
        output_file.write("\n")


def main() -> None:
    """Generate chart exports and provenance files."""
    args = parse_args()
    summary_path = args.summary.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoints, teacher = load_results(summary_path)
    plot_data_path = output_dir / "plot_data.csv"
    write_plot_data(plot_data_path, checkpoints, teacher)
    figure_paths = render_chart(output_dir, checkpoints, teacher)
    write_manifest(
        output_dir / "export_manifest.json",
        summary_path,
        plot_data_path,
        figure_paths,
    )
    for path in [plot_data_path, *figure_paths, output_dir / "export_manifest.json"]:
        print(path)


if __name__ == "__main__":
    main()
