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

"""Plot whether Cosmos values separate successful from failed episodes."""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SUCCESS_COLOR = "#2a78d6"
FAILURE_COLOR = "#eb6834"
INK = "#3d3d3a"
MUTED = "#8a8980"
GRID = "#e6e5df"
NUM_BINS = 20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--examples-per-outcome", type=int, default=4)
    return parser.parse_args()


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Return P(positive > negative) with ties counted as one half."""

    if len(positive) == 0 or len(negative) == 0:
        return float("nan")
    values = np.concatenate([positive, negative])
    order = values.argsort(kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start
        while (
            stop + 1 < len(values) and sorted_values[stop + 1] == sorted_values[start]
        ):
            stop += 1
        ranks[order[start : stop + 1]] = 0.5 * (start + stop) + 1.0
        start = stop + 1
    rank_sum = ranks[: len(positive)].sum()
    return float(
        (rank_sum - len(positive) * (len(positive) + 1) / 2)
        / (len(positive) * len(negative))
    )


def binned(values: np.ndarray) -> np.ndarray:
    """Average one episode's values into fixed progress bins."""

    edges = np.linspace(0, len(values), NUM_BINS + 1).astype(int)
    return np.array(
        [
            values[a:b].mean() if b > a else values[min(a, len(values) - 1)]
            for a, b in zip(edges[:-1], edges[1:])
        ]
    )


def style(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=8)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load(manifest_path: Path) -> dict[int, dict[str, list[dict[str, np.ndarray]]]]:
    manifest = json.loads(manifest_path.read_text())
    by_task: dict[int, dict[str, list]] = collections.defaultdict(
        lambda: {"S": [], "F": []}
    )
    for entry in manifest["episodes"]:
        with h5py.File(entry["sidecar"], "r") as handle:
            episode = {
                key: handle[key][()]
                for key in ("cosmos_value", "calibrated_value", "value_target")
            }
        episode["name"] = entry["episode"]
        by_task[entry["task_id"]]["S" if entry["success"] else "F"].append(episode)
    return by_task


def plot_bands(by_task, key: str, title: str, path: Path, with_target: bool) -> None:
    tasks = sorted(by_task)
    fig, axes = plt.subplots(2, 5, figsize=(18, 7), sharex=True)
    x = (np.arange(NUM_BINS) + 0.5) / NUM_BINS
    for ax, task in zip(axes.flat, tasks):
        for outcome, color, label in (
            ("S", SUCCESS_COLOR, "success"),
            ("F", FAILURE_COLOR, "failure"),
        ):
            episodes = by_task[task][outcome]
            if not episodes:
                continue
            curves = np.stack([binned(ep[key]) for ep in episodes])
            low, mid, high = np.percentile(curves, [25, 50, 75], axis=0)
            ax.fill_between(x, low, high, color=color, alpha=0.18, linewidth=0)
            ax.plot(
                x, mid, color=color, linewidth=2, label=f"{label} (n={len(episodes)})"
            )
            if with_target:
                target = np.median(
                    np.stack([binned(ep["value_target"]) for ep in episodes]), axis=0
                )
                ax.plot(x, target, color=color, linewidth=1.2, linestyle="--")
        ax.set_title(f"task {task}", color=INK, fontsize=10, loc="left")
        ax.legend(fontsize=7, frameon=False, loc="lower right")
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("episode progress", color=INK, fontsize=9)
    subtitle = "median line, 25–75% band"
    if with_target:
        subtitle += "; dashed = median regression target"
    fig.suptitle(f"{title}  ({subtitle})", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_auc(by_task, path: Path) -> dict[int, list[float]]:
    tasks = sorted(by_task)
    x = (np.arange(NUM_BINS) + 0.5) / NUM_BINS
    fig, axes = plt.subplots(2, 5, figsize=(18, 7), sharex=True, sharey=True)
    curves = {}
    for ax, task in zip(axes.flat, tasks):
        success = np.stack([binned(ep["cosmos_value"]) for ep in by_task[task]["S"]])
        failure = np.stack([binned(ep["cosmos_value"]) for ep in by_task[task]["F"]])
        curve = [auc(success[:, b], failure[:, b]) for b in range(NUM_BINS)]
        curves[task] = curve
        ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
        ax.plot(x, curve, color=SUCCESS_COLOR, linewidth=2)
        ax.set_ylim(0, 1)
        ax.set_title(
            f"task {task}  (nS={len(success)}, nF={len(failure)})",
            color=INK,
            fontsize=10,
            loc="left",
        )
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("episode progress", color=INK, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("AUC  P(V_success > V_failure)", color=INK, fontsize=9)
    fig.suptitle(
        "Can raw Cosmos value tell success from failure at each point in the "
        "episode?  (0.5 = chance, 1.0 = perfect)",
        color=INK,
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return curves


def plot_examples(by_task, task: int, count: int, path: Path) -> None:
    fig, axes = plt.subplots(2, count, figsize=(4.5 * count, 6.5), sharey=True)
    rng = np.random.default_rng(0)
    for row, (outcome, color, label) in enumerate(
        (("S", SUCCESS_COLOR, "success"), ("F", FAILURE_COLOR, "failure"))
    ):
        episodes = by_task[task][outcome]
        picks = rng.choice(len(episodes), size=min(count, len(episodes)), replace=False)
        for col in range(count):
            ax = axes[row, col]
            style(ax)
            if col >= len(picks):
                ax.set_visible(False)
                continue
            ep = episodes[picks[col]]
            t = np.arange(len(ep["value_target"]))
            ax.plot(
                t,
                ep["value_target"],
                color=MUTED,
                linewidth=1.5,
                linestyle="--",
                label="target",
            )
            ax.plot(
                t,
                ep["calibrated_value"],
                color=color,
                linewidth=2,
                label="calibrated V",
            )
            ax.set_title(
                f"{label}: ep={ep['name'].split('--ep=')[1].split('--')[0]}",
                color=INK,
                fontsize=9,
                loc="left",
            )
            ax.set_xlabel("frame", color=INK, fontsize=8)
            ax.legend(fontsize=7, frameon=False, loc="lower left")
    fig.suptitle(
        f"Task {task}: individual episodes, calibrated value vs target",
        color=INK,
        fontsize=12,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    by_task = load(args.manifest)
    plot_bands(
        by_task,
        "cosmos_value",
        "Raw Cosmos value by outcome",
        args.output_dir / "raw_value_bands.png",
        with_target=False,
    )
    plot_bands(
        by_task,
        "calibrated_value",
        "Calibrated value by outcome",
        args.output_dir / "calibrated_value_bands.png",
        with_target=True,
    )
    curves = plot_auc(by_task, args.output_dir / "auc_over_time.png")
    for task in sorted(by_task):
        plot_examples(
            by_task,
            task,
            args.examples_per_outcome,
            args.output_dir / f"examples_task{task}.png",
        )

    print(
        "task  nS  nF  AUC@0-25%  AUC@25-50%  AUC@50-75%  AUC@75-100%  "
        "whole-episode-mean-AUC"
    )
    quarter = NUM_BINS // 4
    for task in sorted(by_task):
        curve = np.asarray(curves[task])
        success = np.array([ep["cosmos_value"].mean() for ep in by_task[task]["S"]])
        failure = np.array([ep["cosmos_value"].mean() for ep in by_task[task]["F"]])
        parts = [np.nanmean(curve[i * quarter : (i + 1) * quarter]) for i in range(4)]
        print(
            f"{task:4d} {len(success):3d} {len(failure):3d}  "
            + "  ".join(f"{p:9.2f} " for p in parts)
            + f"  {auc(success, failure):9.2f}"
        )


if __name__ == "__main__":
    main()
