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

"""Render Cosmos RECAP advantage sidecars as annotated episode videos.

Reads the immutable advantage sidecars produced by
``toolkits/cosmos_recap/compute_recap_advantages.py`` and the matching source
rollout HDF5 files, then writes MP4 videos that overlay the per-frame
continuous advantage, its threshold, and the resulting positive/negative
label. A green border/overlay marks frames whose advantage is at/above the
threshold, so a viewer can eyeball whether the top-``positive_fraction`` rule
selects frames that look like progress.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
import sys  # noqa: E402

sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.gridspec as gridspec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from rlinf.data.cosmos_recap import (  # noqa: E402
    decode_cosmos_rollout_jpeg,
    parse_cosmos_episode_filename,
)

ADVANTAGE_FIELDS = (
    "advantage",
    "advantage_continuous",
    "calibrated_value",
    "cosmos_value",
    "normalized_return",
)


@dataclass(frozen=True)
class RenderedEpisode:
    """One sidecar plus its decoded camera frames."""

    sidecar_path: Path
    attrs: dict[str, Any]
    arrays: dict[str, np.ndarray]
    primary: list[np.ndarray]
    wrist: list[np.ndarray]

    @property
    def num_frames(self) -> int:
        return len(self.primary)


def parse_args() -> argparse.Namespace:
    """Parse rendering arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--advantages-dir",
        type=Path,
        default=Path("datasets/derived/cosmos_recap/advantages"),
    )
    parser.add_argument("--tag", default="recap_n10_q30_alltrain_fail300")
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=None,
        help="Override the source rollout root stored in each sidecar",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to results/<tag>",
    )
    parser.add_argument("--task-ids", type=int, action="append")
    parser.add_argument("--episode-ids", type=int, action="append")
    parser.add_argument(
        "--outcomes",
        choices=("all", "success", "failure"),
        default="failure",
        help="Which episode outcomes to render (default: failure)",
    )
    parser.add_argument(
        "--split",
        choices=("all", "train", "validation"),
        default="all",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=6,
        help="Number of episodes to render (0 renders all matches)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--no-wrist", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--no-preview", action="store_true")
    args = parser.parse_args()
    if args.fps < 1:
        parser.error("--fps must be positive")
    if args.frame_stride < 1:
        parser.error("--frame-stride must be positive")
    if args.num_episodes < 0:
        parser.error("--num-episodes must be non-negative")
    for name in ("task_ids", "episode_ids"):
        values = getattr(args, name)
        if values and min(values) < 0:
            parser.error(f"--{name.replace('_', '-')} must be non-negative")
    return args


def _import_h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - explicit runtime dependency
        raise ImportError("h5py is required to render advantage sidecars") from exc
    return h5py


def _attrs_dict(group) -> dict[str, Any]:
    return {key: group.attrs[key] for key in group.attrs.keys()}


def episode_identity(path: str | Path):
    """Parse the rollout identity encoded in a sidecar filename."""

    name = Path(path).name
    if name.endswith(".cosmos-advantage.hdf5"):
        name = name[: -len(".cosmos-advantage.hdf5")] + ".hdf5"
    return parse_cosmos_episode_filename(name)


def discover_sidecars(args: argparse.Namespace) -> list[Path]:
    """List complete advantage sidecars for a tag, filtered by identity."""

    h5py = _import_h5py()
    root = args.advantages_dir.expanduser().resolve()
    tag_dir = root / args.tag
    if not tag_dir.is_dir():
        raise FileNotFoundError(f"Advantage tag directory is missing: {tag_dir}")
    sidecars = sorted(tag_dir.glob("*/*.cosmos-advantage.hdf5"))
    if not sidecars:
        raise FileNotFoundError(f"No advantage sidecars below {tag_dir}")
    selected = []
    for path in sidecars:
        identity = episode_identity(path)
        if args.task_ids and identity.task_id not in args.task_ids:
            continue
        if args.episode_ids and identity.episode_id not in args.episode_ids:
            continue
        if args.outcomes != "all":
            wanted = args.outcomes == "success"
            if identity.success != wanted:
                continue
        if args.split != "all":
            with h5py.File(path, "r") as sidecar:
                split = str(sidecar.attrs.get("split", ""))
            if split != args.split:
                continue
        selected.append(path)
    if not selected:
        raise FileNotFoundError("No sidecars matched the requested filters")
    if args.num_episodes and args.num_episodes < len(selected):
        rng = np.random.default_rng(args.seed)
        selected = rng.choice(selected, args.num_episodes, replace=False).tolist()
        selected = sorted(selected)
    return selected


def _source_path(
    sidecar_path: Path, attrs: dict[str, Any], args: argparse.Namespace
) -> Path:
    stored = attrs.get("source_episode_path")
    if args.source_dir is not None:
        name = attrs.get(
            "source_episode", sidecar_path.stem.removesuffix(".cosmos-advantage")
        )
        return args.source_dir.expanduser().resolve() / name
    if not stored:
        raise ValueError(f"Sidecar has no source episode path: {sidecar_path}")
    return Path(str(stored)).expanduser().resolve()


def load_episode(sidecar_path: Path, args: argparse.Namespace) -> RenderedEpisode:
    """Load one sidecar and decode its source camera frames."""

    h5py = _import_h5py()
    with h5py.File(sidecar_path, "r") as sidecar:
        attrs = _attrs_dict(sidecar)
        arrays = {
            name: np.asarray(sidecar[name], dtype=np.float32)
            for name in ADVANTAGE_FIELDS
            if name in sidecar
        }
    source_path = _source_path(sidecar_path, attrs, args)
    if not source_path.is_file():
        raise FileNotFoundError(f"Source rollout is missing: {source_path}")
    with h5py.File(source_path, "r") as source:
        primary = [
            decode_cosmos_rollout_jpeg(source["primary_images_jpeg"][index])
            for index in range(source["primary_images_jpeg"].shape[0])
        ]
        wrist = (
            [
                decode_cosmos_rollout_jpeg(source["wrist_images_jpeg"][index])
                for index in range(source["wrist_images_jpeg"].shape[0])
            ]
            if "wrist_images_jpeg" in source and not args.no_wrist
            else []
        )
    if args.frame_stride > 1:
        stride = args.frame_stride
        primary = primary[::stride]
        wrist = wrist[::stride] if wrist else wrist
        arrays = {name: values[::stride] for name, values in arrays.items()}
    return RenderedEpisode(sidecar_path, attrs, arrays, primary, wrist)


def render_episode_video(
    episode: RenderedEpisode,
    output_path: Path,
    *,
    fps: int,
) -> None:
    """Write one annotated MP4 for a rendered episode."""

    frames = episode.primary
    num_frames = len(frames)
    advantage = episode.arrays["advantage_continuous"]
    threshold = float(episode.attrs.get("advantage_threshold", 0.0))
    positive = np.asarray(
        episode.arrays.get("advantage", advantage >= threshold),
        dtype=np.bool_,
    )
    has_wrist = bool(episode.wrist)

    fig = plt.figure(figsize=(14, 7), dpi=90)
    n_cameras = 2 if has_wrist else 1
    gs = gridspec.GridSpec(
        2,
        max(n_cameras, 2),
        figure=fig,
        height_ratios=[2, 1],
        width_ratios=[1, 1] if has_wrist else [1, 1],
    )

    primary_ax = fig.add_subplot(gs[0, 0])
    primary_ax.axis("off")
    primary_ax.set_title("primary", fontsize=10)
    camera_axes = [primary_ax]
    if has_wrist:
        wrist_ax = fig.add_subplot(gs[0, 1])
        wrist_ax.axis("off")
        wrist_ax.set_title("wrist", fontsize=10)
        camera_axes.append(wrist_ax)

    # Advantage plot (left) and value plot (right) on the bottom row.
    adv_ax = fig.add_subplot(gs[1, 0])
    adv_ax.set_title("advantage (green = positive)", fontsize=10)
    adv_ax.set_xlabel("frame")
    adv_ax.grid(True, alpha=0.3)
    adv_ax.axhline(y=0.0, color="gray", linestyle="--", alpha=0.6, linewidth=1)
    adv_ax.axhline(
        y=threshold,
        color="orange",
        linestyle="-",
        linewidth=1.5,
        label=f"threshold={threshold:.4f}",
    )
    adv_ax.legend(fontsize=7, loc="upper right")
    (adv_trace,) = adv_ax.plot(
        [], [], color="0.35", linewidth=1.2, alpha=0.9, label="history"
    )
    adv_cursor = adv_ax.axvline(0, color="tab:blue", linewidth=1, alpha=0.7)

    value_ax = fig.add_subplot(gs[1, 1])
    value_ax.set_title("value", fontsize=10)
    value_ax.set_xlabel("frame")
    value_ax.grid(True, alpha=0.3)
    value_traces: list[tuple[Any, np.ndarray]] = []
    if "calibrated_value" in episode.arrays:
        calibrated_value = episode.arrays["calibrated_value"]
        (trace,) = value_ax.plot(
            [],
            [],
            color="tab:green",
            linewidth=1,
            alpha=0.7,
            label="calibrated",
        )
        value_traces.append((trace, calibrated_value))
    if "cosmos_value" in episode.arrays:
        cosmos_value = episode.arrays["cosmos_value"]
        (trace,) = value_ax.plot(
            [],
            [],
            color="tab:blue",
            linewidth=1,
            alpha=0.6,
            label="raw",
        )
        value_traces.append((trace, cosmos_value))
    value_cursor = value_ax.axvline(0, color="tab:blue", linewidth=1, alpha=0.7)
    value_ax.legend(fontsize=7, loc="upper right")
    if value_traces:
        plotted_values = np.concatenate([values for _, values in value_traces])
        value_span = float(plotted_values.max() - plotted_values.min())
        value_pad = value_span * 0.15 + 1e-6
        value_ax.set_ylim(
            plotted_values.min() - value_pad,
            plotted_values.max() + value_pad,
        )

    adv_span = float(advantage.max() - advantage.min())
    pad = adv_span * 0.15 + 1e-6
    adv_ax.set_xlim(0, num_frames - 1)
    adv_ax.set_ylim(advantage.min() - pad, advantage.max() + pad)
    value_ax.set_xlim(0, num_frames - 1)

    images = [primary_ax.imshow(frames[0])]
    if has_wrist:
        images.append(wrist_ax.imshow(episode.wrist[0]))

    borders = []
    overlays = []
    for ax in camera_axes:
        border = Rectangle(
            (0, 0),
            1,
            1,
            transform=ax.transAxes,
            linewidth=8,
            edgecolor="lime",
            facecolor="none",
            visible=False,
            zorder=10,
            clip_on=False,
        )
        ax.add_patch(border)
        borders.append(border)
        overlay = Rectangle(
            (0, 0),
            1,
            1,
            transform=ax.transAxes,
            linewidth=0,
            edgecolor="none",
            facecolor="lime",
            alpha=0.15,
            visible=False,
            zorder=9,
        )
        ax.add_patch(overlay)
        overlays.append(overlay)

    (adv_marker,) = adv_ax.plot([0], [advantage[0]], "o", color="tab:red", markersize=9)

    identity = episode_identity(episode.sidecar_path)
    task_text = str(episode.attrs.get("task_description", "")).strip()[:70]
    split = str(episode.attrs.get("split", "?"))
    outcome = "success" if identity.success else "failure"
    title = fig.suptitle(
        f"{identity.suite} task={identity.task_id} ep={identity.episode_id} "
        f"[{split}/{outcome}]\n{task_text}",
        fontsize=10,
    )

    def update(frame_index: int):
        images[0].set_array(frames[frame_index])
        if has_wrist:
            images[1].set_array(episode.wrist[frame_index])
        history = np.arange(frame_index + 1)
        adv_trace.set_data(history, advantage[: frame_index + 1])
        adv_marker.set_data([frame_index], [advantage[frame_index]])
        above = bool(positive[frame_index])
        adv_marker.set_color("tab:green" if above else "tab:red")
        adv_cursor.set_xdata([frame_index, frame_index])
        value_cursor.set_xdata([frame_index, frame_index])
        for trace, values in value_traces:
            trace.set_data(history, values[: frame_index + 1])
        for border in borders:
            border.set_visible(above)
        for overlay in overlays:
            overlay.set_visible(above)
        title.set_text(
            f"{identity.suite} task={identity.task_id} ep={identity.episode_id} "
            f"[{split}/{outcome}]\nframe {frame_index}/{num_frames - 1}  "
            f"adv={advantage[frame_index]:+.4f}"
            + ("  [POSITIVE]" if above else "  [negative]")
        )
        return (
            images
            + [adv_trace, adv_marker, adv_cursor, value_cursor]
            + [trace for trace, _ in value_traces]
            + borders
            + overlays
            + [title]
        )

    anim = FuncAnimation(
        fig,
        update,
        frames=num_frames,
        interval=1000 / fps,
        blit=True,
    )
    writer = FFMpegWriter(fps=fps, bitrate=2000)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(output_path), writer=writer)
    plt.close(fig)


def render_preview(episode: RenderedEpisode, output_path: Path) -> None:
    """Write sampled frames above the full advantage/threshold timeline."""

    frames = episode.primary
    num_frames = len(frames)
    advantage = episode.arrays["advantage_continuous"]
    threshold = float(episode.attrs.get("advantage_threshold", 0.0))
    positive = np.asarray(
        episode.arrays.get("advantage", advantage >= threshold),
        dtype=np.bool_,
    )
    sample_indices = sorted(
        {0, num_frames // 4, num_frames // 2, 3 * num_frames // 4, num_frames - 1}
    )

    fig = plt.figure(figsize=(3 * len(sample_indices), 5.6))
    gs = gridspec.GridSpec(
        2,
        len(sample_indices),
        figure=fig,
        height_ratios=[2.0, 1.0],
        hspace=0.38,
    )
    for col, frame_index in enumerate(sample_indices):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(frames[frame_index])
        ax.axis("off")
        above = bool(positive[frame_index])
        border = Rectangle(
            (0, 0),
            1,
            1,
            transform=ax.transAxes,
            linewidth=6,
            edgecolor="lime" if above else "red",
            facecolor="none",
            zorder=10,
        )
        ax.add_patch(border)
        ax.set_title(
            f"t={frame_index}\nadv={advantage[frame_index]:+.3f}",
            fontsize=8,
            color="green" if above else "red",
        )

    timeline_ax = fig.add_subplot(gs[1, :])
    frame_indices = np.arange(num_frames)
    timeline_ax.plot(
        frame_indices,
        advantage,
        color="0.55",
        linewidth=0.8,
        alpha=0.8,
        label="continuous advantage",
    )
    timeline_ax.scatter(
        frame_indices[~positive],
        advantage[~positive],
        color="tab:red",
        s=7,
        alpha=0.65,
        label="negative label",
    )
    timeline_ax.scatter(
        frame_indices[positive],
        advantage[positive],
        color="tab:green",
        s=9,
        alpha=0.8,
        label="positive label",
    )
    timeline_ax.axhline(
        threshold,
        color="darkorange",
        linewidth=1.5,
        label=f"threshold={threshold:+.6f}",
    )
    for frame_index in sample_indices:
        timeline_ax.axvline(frame_index, color="tab:blue", alpha=0.15, linewidth=0.8)
    timeline_ax.set_xlim(0, max(num_frames - 1, 1))
    timeline_ax.set_xlabel("frame")
    timeline_ax.set_ylabel("advantage")
    timeline_ax.grid(True, alpha=0.2)
    timeline_ax.legend(loc="best", fontsize=7, ncol=4)
    timeline_ax.set_title(
        f"positive labels: {int(positive.sum())}/{num_frames} "
        f"({float(positive.mean()):.1%}); "
        f"tie policy: {episode.attrs.get('threshold_tie_policy', 'inclusive')}",
        fontsize=9,
    )
    identity = episode_identity(episode.sidecar_path)
    fig.suptitle(
        f"{identity.suite} task={identity.task_id} ep={identity.episode_id} "
        f"threshold={threshold:.4f}",
        fontsize=10,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def video_name(episode: RenderedEpisode) -> str:
    """Deterministic output filename carrying episode identity."""

    identity = episode_identity(episode.sidecar_path)
    split = str(episode.attrs.get("split", "?"))
    outcome = "success" if identity.success else "failure"
    return (
        f"{identity.suite}--task={identity.task_id}--{split}--{outcome}"
        f"--ep={identity.episode_id}--frames={episode.num_frames}.mp4"
    )


def main() -> None:
    """Render selected episodes as annotated videos and previews."""

    args = parse_args()
    output_dir = (
        (args.output_dir or (Path("results") / args.tag)).expanduser().resolve()
    )
    sidecars = discover_sidecars(args)
    print(f"Rendering {len(sidecars)} episodes into {output_dir}")
    for sidecar_path in sidecars:
        try:
            episode = load_episode(sidecar_path, args)
        except FileNotFoundError as exc:
            print(f"SKIP {sidecar_path.name}: {exc}")
            continue
        stem = video_name(episode).removesuffix(".mp4")
        if not args.no_video:
            video_path = output_dir / "videos" / f"{stem}.mp4"
            render_episode_video(episode, video_path, fps=args.fps)
            print(f"  video: {video_path}")
        if not args.no_preview:
            preview_path = output_dir / "previews" / f"{stem}.png"
            render_preview(episode, preview_path)
            print(f"  preview: {preview_path}")


if __name__ == "__main__":
    main()
