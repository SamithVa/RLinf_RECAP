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

"""Collect student LIBERO rollouts with value-triggered Cosmos-Policy takeover.

This is an automated stand-in for the human interventions of pi*0.6 RECAP.
The student (pi0.5) acts by default. Before every action chunk the frozen
Cosmos-Policy model is queried once per active environment; it returns a value
(estimated task progress in ``[0, 1]``) and its own 16-step action chunk. When the value
drops ``--drop-delta`` below the best value of the current student segment for
``--confirm`` consecutive chunks, Cosmos-Policy takes over. By default it keeps
control until the episode ends; ``--handback recover`` instead returns control
once the value recovers to the pre-drop peak (after at least
``--min-takeover`` chunks) or after ``--max-takeover`` chunks.

Use ``--rewind-before-peak-chunks N`` to restore N scored student checkpoints
before the peak (clamped to the earliest checkpoint).
With ``--rewind-on-takeover peak``, a confirmed drop restores the latest
highest-value student checkpoint before Cosmos takes control. Cosmos actions
are recomputed from the restored observation using that checkpoint's sampling
seed. Discarded student frames are removed from the final training trajectory;
the trigger, restored step, and discarded-step count remain in takeover events.
With ``--failure-rewind-chunks 0 2 4 8 12 16``, failed episodes retry
Cosmos from successively earlier checkpoints relative to the original student
value peak, including failures where the value trigger never fired. Duplicate
restore points are skipped; each task/trial still writes one final episode.
Failure retries retain audit events and use the saved checkpoint sampling seed.
Rewinding is a simulator recovery experiment and gives the controller extra
attempts; report it separately from evaluations without state restoration.

Episodes are written in the materialized Cosmos rollout HDF5 format used by the
RECAP cache/advantage pipeline, plus per-frame ``intervention``,
``online_value`` and ``query_index`` datasets. ``--mode student`` disables
takeover so the same script yields a matched baseline; ``--mode cosmos`` lets
Cosmos-Policy act throughout, as a sanity check of the action conversion.

``--serve-port`` opens a live browser view (``takeover_live_view.py``) with
per-environment buttons to hand control to Cosmos-Policy or back to the
student. ``--mode manual`` disables the value trigger so only clicks take over.
"Back" rewinds an episode one chunk (restoring the saved MuJoCo state) and
"Restart" rewinds it to its first frame; rewound frames are discarded. With the
live view on, a finished episode waits for "Save & next" or a rewind.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

DEFAULT_BASE_CONFIG = (
    REPO_ROOT
    / "results/pi05_coevo_cycle2_self_rollout_collection/seed_42/eval_result.json"
)
TRIALS_PER_TASK = 50


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--task-ids", type=int, nargs="+", required=True)
    parser.add_argument("--trials", type=int, nargs="+", default=list(range(5)))
    parser.add_argument(
        "--mode",
        choices=("takeover", "student", "cosmos", "manual"),
        default="takeover",
    )
    parser.add_argument("--num-envs", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=512)
    parser.add_argument("--drop-delta", type=float, default=0.15)
    parser.add_argument("--confirm", type=int, default=2)
    parser.add_argument("--min-takeover", type=int, default=2)
    parser.add_argument("--max-takeover", type=int, default=8)
    parser.add_argument(
        "--handback",
        choices=("recover", "never"),
        default="never",
        help="never: Cosmos-Policy keeps control until the episode ends",
    )
    parser.add_argument(
        "--rewind-on-takeover",
        choices=("none", "peak"),
        default="none",
        help="Restore the latest highest-value student checkpoint before takeover",
    )
    parser.add_argument(
        "--rewind-before-peak-chunks",
        type=int,
        default=0,
        help="Restore this many scored student checkpoints before the value peak",
    )
    parser.add_argument(
        "--failure-rewind-chunks",
        type=int,
        nargs="+",
        default=[],
        help="On failed completion, retry Cosmos this many chunks before the original student value peak",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--base-config", type=Path, default=DEFAULT_BASE_CONFIG)
    parser.add_argument("--student-path", type=Path, default=None)
    parser.add_argument(
        "--cosmos-policy-dir", default=os.environ.get("COSMOS_POLICY_DIR")
    )
    parser.add_argument(
        "--cosmos-base-model-dir", default=os.environ.get("COSMOS_BASE_MODEL_DIR")
    )
    parser.add_argument("--cosmos-python", default=os.environ.get("COSMOS_PYTHON"))
    parser.add_argument("--videos", type=int, default=6, help="Episodes to render")
    parser.add_argument("--source-label", default="cycle2_student_takeover")
    parser.add_argument(
        "--serve-port",
        type=int,
        default=0,
        help="Serve a live view with takeover buttons on this port (0 = off)",
    )
    parser.add_argument("--serve-host", default="127.0.0.1")
    parser.add_argument(
        "--start-paused",
        action="store_true",
        help="Wait for Resume in the live view before stepping",
    )
    parser.add_argument(
        "--step-delay",
        type=float,
        default=0.0,
        help="Seconds to sleep per env step so a human can follow the live view",
    )
    args = parser.parse_args()
    if args.rewind_before_peak_chunks < 0:
        parser.error("--rewind-before-peak-chunks must be nonnegative")
    if args.failure_rewind_chunks:
        if args.mode != "takeover" or args.handback != "never":
            parser.error("failure recovery requires --mode takeover --handback never")
        if any(offset < 0 for offset in args.failure_rewind_chunks):
            parser.error("--failure-rewind-chunks must be nonnegative")
        if args.failure_rewind_chunks != sorted(set(args.failure_rewind_chunks)):
            parser.error("--failure-rewind-chunks must be strictly increasing")
    return args


@dataclass
class EnvSlot:
    """Per-environment controller state and recorded episode."""

    task_id: int = -1
    trial_id: int = -1
    active: bool = False
    success: bool = False
    in_takeover: bool = False
    peak: float = -1.0
    below: int = 0
    takeover_chunks: int = 0
    takeover_peak: float = 0.0
    num_takeovers: int = 0
    manual_takeovers: int = 0
    rewinds: int = 0
    frames: dict[str, list] = field(default_factory=dict)
    queries: list[dict] = field(default_factory=list)
    checkpoints: list[dict] = field(default_factory=list)
    takeover_events: list[dict] = field(default_factory=list)
    recovery_checkpoints: list[dict] = field(default_factory=list)
    recovery_attempts: int = 0
    pending_restore_seed: int | None = None

    def start(self, task_id: int, trial_id: int) -> None:
        self.__init__(task_id=task_id, trial_id=trial_id, active=True)
        self.frames = {
            k: []
            for k in (
                "primary",
                "wrist",
                "state",
                "action",
                "intervention",
                "value",
                "query",
            )
        }

    def apply_command(self, command: str) -> None:
        """Apply a live-view click: ``cosmos`` takes over, ``student`` releases."""

        if command == "cosmos" and not self.in_takeover:
            self.in_takeover = True
            self.takeover_peak = self.peak
            self.takeover_chunks = 0
            self.num_takeovers += 1
            self.manual_takeovers += 1
        elif command == "student" and self.in_takeover:
            self.in_takeover = False
            self.peak, self.below = -1.0, 0

    def decide(self, value: float, args: argparse.Namespace) -> bool:
        """Update the takeover state machine and return whether Cosmos acts."""

        if args.mode == "manual":
            self.peak = max(self.peak, value)
            return self.in_takeover
        if args.mode == "student":
            self.peak = max(self.peak, value)
            return False
        if args.mode == "cosmos":
            return True
        if self.in_takeover:
            if args.handback == "never":
                return True
            self.takeover_chunks += 1
            recovered = value >= self.takeover_peak
            if (self.takeover_chunks >= args.min_takeover and recovered) or (
                self.takeover_chunks >= args.max_takeover
            ):
                self.in_takeover = False
                self.peak, self.below = value, 0
            return self.in_takeover
        self.peak = max(self.peak, value)
        self.below = self.below + 1 if value <= self.peak - args.drop_delta else 0
        if self.below >= args.confirm:
            self.in_takeover = True
            self.takeover_peak = self.peak
            self.takeover_chunks = 0
            self.num_takeovers += 1
            self.below = 0
        return self.in_takeover


def build_config(args: argparse.Namespace):
    from omegaconf import OmegaConf, open_dict

    cfg = OmegaConf.create(json.loads(args.base_config.read_text())["resolved_config"])
    with open_dict(cfg):
        env = cfg.env.eval
        env.task_id_filter = sorted(set(args.task_ids))
        env.total_num_envs = args.num_envs
        env.auto_reset = False
        env.ignore_terminations = False
        env.max_episode_steps = args.max_steps
        # Rewinds restore MuJoCo state but not robosuite's step counter, so let
        # this script own the timeout instead of robosuite's 1000-step horizon.
        env.init_params.ignore_done = True
        env.data_collection.enabled = False
        env.video_cfg.save_video = False
        if args.student_path is not None:
            cfg.rollout.model.model_path = str(args.student_path)
            cfg.rollout.model.openpi_data.norm_stats_path = str(
                args.student_path / "physical-intelligence/libero/norm_stats.json"
            )
    return cfg


def slice_obs(obs: dict, index: np.ndarray) -> dict:
    out = {}
    for key, value in obs.items():
        if isinstance(value, (list, tuple)):
            out[key] = [value[i] for i in index]
        else:
            out[key] = value[index]
    return out


def to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def rewind(env, slot: EnvSlot, i: int, target: int) -> None:
    """Restore env ``i`` to the start of chunk ``target`` and drop later frames.

    ``target`` indexes ``slot.checkpoints``, which holds the MuJoCo state saved
    at the start of every chunk of the current attempt.
    """

    target = max(0, min(target, len(slot.checkpoints) - 1))
    checkpoint = slot.checkpoints[target]
    raw = env.env.set_init_state(init_state=[checkpoint["sim"]], id=[i])
    env.current_raw_obs[i] = raw[0]
    env._elapsed_steps[i] = checkpoint["frames"]
    env._pending_done[i] = False
    env._last_raw_terminations[i] = False
    env._last_raw_truncations[i] = False
    env.success_once[i] = False
    for values in slot.frames.values():
        del values[checkpoint["frames"] :]
    del slot.queries[checkpoint["queries"] :]
    del slot.checkpoints[target:]
    slot.in_takeover = checkpoint["in_takeover"]
    slot.peak, slot.below = checkpoint["peak"], 0
    slot.active, slot.success = True, False
    slot.rewinds += 1


def rewind_for_takeover(
    env, slot: EnvSlot, i: int, trigger_value: float, before_peak_chunks: int = 0
) -> dict:
    """Restore the latest peak-valued student state and retain trigger evidence.

    Args:
        env: LIBERO vector environment with saved simulator states.
        slot: Episode whose controller has just switched to Cosmos.
        i: Environment index to restore without modifying other environments.
        trigger_value: Cosmos value at the state that triggered takeover.
        before_peak_chunks: Number of student checkpoints to move before the peak.

    Returns:
        Audit event containing the restored checkpoint's Cosmos sampling seed.
    """
    if before_peak_chunks < 0:
        raise ValueError("before_peak_chunks must be nonnegative")
    candidates = [
        index
        for index, checkpoint in enumerate(slot.checkpoints)
        if "value" in checkpoint and not checkpoint["in_takeover"]
    ]
    if not candidates:
        raise RuntimeError("Takeover rewind requires a scored student checkpoint")
    if not slot.recovery_checkpoints:
        slot.recovery_checkpoints = [
            dict(checkpoint) for checkpoint in slot.checkpoints
        ]
    target = max(
        candidates,
        key=lambda index: (
            slot.checkpoints[index]["value"],
            slot.checkpoints[index]["frames"],
        ),
    )
    target = candidates[max(0, candidates.index(target) - before_peak_chunks)]
    checkpoint = slot.checkpoints[target]
    peak = slot.peak
    event = {
        "trigger_step": len(slot.frames["action"]),
        "trigger_value": trigger_value,
        "peak_value": peak,
        "restore_step": checkpoint["frames"],
        "restore_value": checkpoint["value"],
        "restore_seed": checkpoint["cosmos_seed"],
        "discarded_steps": len(slot.frames["action"]) - checkpoint["frames"],
    }
    rewind(env, slot, i, target)
    slot.in_takeover = True
    slot.peak = peak
    slot.takeover_peak = peak
    slot.takeover_chunks = 0
    slot.takeover_events.append(event)
    return event


def recover_failed_episode(env, slot: EnvSlot, i: int, offsets: list[int]) -> bool:
    """Retry failed completion at successively earlier original student states.

    Each distinct restore point is attempted once. Successful episodes and
    episodes without a scored student checkpoint are left complete.
    """
    if slot.active or slot.success or not offsets:
        return False
    bank = slot.recovery_checkpoints or slot.checkpoints
    candidates = [
        index
        for index, checkpoint in enumerate(bank)
        if "value" in checkpoint and not checkpoint["in_takeover"]
    ]
    if not candidates:
        return False
    peak_position = max(
        range(len(candidates)),
        key=lambda position: (
            bank[candidates[position]]["value"],
            bank[candidates[position]]["frames"],
        ),
    )
    previous_step = min(
        (event["restore_step"] for event in slot.takeover_events),
        default=len(slot.frames["action"]) + 1,
    )
    while slot.recovery_attempts < len(offsets):
        offset = offsets[slot.recovery_attempts]
        slot.recovery_attempts += 1
        checkpoint = bank[candidates[max(0, peak_position - offset)]]
        if checkpoint["frames"] >= previous_step:
            continue
        trigger_value = slot.queries[-1]["value"] if slot.queries else -1.0
        if slot.takeover_events:
            slot.takeover_events[-1]["attempt_success"] = False
            slot.takeover_events[-1]["attempt_frames"] = len(slot.frames["action"])
        if not slot.in_takeover:
            slot.num_takeovers += 1
        slot.checkpoints = [dict(saved) for saved in bank]
        event = rewind_for_takeover(env, slot, i, trigger_value, offset)
        event["reason"] = "failed_completion"
        event["before_peak_chunks"] = offset
        slot.pending_restore_seed = event["restore_seed"]
        return True
    return False


def live_frame(obs: dict, i: int) -> np.ndarray:
    """Return the primary and wrist views of one environment side by side."""

    return np.concatenate(
        [to_numpy(obs["main_images"][i]), to_numpy(obs["wrist_images"][i])], axis=1
    ).astype(np.uint8)


def cosmos_env_actions(actions: np.ndarray, stats: dict) -> np.ndarray:
    """Unnormalize Cosmos actions to LIBERO commands with a signed gripper."""

    low = np.asarray(stats["actions_min"], dtype=np.float32)
    high = np.asarray(stats["actions_max"], dtype=np.float32)
    env_actions = 0.5 * (actions + 1.0) * (high - low) + low
    env_actions[..., -1] = np.where(actions[..., -1] >= 0.0, 1.0, -1.0)
    return env_actions.astype(np.float32)


def jpeg(image: np.ndarray) -> np.ndarray:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image, mode="RGB").save(buffer, format="JPEG", quality=95)
    return np.frombuffer(buffer.getvalue(), dtype=np.uint8)


def write_episode(slot: EnvSlot, path: Path, task_description: str, args) -> None:
    import h5py

    from rlinf.data.cosmos_recap.libero import cosmos_proprio_from_openpi_state

    frames = slot.frames
    proprio = np.stack([cosmos_proprio_from_openpi_state(s) for s in frames["state"]])
    vlen = h5py.vlen_dtype(np.dtype("uint8"))
    length = len(frames["action"])
    temporary = path.with_suffix(".partial.hdf5")
    with h5py.File(temporary, "w") as target:
        target.attrs.update(
            {
                "task_description": task_description,
                "success": slot.success,
                "source_format": f"cosmos_takeover_{args.mode}",
                "image_orientation": "openpi",
                "action_representation": "cosmos_signed_minus1_plus1",
                "trial_id": slot.trial_id,
                "num_takeovers": slot.num_takeovers,
                "manual_takeovers": slot.manual_takeovers,
                "rewinds": slot.rewinds,
                "intervention_frames": int(np.sum(frames["intervention"])),
                "drop_delta": args.drop_delta,
                "confirm": args.confirm,
                "min_takeover": args.min_takeover,
                "max_takeover": args.max_takeover,
                "handback": args.handback,
                "rewind_on_takeover": args.rewind_on_takeover,
                "rewind_before_peak_chunks": args.rewind_before_peak_chunks,
                "takeover_events_json": json.dumps(slot.takeover_events),
                "failure_rewind_chunks_json": json.dumps(args.failure_rewind_chunks),
            }
        )
        target.create_dataset("actions", data=np.stack(frames["action"]))
        target.create_dataset("proprio", data=proprio.astype(np.float32))
        target.create_dataset("intervention", data=np.asarray(frames["intervention"]))
        target.create_dataset(
            "online_value", data=np.asarray(frames["value"], dtype=np.float32)
        )
        target.create_dataset("query_index", data=np.asarray(frames["query"]))
        for key, name in (
            ("primary", "primary_images_jpeg"),
            ("wrist", "wrist_images_jpeg"),
        ):
            dataset = target.create_dataset(name, (length,), dtype=vlen)
            for i, image in enumerate(frames[key]):
                dataset[i] = jpeg(image)
    temporary.replace(path)


def render_video(slot: EnvSlot, path: Path, title: str) -> None:
    import imageio.v2 as imageio
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = np.asarray(slot.frames["value"])
    takeover = np.asarray(slot.frames["intervention"], dtype=bool)
    length = len(values)
    fig, ax = plt.subplots(figsize=(5.12, 1.8), dpi=100)
    ax.plot(values, color="#2a78d6", linewidth=1.5)
    edges = np.flatnonzero(np.diff(np.r_[0, takeover.astype(int), 0]))
    for start, stop in zip(edges[::2], edges[1::2]):
        ax.axvspan(start, stop, color="#eb6834", alpha=0.3, linewidth=0)
    ax.set_xlim(0, max(length - 1, 1))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("value", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("Cosmos value (orange = Cosmos-Policy in control)", fontsize=8)
    fig.tight_layout()
    fig.canvas.draw()
    plot = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    transform = ax.transData
    plt.close(fig)

    writer = imageio.get_writer(
        path, fps=20, codec="libx264", quality=7, macro_block_size=1
    )
    for t in range(length):
        primary = slot.frames["primary"][t]
        wrist = slot.frames["wrist"][t]
        color = (235, 104, 52) if takeover[t] else (42, 120, 214)
        top = np.concatenate([primary, wrist], axis=1)
        top[:6], top[-6:], top[:, :6], top[:, -6:] = color, color, color, color
        panel = plot.copy()
        x = int(round(transform.transform((t, 0))[0]))
        x = min(max(x, 0), panel.shape[1] - 1)
        panel[:, max(x - 1, 0) : x + 1] = (60, 60, 60)
        if panel.shape[1] != top.shape[1]:
            from PIL import Image

            panel = np.asarray(
                Image.fromarray(panel).resize((top.shape[1], panel.shape[0]))
            )
        writer.append_data(np.concatenate([top, panel], axis=0))
    writer.close()
    del title


def main() -> None:
    args = parse_args()
    import torch

    from rlinf.data.cosmos_recap.cosmos_subprocess import CosmosValueSubprocessClient
    from rlinf.data.cosmos_recap.online import (
        prepare_online_cosmos_batch,
        select_action_execution_prefix,
    )
    from rlinf.envs.action_utils import prepare_actions
    from rlinf.envs.libero.libero_env import LiberoEnv
    from rlinf.models import get_model

    output = args.output_dir.expanduser().resolve()
    (output / "episodes").mkdir(parents=True, exist_ok=True)
    (output / "videos").mkdir(exist_ok=True)
    jobs = [(t, k) for t in args.task_ids for k in args.trials]
    args.num_envs = min(args.num_envs, len(jobs))
    cfg = build_config(args)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    stats_path = Path(args.cosmos_policy_dir) / "libero_dataset_statistics.json"
    stats = json.loads(stats_path.read_text())
    cosmos = CosmosValueSubprocessClient(
        {
            "policy_dir": args.cosmos_policy_dir,
            "base_model_dir": args.cosmos_base_model_dir,
            "python_interpreter_path": args.cosmos_python,
            "num_denoising_steps": 5,
            "deterministic_tokenizer": True,
            "startup_timeout_seconds": 600,
            "request_timeout_seconds": 600,
        }
    )
    print("cosmos runtime:", json.dumps(cosmos.initialize(), default=str)[:300])
    student = get_model(cfg.rollout.model)
    student.eval()

    env = LiberoEnv(cfg.env.eval, args.num_envs, 0, 1, None)
    env.is_start = False
    slots = [EnvSlot() for _ in range(args.num_envs)]
    live = None
    if args.serve_port:
        from toolkits.cosmos_recap.takeover_live_view import LiveView

        live = LiveView(args.num_envs, len(jobs), args.max_steps)
        live.paused = args.start_paused
        live.serve(args.serve_host, args.serve_port)
        print(f"live view: http://{args.serve_host}:{args.serve_port}/", flush=True)
    summary, rendered, query_index = [], 0, 0
    cosmos_query_samples = 0
    started = time.time()

    while jobs:
        wave, jobs = jobs[: args.num_envs], jobs[args.num_envs :]
        ids = np.arange(len(wave))
        reset_ids = np.array([t * TRIALS_PER_TASK + k for t, k in wave])
        obs, _ = env.reset(env_idx=ids, reset_state_ids=reset_ids)
        for i, (t, k) in enumerate(wave):
            slots[i].start(t, k)
            if live is not None:
                live.start_episode(i, t, k)
                live.step(i, live_frame(obs, i), 0)

        while True:
            if live is not None:
                while True:
                    rewound = False
                    queued = [
                        (i, command)
                        for i, commands in live.take_commands().items()
                        for command in commands
                    ]
                    for i, command in queued:
                        slot = slots[i]
                        if command in ("back", "restart") and slot.checkpoints:
                            # A finished episode goes back to the start of its
                            # last chunk; a running one to the chunk before.
                            target = (
                                0
                                if command == "restart"
                                else (len(slot.checkpoints) - (2 if slot.active else 1))
                            )
                            rewind(env, slot, int(i), target)
                            live.rewind(int(i), len(slot.queries))
                            rewound = True
                        elif command == "save":
                            live.confirm(int(i))
                        else:
                            slot.apply_command(command)
                    if rewound:
                        obs = env._wrap_obs(env.current_raw_obs)
                        for i in ids:
                            live.step(
                                int(i),
                                live_frame(obs, i),
                                len(slots[i].frames["action"]),
                            )
                    # Finished episodes wait for "Save & next" or a rewind.
                    if any(slots[i].active for i in ids) or live.all_confirmed(ids):
                        break
                    time.sleep(0.1)
            active = np.array([i for i in ids if slots[i].active])
            if len(active) == 0:
                break
            sim_states = env.env.get_sim_state()
            for i in active:
                slot = slots[i]
                slot.checkpoints.append(
                    {
                        "sim": sim_states[i],
                        "frames": len(slot.frames["action"]),
                        "queries": len(slot.queries),
                        "in_takeover": slot.in_takeover,
                        "peak": slot.peak,
                    }
                )
            sub = slice_obs(obs, active)
            request = prepare_online_cosmos_batch(
                sub, base_seed=args.seed, worker_rank=0, query_index=query_index
            )
            for j, i in enumerate(active):
                if slots[i].pending_restore_seed is not None:
                    request.seeds[j] = slots[i].pending_restore_seed
            prediction = cosmos.predict_batch(
                primary_images=request.primary_images,
                wrist_images=request.wrist_images,
                proprios=request.proprios,
                task_descriptions=request.task_descriptions,
                seeds=request.seeds,
                include_future_visual_latent=False,
            )
            cosmos_query_samples += len(active)
            values = np.asarray(prediction["values"], dtype=np.float32)
            for j, i in enumerate(active):
                checkpoint = slots[i].checkpoints[-1]
                checkpoint["value"] = float(values[j])
                checkpoint["cosmos_seed"] = int(request.seeds[j])
                if slots[i].pending_restore_seed is not None:
                    slots[i].takeover_events[-1]["recomputed_value"] = float(values[j])
                    slots[i].pending_restore_seed = None
            cosmos_actions = cosmos_env_actions(
                np.asarray(prediction["actions"], dtype=np.float32), stats
            )
            with torch.no_grad():
                raw, _ = student.predict_action_batch(
                    {**sub, "extra_view_images": None}, mode="eval"
                )
            raw = select_action_execution_prefix(raw, execution_steps=16)
            student_actions = to_numpy(
                prepare_actions(
                    raw_chunk_actions=to_numpy(raw),
                    env_type=cfg.env.eval.env_type,
                    model_type=cfg.rollout.model.model_type,
                    num_action_chunks=16,
                    action_dim=7,
                    env_cfg=cfg.env.eval,
                )
            ).astype(np.float32)

            chunk = np.zeros((args.num_envs, 16, 7), dtype=np.float32)
            chunk[:, :, -1] = -1.0
            use_cosmos = np.zeros(args.num_envs, dtype=bool)
            for j, i in enumerate(active):
                slot = slots[i]
                was_in_takeover = slot.in_takeover
                use_cosmos[i] = slot.decide(float(values[j]), args)
                if (
                    args.mode == "takeover"
                    and args.rewind_on_takeover == "peak"
                    and use_cosmos[i]
                    and not was_in_takeover
                ):
                    event = rewind_for_takeover(
                        env,
                        slot,
                        int(i),
                        float(values[j]),
                        args.rewind_before_peak_chunks,
                    )
                    # The actions predicted at the damaged state are stale.
                    # Query Cosmos again using the restored observation/seed.
                    obs = env._wrap_obs(env.current_raw_obs)
                    restored = prepare_online_cosmos_batch(
                        slice_obs(obs, np.asarray([i])),
                        base_seed=args.seed,
                        worker_rank=0,
                        query_index=query_index,
                    )
                    recovery = cosmos.predict_batch(
                        primary_images=restored.primary_images,
                        wrist_images=restored.wrist_images,
                        proprios=restored.proprios,
                        task_descriptions=restored.task_descriptions,
                        seeds=np.asarray([event["restore_seed"]], dtype=np.int64),
                        include_future_visual_latent=False,
                    )
                    cosmos_query_samples += 1
                    values[j] = float(recovery["values"][0])
                    cosmos_actions[j] = cosmos_env_actions(
                        np.asarray(recovery["actions"], dtype=np.float32), stats
                    )[0]
                    event["recomputed_value"] = float(values[j])
                    slot.checkpoints.append(
                        {
                            "sim": env.env.get_sim_state()[i],
                            "frames": len(slot.frames["action"]),
                            "queries": len(slot.queries),
                            "in_takeover": True,
                            "peak": slot.peak,
                            "value": float(values[j]),
                            "cosmos_seed": event["restore_seed"],
                        }
                    )
                    if live is not None:
                        live.rewind(int(i), len(slot.queries))
                        live.step(
                            int(i), live_frame(obs, i), len(slot.frames["action"])
                        )
                if live is not None:
                    live.chunk(int(i), float(values[j]), bool(use_cosmos[i]))
                chunk[i] = cosmos_actions[j] if use_cosmos[i] else student_actions[j]
                slot.queries.append(
                    {
                        "step": len(slot.frames["action"]),
                        "value": float(values[j]),
                        "cosmos": bool(use_cosmos[i]),
                    }
                )
            value_of = dict(zip(active.tolist(), values.tolist()))

            for step in range(16):
                # A rewind click interrupts the chunk at the next step.
                while live is not None and live.paused and not live.has_rewind():
                    time.sleep(0.1)
                if live is not None and live.has_rewind():
                    break
                if args.step_delay > 0:
                    time.sleep(args.step_delay)
                current = obs
                obs, _, _, _, _ = env.step(chunk[:, step], auto_reset=False)
                done = env._last_raw_terminations | env._last_raw_truncations
                for i in active:
                    slot = slots[i]
                    if not slot.active:
                        continue
                    frames = slot.frames
                    frames["primary"].append(to_numpy(current["main_images"][i]))
                    frames["wrist"].append(to_numpy(current["wrist_images"][i]))
                    frames["state"].append(to_numpy(current["states"][i]))
                    frames["action"].append(chunk[i, step].copy())
                    frames["intervention"].append(bool(use_cosmos[i]))
                    frames["value"].append(value_of[int(i)])
                    frames["query"].append(query_index)
                    if live is not None:
                        live.step(int(i), live_frame(obs, i), len(frames["action"]))
                    if done[i]:
                        slot.success = bool(env._last_raw_terminations[i])
                        slot.active = False
                        if live is not None:
                            live.finish(int(i), slot.success)
            recovered = False
            for i in ids:
                slot = slots[i]
                if recover_failed_episode(
                    env, slot, int(i), args.failure_rewind_chunks
                ):
                    recovered = True
                    event = slot.takeover_events[-1]
                    print(
                        f"task {slot.task_id} trial {slot.trial_id}: recovery "
                        f"restore_step={event['restore_step']} "
                        f"discarded_steps={event['discarded_steps']}",
                        flush=True,
                    )
                    if live is not None:
                        live.rewind(int(i), len(slot.queries))
            if recovered:
                obs = env._wrap_obs(env.current_raw_obs)
            query_index += 1

        for i in ids:
            slot = slots[i]
            description = str(obs["task_descriptions"][i])
            name = (
                f"episode_data--suite=libero_10--{args.source_label}"
                f"--task={slot.task_id}--ep={slot.task_id * 1000 + slot.trial_id}"
                f"--success={slot.success}--regen_demo.hdf5"
            )
            if slot.takeover_events:
                slot.takeover_events[-1]["attempt_success"] = slot.success
                slot.takeover_events[-1]["attempt_frames"] = len(slot.frames["action"])
            write_episode(slot, output / "episodes" / name, description, args)
            row = {
                "task_id": slot.task_id,
                "trial_id": slot.trial_id,
                "success": slot.success,
                "frames": len(slot.frames["action"]),
                "num_takeovers": slot.num_takeovers,
                "manual_takeovers": slot.manual_takeovers,
                "rewinds": slot.rewinds,
                "intervention_frames": int(np.sum(slot.frames["intervention"])),
                "queries": slot.queries,
                "takeover_events": slot.takeover_events,
                "file": name,
            }
            summary.append(row)
            print(
                f"task {slot.task_id} trial {slot.trial_id}: success={slot.success} "
                f"frames={row['frames']} takeovers={slot.num_takeovers} "
                f"cosmos_frames={row['intervention_frames']} "
                f"({time.time() - started:.0f}s)",
                flush=True,
            )
            if rendered < args.videos:
                video = output / "videos" / name.replace(".hdf5", ".mp4")
                render_video(slot, video, description)
                rendered += 1

    cosmos.close(graceful=True)
    env.close()
    totals = {
        "mode": args.mode,
        "rewind_on_takeover": args.rewind_on_takeover,
        "rewind_before_peak_chunks": args.rewind_before_peak_chunks,
        "failure_rewind_chunks": args.failure_rewind_chunks,
        "cosmos_query_samples": cosmos_query_samples,
        "discarded_steps": sum(
            event["discarded_steps"]
            for row in summary
            for event in row["takeover_events"]
        ),
        "episodes": len(summary),
        "success_rate": float(np.mean([r["success"] for r in summary])),
        "per_task": {
            str(t): {
                "success_rate": float(
                    np.mean([r["success"] for r in summary if r["task_id"] == t])
                ),
                "mean_takeovers": float(
                    np.mean([r["num_takeovers"] for r in summary if r["task_id"] == t])
                ),
            }
            for t in args.task_ids
        },
        "cosmos_frame_fraction": float(
            sum(r["intervention_frames"] for r in summary)
            / max(sum(r["frames"] for r in summary), 1)
        ),
        "args": {k: str(v) for k, v in vars(args).items()},
        "wall_seconds": time.time() - started,
    }
    (output / "summary.json").write_text(
        json.dumps({**totals, "episodes_detail": summary}, indent=2) + "\n"
    )
    print(json.dumps({k: v for k, v in totals.items() if k != "args"}, indent=2))


if __name__ == "__main__":
    main()
