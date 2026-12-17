"""Evaluate one four-suite RECAP checkpoint on LIBERO."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import ceil
from pathlib import Path

import torch
from settings import CHECKPOINT_DIR, DATA_ROOT, HORIZONS, REPO_PATH


def _checkpoint(step: int) -> Path:
    path = (
        DATA_ROOT
        / "training"
        / "seed_42"
        / "full_libero_recap1000_seed_42"
        / "checkpoints"
        / f"global_step_{step}"
        / "actor"
        / "model_state_dict"
        / "full_weights.pt"
    )
    if not path.is_file():
        raise SystemExit(f"Missing checkpoint {path}")
    return path


def _evaluate(step: int, seed: int, suite: str, devices: str, num_envs: str) -> None:
    _wait_for_remote_suite(step, seed, suite)
    horizon = HORIZONS[suite]
    weights = _checkpoint(step)
    dest = DATA_ROOT / "eval" / str(seed) / f"step{step}" / suite
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "eval_result.json").is_file():
        print(f"skip {seed} step{step} {suite}", flush=True)
        return
    # Leave enough waves to finish all 500 trials even if each uses its full horizon.
    rollout_waves = max(9, ceil(500 / int(num_envs)))
    rollout_steps = rollout_waves * ceil(horizon / 16) * 16
    osmesa_libdir = os.environ.get("RECAP_OSMESA_LIBDIR")
    renderer = (
        "osmesa" if osmesa_libdir and suite in {"libero_10", "libero_goal"} else "egl"
    )
    cmd = [
        sys.executable,
        "evaluations/eval_pi05_libero10_world_pilot.py",
        "--config-name",
        "coeva_cycle2_acopd_80_student_eval",
        f"hydra.run.dir={dest / 'hydra'}",
        f"experiment.suite={suite}",
        f"experiment.output_root={dest}",
        f"experiment.arm=step{step}",
        f"+experiment.renderer={renderer}",
        f"env.eval.task_suite_name={suite}",
        f"env.eval.max_episode_steps={horizon}",
        f"env.eval.max_steps_per_rollout_epoch={rollout_steps}",
        f"env.eval.total_num_envs={num_envs}",
        "env.eval.video_cfg.save_video=false",
        f"runner.eval_seed={seed}",
        f"runner.ckpt_path={weights}",
        f"runner.result_path={dest / 'eval_result.json'}",
        f"runner.logger.log_path={dest / 'logs'}",
        f"rollout.model.model_path={CHECKPOINT_DIR}",
        f"rollout.model.openpi_data.norm_stats_path={CHECKPOINT_DIR / 'physical-intelligence' / 'libero' / 'norm_stats.json'}",
        "rollout.model.openpi.world_pilot.use_latent_steering=false",
        "rollout.model.openpi.world_pilot.use_value_steering=false",
        "rollout.model.openpi.world_pilot.use_action_steering=false",
        "rollout.model.openpi.world_pilot.use_recap_cfg=true",
        "rollout.model.openpi.world_pilot.recap_guidance_scale=1.0",
        "rollout.online_world_pilot.enabled=false",
        f"cluster.component_placement.env='{devices}'",
        f"cluster.component_placement.rollout='{devices}'",
    ]
    # Ray appends its session and socket paths to this directory.
    suite_suffix = suite.removeprefix("libero_")
    env = dict(
        os.environ,
        RAY_ADDRESS="local",
        RAY_TMPDIR=f"/tmp/rc-{seed}-{step}-{suite_suffix}",
    )
    if renderer == "osmesa":
        libraries = [osmesa_libdir, env.get("LD_LIBRARY_PATH")]
        env.update(
            MUJOCO_GL="osmesa",
            PYOPENGL_PLATFORM="osmesa",
            LP_NUM_THREADS="1",
            LD_LIBRARY_PATH=os.pathsep.join(filter(None, libraries)),
        )
    print(f"eval seed {seed} step {step} {suite} on {devices}", flush=True)
    subprocess.run(cmd, cwd=REPO_PATH, env=env, check=True)


def _wait_for_remote_suite(step: int, seed: int, suite: str) -> None:
    # The dispatcher writes this marker after the other node starts the job.
    root = DATA_ROOT / "eval"
    marker = root / f".remote-seed-{seed}"
    if not marker.is_file():
        return
    path, scope = marker.read_text().splitlines()
    if scope not in ("all", suite):
        return
    remote_log = Path(path)
    receipt = root / str(seed) / f"step{step}" / suite / "eval_result.json"
    print(
        f"Waiting for {suite} seed {seed} running on another node: {remote_log}",
        flush=True,
    )
    while marker.is_file():
        if receipt.is_file():
            return
        try:
            with remote_log.open("rb") as handle:
                handle.seek(max(0, remote_log.stat().st_size - 65536))
                if f" seed{seed}_exit=".encode() in handle.read():
                    return
        except FileNotFoundError:
            pass
        time.sleep(15)


def main() -> None:
    steps = [
        int(value)
        for value in os.environ.get("FULL_LIBERO_EVAL_STEPS", "22835").split(",")
        if value
    ]
    seeds = [
        int(value)
        for value in os.environ.get("FULL_LIBERO_EVAL_SEEDS", "195,196,197").split(",")
        if value
    ]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible:
        count = len([item for item in visible.split(",") if item != ""])
    else:
        count = torch.cuda.device_count()
    if count >= 8:
        devices = {
            "libero_spatial": "6,7",
            "libero_object": "4,5",
            "libero_goal": "2,3",
            "libero_10": "0,1",
        }
        workers = 4
    else:
        default_pair = "0,1" if count >= 2 else "0"
        pair = os.environ.get("FULL_LIBERO_EVAL_GPUS", default_pair)
        devices = dict.fromkeys(HORIZONS, pair)
        workers = 1
    envs = os.environ.get("FULL_LIBERO_EVAL_ENVS", "32")
    for step in steps:
        for seed in seeds:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = [
                    pool.submit(_evaluate, step, seed, suite, devices[suite], envs)
                    for suite in HORIZONS
                ]
                for job in as_completed(jobs):
                    job.result()


if __name__ == "__main__":
    main()
