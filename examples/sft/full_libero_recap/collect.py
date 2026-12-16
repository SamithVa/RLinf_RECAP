"""Collect the recorded four-suite self-rollouts for one suite shard."""

from __future__ import annotations

import os

import h5py
import numpy as np
import torch
from omegaconf import OmegaConf

from rlinf.data.cosmos_recap.libero import cosmos_proprio_from_openpi_state
from rlinf.envs.action_utils import prepare_actions
from rlinf.envs.libero.libero_env import LiberoEnv
from rlinf.models import get_model
from toolkits.cosmos_recap.collect_cosmos_takeover_rollouts import jpeg, to_numpy

from settings import (
    DATA_ROOT,
    HORIZONS,
    NORM_STATS,
    REPO_PATH,
    WEIGHTS,
    policy_seed,
    require_checkpoint,
    trials_for_suite,
)


def _policy_config():
    cfg = OmegaConf.load(
        REPO_PATH / "evaluations/libero/coeva_cycle2_acopd_80_student_eval.yaml"
    )
    OmegaConf.resolve(cfg)
    cfg.runner.ckpt_path = str(WEIGHTS)
    cfg.rollout.model.model_path = str(WEIGHTS.parent.parent.parent)
    cfg.rollout.model.openpi_data.norm_stats_path = str(NORM_STATS)
    cfg.rollout.model.openpi.world_pilot.use_latent_steering = False
    cfg.rollout.model.openpi.world_pilot.use_value_steering = False
    cfg.rollout.model.openpi.world_pilot.use_action_steering = False
    cfg.rollout.model.openpi.world_pilot.use_recap_cfg = True
    cfg.rollout.model.openpi.world_pilot.recap_guidance_scale = 0.0
    return cfg


def run() -> None:
    require_checkpoint()
    rank = int(os.environ["COLLECTION_RANK"])
    world = int(os.environ["COLLECTION_WORLD"])
    suite = os.environ["COLLECTION_SUITE"]
    horizon = HORIZONS[suite]
    trials = trials_for_suite(suite)[rank::world]
    torch.set_num_threads(1)
    cfg = _policy_config()
    cfg.env.eval.task_suite_name = suite
    cfg.env.eval.max_episode_steps = horizon
    cfg.env.eval.ignore_terminations = False
    cfg.env.eval.auto_reset = False
    cfg.env.eval.total_num_envs = 10
    cfg.env.eval.init_params.ignore_done = True
    out = DATA_ROOT / "source"
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(8000 + rank)
    policy = get_model(cfg.rollout.model).cuda().eval()
    env = LiberoEnv(cfg.env.eval, 10, 0, 1, None)
    env.is_start = False
    for trial in trials:
        seed = policy_seed(suite, trial)
        stem = f"episode_data--suite={suite}--selfroll{seed}--task="
        existing = list(out.glob(stem + "*.hdf5"))
        if len(existing) == 10:
            continue
        existing_tasks = {
            int(path.name.split("--task=")[1].split("--")[0]) for path in existing
        }
        torch.manual_seed(seed)
        np.random.seed(seed)
        if suite == "libero_object":
            reset_ids = np.arange(10) * 50 + trial
        else:
            reset_ids = np.r_[0, env.cumsum_trial_id_bins[:-1]] + trial
        obs, _ = env.reset(env_idx=np.arange(10), reset_state_ids=reset_ids)
        assert list(env.task_ids) == list(range(10))
        assert all(np.asarray(env.trial_ids) == trial)
        frames = [[] for _ in range(10)]
        active = np.ones(10, bool)
        success = np.zeros(10, bool)
        for step in range(horizon):
            if step % 16 == 0:
                with torch.inference_mode():
                    raw, _ = policy.predict_action_batch(
                        {**obs, "extra_view_images": None}, mode="eval"
                    )
                actions = prepare_actions(
                    raw_chunk_actions=to_numpy(raw)[:, :16],
                    env_type="libero",
                    model_type="openpi",
                    num_action_chunks=16,
                    action_dim=7,
                    env_cfg=cfg.env.eval,
                )
            command = actions[:, step % 16]
            for index in np.flatnonzero(active):
                frames[index].append(
                    (
                        jpeg(to_numpy(obs["main_images"][index])),
                        jpeg(to_numpy(obs["wrist_images"][index])),
                        cosmos_proprio_from_openpi_state(to_numpy(obs["states"][index])),
                        command[index].copy(),
                    )
                )
            obs, _, _, _, _ = env.step(command, auto_reset=False)
            success |= active & env._last_raw_terminations
            active &= ~(env._last_raw_terminations | env._last_raw_truncations)
            if not active.any():
                break
        assert not active.any()
        for task, rows in enumerate(frames):
            if task in existing_tasks:
                continue
            destination = out / (
                stem
                + f"{task}--ep={trial * 10 + task}--success={bool(success[task])}--regen_demo.hdf5"
            )
            temporary = destination.with_suffix(".partial")
            with h5py.File(temporary, "w") as handle:
                handle.attrs.update(
                    dict(
                        task_description=obs["task_descriptions"][task],
                        success=bool(success[task]),
                        trial_id=trial,
                        policy_seed=seed,
                        repeat=0,
                        checkpoint=str(WEIGHTS),
                        image_orientation="openpi",
                        action_representation="cosmos_signed_minus1_plus1",
                    )
                )
                primary, wrist, state, action = zip(*rows)
                for name, sequence in (
                    ("primary_images_jpeg", primary),
                    ("wrist_images_jpeg", wrist),
                ):
                    dataset = handle.create_dataset(
                        name, (len(rows),), dtype=h5py.vlen_dtype(np.uint8)
                    )
                    for index, value in enumerate(sequence):
                        dataset[index] = value
                handle["proprio"] = np.stack(state).astype("f4")
                handle["actions"] = np.stack(action).astype("f4")
            temporary.replace(destination)
        print(suite, trial, seed, int(success.sum()), flush=True)
    env.close()


if __name__ == "__main__":
    run()
