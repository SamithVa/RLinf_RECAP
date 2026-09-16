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

"""Static contract tests for the task-7 PI0.5 World Pilot matrix."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_EPISODES = (
    7,
    9,
    25,
    29,
    30,
    41,
    63,
    74,
    82,
    83,
    96,
    98,
    124,
    135,
    148,
    160,
    161,
    163,
    171,
    174,
    188,
    195,
    196,
    205,
    208,
    221,
    222,
    223,
    237,
    246,
    250,
    256,
    265,
    266,
    275,
    281,
    286,
    289,
    293,
    297,
    318,
    331,
    373,
)


def _load(relative_path: str):
    return OmegaConf.load(REPO_ROOT / relative_path)


def _compose(config_name: str):
    with initialize_config_dir(config_dir=str(REPO_ROOT / "examples/sft/config")):
        return compose(config_name=config_name)


def test_training_matrix_keeps_task_identity_and_step_contract() -> None:
    base = _load("examples/sft/config/pi05_libero_task7_world_pilot_base.yaml")
    world_pilot = base.data.world_pilot
    assert base.experiment.task_id == 7
    assert world_pilot.benchmark_task_id == 7
    assert world_pilot.dataset_task_index == 9
    assert tuple(world_pilot.episode_ids) == EXPECTED_EPISODES
    assert world_pilot.expected_episode_count == 43
    assert world_pilot.expected_frame_count == 11_494
    assert base.runner.max_epochs == 5
    assert base.runner.max_steps == 2_050
    assert base.experiment.expected_steps_per_epoch == 410
    assert int(base.actor.optim.total_training_steps) == 2_050
    assert base.actor.model.openpi.image_augmentation_mode == "none"


def test_training_arms_only_change_world_pilot_pathways() -> None:
    expected = {
        "e0": ("baseline", False, False, False),
        "e1": ("latent_steering", True, True, False),
        "e2": ("action_steering", True, False, True),
        "e3": ("full", True, True, True),
        "e4": ("joint_shuffle", True, True, True),
        "e5": ("full_no_dropout", True, True, True),
    }
    for suffix, (arm, enabled, use_latent, use_action) in expected.items():
        cfg = _load(f"examples/sft/config/pi05_libero_task7_world_pilot_{suffix}.yaml")
        world_pilot = cfg.actor.model.openpi.world_pilot
        assert cfg.experiment.arm == arm
        assert world_pilot.enabled is enabled
        assert world_pilot.use_latent_steering is use_latent
        assert world_pilot.use_action_steering is use_action
        assert cfg.data.world_pilot.include_wam is enabled


def test_libero10_recap_matrix_uses_all_tasks_and_failed_only_for_recap() -> None:
    expected = {
        "e0": ("baseline", False, False, False, False, [True], 376, 101_439),
        "e1": ("latent_steering", True, True, False, False, [True], 376, 101_439),
        "e2": ("action_steering", True, False, True, False, [True], 376, 101_439),
        "e3": ("full", True, True, True, False, [True], 376, 101_439),
        "e4": ("recap", True, True, True, True, [True, False], 500, 137_752),
    }
    for suffix, values in expected.items():
        cfg = _compose(f"pi05_libero10_recap_{suffix}")
        arm, enabled, latent, action, recap, outcomes, episodes, frames = values
        pilot = cfg.actor.model.openpi.world_pilot
        assert cfg.experiment.arm == arm
        assert cfg.data.world_pilot.task_ids == list(range(10))
        assert cfg.data.world_pilot.outcomes == outcomes
        assert cfg.data.world_pilot.expected_episode_count == episodes
        assert cfg.data.world_pilot.expected_frame_count == frames
        assert cfg.data.world_pilot.include_wam is enabled
        assert pilot.enabled is enabled
        assert pilot.use_latent_steering is latent
        assert pilot.use_action_steering is action
        assert pilot.use_recap_cfg is recap
        assert cfg.actor.micro_batch_size == 32
        assert cfg.actor.global_batch_size == 128
        assert cfg.actor.model.num_action_chunks == 5
        assert cfg.actor.model.openpi.action_chunk == 5
        expected_steps = 3_228 if suffix == "e4" else 2_376
        expected_warmup = 323 if suffix == "e4" else 238
        assert cfg.actor.optim.lr_warmup_steps == expected_warmup
        assert cfg.runner.max_epochs == 3
        assert cfg.runner.max_steps == expected_steps
        assert cfg.runner.save_interval == expected_steps


def test_libero10_recap_only_disables_wam_steering() -> None:
    cfg = _compose("pi05_libero10_recap_only")
    pilot = cfg.actor.model.openpi.world_pilot

    assert cfg.experiment.arm == "recap_only"
    assert cfg.data.world_pilot.enabled is True
    assert cfg.data.world_pilot.include_wam is False
    assert cfg.data.world_pilot.outcomes == [True, False]
    assert pilot.enabled is True
    assert pilot.use_latent_steering is False
    assert pilot.use_action_steering is False
    assert pilot.use_recap_cfg is True
    assert cfg.runner.max_steps == 3_228


def test_libero10_expert_sft_uses_single_8000_step_config() -> None:
    cfg = _compose("pi05_libero10_expert_sft_from_teacher12k")
    pilot = cfg.actor.model.openpi.world_pilot

    assert cfg.experiment.arm == "expert_sft_from_teacher12k"
    assert cfg.cluster.component_placement.actor == "0-3"
    assert cfg.runner.max_epochs == -1
    assert cfg.runner.max_steps == 8_000
    assert cfg.runner.save_interval == 1_000
    assert cfg.actor.micro_batch_size == 16
    assert cfg.actor.global_batch_size == 64
    assert cfg.actor.optim.total_training_steps == 8_000
    assert pilot.use_latent_steering is True
    assert pilot.use_action_steering is False
    assert pilot.use_value_steering is True
    assert pilot.use_recap_cfg is False


def test_coeva_recap_uses_evo_targets_without_changing_training_budget(
    monkeypatch,
) -> None:
    monkeypatch.setenv("REPO_PATH", str(REPO_ROOT))
    cfg = _compose("pi05_coeva_libero10_recap_self_evo")
    world_pilot = cfg.data.world_pilot

    assert cfg.actor.model.model_path.endswith("/checkpoints/coeva")
    assert world_pilot.advantage_tag == "recap_n16_evo_cfail1_q40_exact"
    assert world_pilot.max_failure_fraction == pytest.approx(0.2)
    assert world_pilot.expected_episode_count == 371
    assert world_pilot.expected_frame_count == 119_392
    assert cfg.actor.micro_batch_size == 16
    assert cfg.actor.global_batch_size == 64
    assert cfg.runner.max_steps == 5_595
    assert cfg.actor.optim.total_training_steps == 5_595


def test_libero10_recap_eval_uses_full_balanced_protocol() -> None:
    expected = {
        "e0": ("baseline", False, False, False),
        "e1": ("latent_steering", True, False, False),
        "e2": ("action_steering", False, True, False),
        "e3": ("full", True, True, False),
        "e4": ("recap", True, True, True),
    }
    with initialize_config_dir(config_dir=str(REPO_ROOT / "evaluations/libero")):
        for suffix, values in expected.items():
            cfg = compose(config_name=f"pi05_libero10_recap/{suffix}")
            arm, latent, action, recap = values
            pilot = cfg.rollout.model.openpi.world_pilot
            assert cfg.experiment.arm == arm
            assert cfg.cluster.component_placement.env == "0-5"
            assert cfg.cluster.component_placement.rollout == "0-5"
            assert cfg.env.eval.total_num_envs == 48
            assert cfg.env.eval.episodes_per_task == 50
            assert cfg.env.eval.max_steps_per_rollout_epoch == 5720
            assert cfg.runner.expected_num_trajectories == 500
            assert cfg.rollout.execution_action_chunks == 5
            assert cfg.rollout.model.num_action_chunks == 5
            assert cfg.rollout.model.openpi.action_chunk == 5
            assert pilot.use_latent_steering is latent
            assert pilot.use_action_steering is action
            assert pilot.use_recap_cfg is recap


def test_libero10_recap_only_eval_disables_online_wam() -> None:
    with initialize_config_dir(config_dir=str(REPO_ROOT / "evaluations/libero")):
        cfg = compose(config_name="pi05_libero10_recap/recap_only")

    pilot = cfg.rollout.model.openpi.world_pilot
    assert cfg.experiment.arm == "recap_only"
    assert pilot.enabled is True
    assert pilot.use_latent_steering is False
    assert pilot.use_action_steering is False
    assert pilot.use_recap_cfg is True
    assert cfg.rollout.online_world_pilot.enabled is False


def test_world_pilot_eval_rejects_incomplete_balanced_results() -> None:
    from rlinf.runners.world_pilot_eval_runner import validate_balanced_eval_metrics

    cfg = OmegaConf.create(
        {
            "runner": {"expected_num_trajectories": 500},
            "env": {
                "eval": {
                    "episodes_per_task": 50,
                    "task_id_filter": list(range(10)),
                }
            },
        }
    )
    metrics = {"num_trajectories": 500}
    metrics.update(
        {f"task_{task_id:02d}/num_trajectories": 50 for task_id in range(10)}
    )
    validate_balanced_eval_metrics(cfg, metrics)

    metrics["task_07/num_trajectories"] = 49
    with pytest.raises(RuntimeError, match="task 7"):
        validate_balanced_eval_metrics(cfg, metrics)


def test_evaluation_always_filters_benchmark_task_seven() -> None:
    for suffix in ("e0", "e1", "e2", "e3", "e4", "e5"):
        cfg = _load(f"evaluations/libero/pi05_task7_world_pilot_{suffix}.yaml")
        assert cfg.defaults[0] == "pi05_task7_world_pilot/common"
        # The arm files are intentionally loaded without resolving defaults;
        # this assertion prevents a future copy from changing the route.
        assert cfg.experiment.arm in {
            "baseline",
            "latent_steering",
            "action_steering",
            "full",
            "joint_shuffle_eval",
            "zero_condition_eval",
        }


def test_evaluation_controls_use_paired_shuffle_or_zero_intervention() -> None:
    e4 = _load("evaluations/libero/pi05_task7_world_pilot_e4.yaml")
    e5 = _load("evaluations/libero/pi05_task7_world_pilot_e5.yaml")
    assert e4.rollout.online_world_pilot.intervention_mode == "joint_shuffle"
    assert e5.rollout.online_world_pilot.intervention_mode == "zero"
    for cfg in (e4, e5):
        assert cfg.rollout.model.openpi.world_pilot.use_latent_steering is True
        assert cfg.rollout.model.openpi.world_pilot.use_action_steering is True


def test_online_world_pilot_interventions_preserve_pair_or_zero_conditions() -> None:
    from rlinf.data.cosmos_recap.cosmos_value import (
        COSMOS_LIBERO_ACTION_SHAPE,
        COSMOS_LIBERO_FUTURE_VISUAL_SHAPE,
    )
    from rlinf.data.cosmos_recap.online import (
        attach_online_world_pilot_prediction,
    )

    batch_size = 3
    latents = np.zeros(
        (batch_size, *COSMOS_LIBERO_FUTURE_VISUAL_SHAPE), dtype=np.float32
    )
    actions = np.zeros((batch_size, *COSMOS_LIBERO_ACTION_SHAPE), dtype=np.float32)
    for index in range(batch_size):
        latents[index] = float(index + 1)
        actions[index, :, 0] = float(index + 1)
        actions[index, :, -1] = -1.0
    prediction = {
        "future_visual_latents": latents,
        "actions": actions,
        "seeds": np.arange(batch_size),
    }
    expected = np.arange(batch_size)

    shuffled = attach_online_world_pilot_prediction(
        {}, prediction, expected_seeds=expected, intervention_mode="joint_shuffle"
    )
    assert shuffled["world_pilot_future_latent"][0, 0, 0, 0, 0].item() == 3.0
    assert shuffled["world_pilot_action_prior"][0, 0, 0].item() == 3.0

    zeroed = attach_online_world_pilot_prediction(
        {}, prediction, expected_seeds=expected, intervention_mode="zero"
    )
    assert torch.count_nonzero(zeroed["world_pilot_future_latent"]) == 0
    assert torch.count_nonzero(zeroed["world_pilot_action_prior"]) == 0


def test_world_pilot_gripper_alignment_preserves_both_input_conventions() -> None:
    from rlinf.models.embodiment.openpi.world_pilot_conditioning import (
        align_world_pilot_actions,
    )

    signed = torch.tensor(
        [[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]]
    )
    aligned_signed = align_world_pilot_actions(signed, target_horizon=2, target_dim=7)
    assert torch.equal(aligned_signed[0, :, -1], torch.tensor([1.0, 0.0]))

    continuous_signed = signed.clone()
    continuous_signed[..., -1] = torch.tensor([[-1.04, 1.03]])
    aligned_continuous = align_world_pilot_actions(
        continuous_signed, target_horizon=2, target_dim=7
    )
    assert torch.equal(aligned_continuous[0, :, -1], torch.tensor([1.0, 0.0]))

    binary = signed.clone()
    binary[..., -1] = torch.tensor([[1.0, 0.0]])
    aligned_binary = align_world_pilot_actions(binary, target_horizon=2, target_dim=7)
    assert torch.equal(aligned_binary[0, :, -1], torch.tensor([1.0, 0.0]))


def test_world_pilot_action_alignment_uses_physical_time_not_endpoint_compression() -> (
    None
):
    from rlinf.models.embodiment.openpi.world_pilot_conditioning import (
        align_world_pilot_actions,
    )

    source = torch.zeros(1, 16, 7)
    source[0, :, 0] = torch.arange(16, dtype=torch.float32)
    source[..., -1] = 1.0
    aligned = align_world_pilot_actions(
        source,
        target_horizon=10,
        target_dim=7,
        source_frequency_hz=20.0,
        target_frequency_hz=20.0,
    )
    torch.testing.assert_close(aligned[0, :, 0], torch.arange(10, dtype=torch.float32))


def test_world_pilot_cosmos_continuous_gripper_maps_to_openpi_binary() -> None:
    from rlinf.data.cosmos_recap.libero import (
        openpi_world_pilot_actions_from_cosmos_rollout,
    )

    actions = np.zeros((2, 7), dtype=np.float32)
    actions[:, -1] = (-1.04, 1.03)
    converted = openpi_world_pilot_actions_from_cosmos_rollout(actions)
    np.testing.assert_array_equal(converted[:, -1], [1.0, 0.0])


def test_world_pilot_action_prior_uses_pi05_quantile_normalization() -> None:
    from rlinf.models.embodiment.openpi.world_pilot_conditioning import (
        normalize_world_pilot_action_prior,
    )

    actions = torch.tensor([[[0.0, 0.5]]], dtype=torch.float32)
    normalized = normalize_world_pilot_action_prior(
        actions,
        mean=torch.tensor([10.0, 10.0]),
        std=torch.tensor([2.0, 2.0]),
        q01=torch.tensor([-1.0, 0.0]),
        q99=torch.tensor([1.0, 1.0]),
        use_quantiles=True,
    )
    torch.testing.assert_close(normalized, torch.tensor([[[0.0, 0.0]]]))

    zscored = normalize_world_pilot_action_prior(
        actions,
        mean=torch.tensor([0.0, 0.0]),
        std=torch.tensor([1.0, 0.5]),
        use_quantiles=False,
    )
    torch.testing.assert_close(zscored, torch.tensor([[[0.0, 1.0]]]))


def test_world_pilot_residual_scale_is_fsdp_compatible() -> None:
    from rlinf.models.embodiment.openpi.world_pilot_conditioning import (
        WorldPilotConfig,
        WorldPilotLatentCrossAttention,
    )

    module = WorldPilotLatentCrossAttention(WorldPilotConfig())
    assert module.residual_scale.shape == (1,)


def test_world_pilot_latent_dropout_disables_residual_path() -> None:
    from rlinf.models.embodiment.openpi.world_pilot_conditioning import (
        WorldPilotConfig,
        WorldPilotLatentCrossAttention,
    )

    config = WorldPilotConfig(residual_scale_init=1.0)
    module = WorldPilotLatentCrossAttention(config)
    prefix = torch.randn(2, 5, config.prefix_hidden_dim)
    future = torch.randn(2, config.latent_token_count, config.latent_output_dim)
    output = module(prefix, future, residual_keep=torch.tensor([True, False]))
    torch.testing.assert_close(output[1], prefix[1])


def test_world_pilot_dataset_routes_only_selected_condition_fields() -> None:
    from rlinf.data.cosmos_recap.world_pilot_training import (
        PreserveWorldPilotFieldsDataset,
    )

    class _Dataset:
        def __len__(self):
            return 1

        def __getitem__(self, index):
            del index
            return {
                "prompt": "task",
                "advantage": True,
                "actions": np.zeros((10, 7), dtype=np.float32),
                "world_pilot_future_latent": np.zeros(
                    (16, 2, 28, 28), dtype=np.float16
                ),
                "world_pilot_action_prior": np.zeros((16, 7), dtype=np.float32),
            }

    dataset = PreserveWorldPilotFieldsDataset(
        _Dataset(),
        [lambda sample: sample],
        include_wam=True,
        include_latent=True,
        include_action=False,
    )
    sample = dataset[0]
    assert "world_pilot_future_latent" in sample
    assert "world_pilot_action_prior" not in sample
    assert sample["advantage"] is True


def test_world_pilot_recap_config_defaults() -> None:
    from rlinf.models.embodiment.openpi.world_pilot_action_model import (
        requires_world_pilot_sampling,
    )
    from rlinf.models.embodiment.openpi.world_pilot_conditioning import (
        WorldPilotConfig,
    )

    config = WorldPilotConfig(enabled=True, use_recap_cfg=True)
    assert config.recap_positive_suffix == "\nAdvantage: positive"
    assert config.recap_unconditional_prob == 0.1
    assert config.recap_guidance_scale == 1.5
    assert requires_world_pilot_sampling(config) is True
    assert requires_world_pilot_sampling(WorldPilotConfig()) is False
