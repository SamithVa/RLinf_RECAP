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

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.data.cosmos_recap.contracts import LeRobotV3Episode
from rlinf.data.cosmos_recap.fewshot import (
    _validate_libero_gripper_contract,
    select_fewshot_episode_ids,
    validate_fewshot_suite_config,
)
from rlinf.envs.action_utils import prepare_actions
from rlinf.envs.libero.libero_env import LiberoEnv
from rlinf.envs.libero.utils import (
    build_interleaved_eval_reset_state_ids,
    limit_eval_trials_per_task,
)
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.metric_utils import compute_evaluate_metrics
from rlinf.workers.sft.fsdp_libero_fewshot_worker import (
    FSDPLiberoFewShotSftWorker,
)
from rlinf.workers.sft.fsdp_vla_sft_worker import FSDPVlaSftWorker

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_libero_fewshot_gripper_contract_accepts_one_as_open():
    """Validate the local dataset's binary label against measured aperture."""
    states = np.zeros((4, 8), dtype=np.float32)
    states[:, 6] = [0.04, 0.035, 0.006, 0.008]
    states[:, 7] = [-0.04, -0.035, -0.006, -0.008]
    actions = np.zeros((4, 7), dtype=np.float32)
    actions[:, -1] = [1.0, 1.0, 0.0, 0.0]

    _validate_libero_gripper_contract(states, actions)


def test_libero_fewshot_gripper_contract_rejects_reversed_labels():
    """Reject data whose binary action semantics would invert the evaluator."""
    states = np.zeros((4, 8), dtype=np.float32)
    states[:, 6] = [0.04, 0.035, 0.006, 0.008]
    states[:, 7] = [-0.04, -0.035, -0.006, -0.008]
    actions = np.zeros((4, 7), dtype=np.float32)
    actions[:, -1] = [0.0, 0.0, 1.0, 1.0]

    with pytest.raises(ValueError, match="reversed or ambiguous"):
        _validate_libero_gripper_contract(states, actions)


def test_pi05_openpi_libero_action_adapter_maps_gripper_without_mutation():
    """Map binary OpenPI gripper semantics to LIBERO only when opted in."""
    raw_actions = np.zeros((1, 3, 7), dtype=np.float32)
    raw_actions[0, :, -1] = np.array([-0.5, 0.5, 1.5], dtype=np.float32)
    original_actions = raw_actions.copy()

    converted = prepare_actions(
        raw_chunk_actions=raw_actions,
        env_type="libero",
        model_type="openpi",
        num_action_chunks=3,
        action_dim=7,
        env_cfg={"action_adapter": "pi05_openpi"},
    )

    np.testing.assert_allclose(converted[0, :, -1], [1.0, 1.0, -1.0])
    np.testing.assert_array_equal(raw_actions, original_actions)


def test_pi05_openpi_libero_action_adapter_is_opt_in():
    """The default OpenPI LIBERO path remains unchanged for existing configs."""
    raw_actions = np.zeros((1, 1, 7), dtype=np.float32)
    raw_actions[..., -1] = 0.25

    converted = prepare_actions(
        raw_chunk_actions=raw_actions,
        env_type="libero",
        model_type="openpi",
        num_action_chunks=1,
        action_dim=7,
    )

    np.testing.assert_allclose(converted[..., -1], 0.25)


def test_pi05_openpi_libero_action_adapter_rejects_wrong_shape():
    """Reject padded model outputs instead of converting their wrong final dim."""
    raw_actions = np.zeros((1, 1, 32), dtype=np.float32)

    with pytest.raises(ValueError, match="exactly 7 action dimensions"):
        prepare_actions(
            raw_chunk_actions=raw_actions,
            env_type="libero",
            model_type="openpi",
            num_action_chunks=1,
            action_dim=7,
            env_cfg={"action_adapter": "pi05_openpi"},
        )


def test_libero_action_adapter_rejects_unknown_name():
    """Fail fast on a typo instead of silently skipping gripper conversion."""
    with pytest.raises(ValueError, match="Unsupported LIBERO action adapter"):
        prepare_actions(
            raw_chunk_actions=np.zeros((1, 1, 7), dtype=np.float32),
            env_type="libero",
            model_type="openpi",
            num_action_chunks=1,
            action_dim=7,
            env_cfg={"action_adapter": "pi05_openp"},
        )


def test_libero_fewshot_worker_enables_physical_action_chunk_loss():
    """Pass the 10x7 loss flag through the generic SFT forward hook."""
    captured = {}

    def fake_model(**kwargs):
        captured.update(kwargs)
        return torch.tensor(2.0)

    worker = SimpleNamespace(
        amp_context=nullcontext(),
        model=fake_model,
        _get_sft_forward_kwargs=lambda: (
            FSDPLiberoFewShotSftWorker._get_sft_forward_kwargs(None)
        ),
    )
    loss, metrics = FSDPVlaSftWorker.get_train_model_output(worker, {"sample": 1})

    assert captured["forward_type"] == ForwardType.SFT
    assert captured["use_action_chunk_loss"] is True
    assert loss.item() == 2.0
    assert metrics == {"loss": 2.0}


def test_pi05_libero_fewshot_default_contract_is_k10_full_model_10k(monkeypatch):
    """Keep direct Hydra launches aligned with the requested training contract."""
    monkeypatch.setenv("REPO_PATH", str(REPO_ROOT))
    cfg = OmegaConf.load(
        REPO_ROOT / "examples/sft/config/pi05_libero_four_suite_fewshot.yaml"
    )

    assert cfg.runner.max_steps == 10000
    assert cfg.runner.save_interval == 2000
    assert cfg.runner.logger.experiment_name == "seed42_k10_10000"
    assert cfg.actor.model.openpi.train_expert_only is False
    assert cfg.actor.model.openpi.action_chunk == 10
    assert cfg.actor.model.openpi.action_env_dim == 7
    assert list(cfg.data.few_shot.excluded_episode_ids.libero_goal) == [82]
    assert all(
        suite.episodes_per_task == 10 for suite in cfg.data.few_shot.suites.values()
    )
    assert "seed42_k10" in cfg.data.few_shot.manifest_path
    assert "seed42_k10" in cfg.data.few_shot.norm_stats_path


def test_pi05_libero_eval_contract_enables_gripper_adapter():
    """Keep the dedicated evaluation path opted into gripper conversion."""
    cfg = OmegaConf.load(REPO_ROOT / "evaluations/libero/pi05_fewshot_eval/common.yaml")
    assert cfg.env.eval.action_adapter == "pi05_openpi"
    assert cfg.env.eval.episodes_per_task is None


def test_libero_eval_trial_limit_is_balanced_and_keeps_global_ids():
    """Select the same trial count per task without renumbering reset IDs."""
    trial_bins = [4, 3, 5]
    cumsum_bins = np.cumsum(trial_bins)

    limited_bins = limit_eval_trials_per_task(
        trial_bins,
        episodes_per_task=2,
        selected_task_ids=[0, 2],
    )
    reset_state_ids = build_interleaved_eval_reset_state_ids(limited_bins, cumsum_bins)

    assert limited_bins == [2, 0, 2]
    np.testing.assert_array_equal(reset_state_ids, [0, 7, 1, 8])


def test_libero_eval_trial_limit_rejects_unavailable_count():
    """Fail before rollout when a task lacks the requested reset states."""
    with pytest.raises(ValueError, match="has only 2 reset states"):
        limit_eval_trials_per_task([3, 2], episodes_per_task=3)


def test_compute_evaluate_metrics_reports_exact_per_task_success():
    """Aggregate task success by episode counts across environment workers."""
    shards = [
        {
            "success_once": torch.tensor([1, 0, 1], dtype=torch.bool),
            "task_id": torch.tensor([0, 1, 2]),
            "trial_id": torch.tensor([0, 0, 0]),
        },
        {
            "success_once": torch.tensor([0, 1, 1], dtype=torch.bool),
            "task_id": torch.tensor([0, 1, 2]),
            "trial_id": torch.tensor([1, 1, 1]),
        },
    ]

    metrics = compute_evaluate_metrics(shards)

    assert metrics["num_trajectories"] == 6
    assert metrics["success_once"] == pytest.approx(4 / 6)
    assert metrics["task_00/success_once"] == pytest.approx(0.5)
    assert metrics["task_00/num_successes"] == 1
    assert metrics["task_00/num_trajectories"] == 2
    assert metrics["task_01/success_once"] == pytest.approx(0.5)
    assert metrics["task_02/success_once"] == pytest.approx(1.0)
    assert "task_id" not in metrics
    assert "trial_id" not in metrics


def test_compute_evaluate_metrics_rejects_duplicate_libero_trial():
    """Prevent duplicated auto-reset episodes from inflating task rates."""
    shards = [
        {
            "success_once": torch.tensor([1], dtype=torch.bool),
            "task_id": torch.tensor([0]),
            "trial_id": torch.tensor([3]),
        },
        {
            "success_once": torch.tensor([0], dtype=torch.bool),
            "task_id": torch.tensor([0]),
            "trial_id": torch.tensor([3]),
        },
    ]

    with pytest.raises(RuntimeError, match="Duplicate evaluation episode"):
        compute_evaluate_metrics(shards)


def test_libero_eval_preserves_completed_task_identity_before_reset():
    """Attach task and trial IDs before auto-reset can replace them."""
    env = LiberoEnv.__new__(LiberoEnv)
    env.num_envs = 2
    env.task_ids = np.array([3, 5])
    env.trial_ids = np.array([7, 9])
    env._eval_seen_trials = set()
    env._task_success_stats = {}
    env._get_ordered_reset_state_ids = lambda count: np.full(count, -1)

    _, returned_infos, count_mask = env._handle_eval_auto_reset(
        np.array([True, False]),
        _final_obs={"observation": torch.zeros(2, 1)},
        infos={"episode": {"success_once": torch.tensor([True, False])}},
    )

    final_episode = returned_infos["final_info"]["episode"]
    torch.testing.assert_close(final_episode["task_id"], torch.tensor([3, 5]))
    torch.testing.assert_close(final_episode["trial_id"], torch.tensor([7, 9]))
    np.testing.assert_array_equal(count_mask, [True, False])
    assert env._task_success_stats == {3: {"success": 1, "total": 1}}


def test_libero_close_terminates_vector_environment_once():
    """Close simulator subprocesses and keep repeated cleanup idempotent."""

    class FakeVectorEnv:
        def __init__(self):
            self.close_calls = 0

        def close(self):
            self.close_calls += 1

    vector_env = FakeVectorEnv()
    env = LiberoEnv.__new__(LiberoEnv)
    env.env = vector_env

    env.close()
    env.close()

    assert vector_env.close_calls == 1
    assert env.env is None


def _episodes(suite: str, per_task: int = 8) -> list[LeRobotV3Episode]:
    episodes = []
    for task_id in range(10):
        for offset in range(per_task):
            episode_id = task_id * per_task + offset
            episodes.append(
                LeRobotV3Episode(
                    suite=suite,
                    episode_index=episode_id,
                    length=4,
                    task_id=task_id,
                    task_description=f"task {task_id}",
                    data_path=Path("data.parquet"),
                    dataset_from_index=episode_id * 4,
                    dataset_to_index=(episode_id + 1) * 4,
                    primary_video_path=Path("primary.mp4"),
                    primary_from_timestamp=0.0,
                    primary_to_timestamp=0.2,
                    wrist_video_path=Path("wrist.mp4"),
                    wrist_from_timestamp=0.0,
                    wrist_to_timestamp=0.2,
                )
            )
    return episodes


def test_select_fewshot_episode_ids_is_balanced_and_deterministic():
    episodes = _episodes("libero_spatial")
    first = select_fewshot_episode_ids(
        episodes,
        suite="libero_spatial",
        episodes_per_task=3,
        seed=42,
    )
    second = select_fewshot_episode_ids(
        episodes,
        suite="libero_spatial",
        episodes_per_task=3,
        seed=42,
    )
    assert first == second
    assert set(first) == set(range(10))
    assert all(len(ids) == 3 for ids in first.values())
    assert len({episode_id for ids in first.values() for episode_id in ids}) == 30


def test_select_fewshot_episode_ids_replaces_only_excluded_selection():
    episodes = _episodes("libero_goal")
    original = select_fewshot_episode_ids(
        episodes,
        suite="libero_goal",
        episodes_per_task=3,
        seed=42,
    )
    excluded_episode_id = original[4][0]
    replaced = select_fewshot_episode_ids(
        episodes,
        suite="libero_goal",
        episodes_per_task=3,
        seed=42,
        excluded_episode_ids=[excluded_episode_id],
    )

    assert excluded_episode_id not in replaced[4]
    assert set(original[4][1:]).issubset(replaced[4])
    assert len(replaced[4]) == 3
    assert all(
        replaced[task_id] == original[task_id] for task_id in range(10) if task_id != 4
    )


def test_select_fewshot_episode_ids_rejects_insufficient_task_data():
    with pytest.raises(ValueError, match="has only 2 eligible episodes"):
        select_fewshot_episode_ids(
            _episodes("libero_goal", per_task=2),
            suite="libero_goal",
            episodes_per_task=3,
            seed=42,
        )


def test_suite_config_requires_four_suites_and_rejects_libero_90():
    suites = {
        suite: {"episodes_per_task": 5}
        for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    }
    assert validate_fewshot_suite_config(suites) == dict.fromkeys(suites, 5)
    suites["libero_90"] = {"episodes_per_task": 5}
    with pytest.raises(ValueError, match="libero_90"):
        validate_fewshot_suite_config(suites)
