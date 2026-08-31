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

"""Contracts for the PI0.5 E3+ teacher LIBERO-10 evaluation."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir

from rlinf.data.cosmos_recap.cosmos_value import (
    COSMOS_LIBERO_FUTURE_VISUAL_SHAPE,
)
from rlinf.data.cosmos_recap.online import (
    attach_online_world_pilot_e3_plus_prediction,
)
from rlinf.models.embodiment.openpi.world_pilot_conditioning import (
    WorldPilotConfig,
    WorldPilotValueEncoder,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_teacher_eval_uses_balanced_500_episode_collection() -> None:
    os.environ.setdefault("REPO_PATH", str(REPO_ROOT))
    with initialize_config_dir(config_dir=str(REPO_ROOT / "evaluations/libero")):
        cfg = compose(config_name="pi05_libero10_teacher_e3_plus")

    assert cfg.cluster.component_placement.env == "0-7"
    assert cfg.cluster.component_placement.rollout == "0-7"
    assert cfg.env.eval.task_id_filter == list(range(10))
    assert cfg.env.eval.episodes_per_task == 50
    assert cfg.runner.expected_num_trajectories == 500
    assert cfg.env.eval.data_collection.enabled is True
    assert cfg.env.eval.data_collection.export_format == "lerobot"
    assert cfg.rollout.model.num_action_chunks == 16
    assert cfg.rollout.execution_action_chunks == 16
    assert cfg.rollout.model.openpi.world_pilot.use_value_steering is True


def test_e3_plus_value_encoder_matches_teacher_tensor_contract() -> None:
    config = WorldPilotConfig(
        enabled=True,
        use_latent_steering=True,
        use_value_steering=True,
        action_horizon=16,
    )
    encoder = WorldPilotValueEncoder(config)
    expected = {
        "type_embedding": (1, 2048),
        "input_norm.weight": (3,),
        "input_norm.bias": (3,),
        "mlp.0.weight": (256, 3),
        "mlp.0.bias": (256,),
        "mlp.2.weight": (2048, 256),
        "mlp.2.bias": (2048,),
        "output_norm.weight": (2048,),
        "output_norm.bias": (2048,),
    }
    assert {
        key: tuple(value.shape) for key, value in encoder.state_dict().items()
    } == expected
    output = encoder(torch.tensor([0.0, 0.5, 1.0]))
    assert output.shape == (3, 1, 2048)
    assert torch.isfinite(output).all()


def test_online_e3_plus_bridge_attaches_latent_and_value() -> None:
    seeds = np.asarray([11, 12], dtype=np.int64)
    prediction = {
        "future_visual_latents": np.zeros(
            (2, *COSMOS_LIBERO_FUTURE_VISUAL_SHAPE), dtype=np.float32
        ),
        "values": np.asarray([0.25, 0.75], dtype=np.float32),
        "seeds": seeds,
    }
    output = attach_online_world_pilot_e3_plus_prediction(
        {"states": torch.zeros(2, 8)},
        prediction,
        expected_seeds=seeds,
    )
    assert output["world_pilot_future_latent"].shape == (
        2,
        *COSMOS_LIBERO_FUTURE_VISUAL_SHAPE,
    )
    assert output["world_pilot_value"].tolist() == [0.25, 0.75]
    assert "cosmos_future_latent" not in output
    assert "cosmos_value" not in output
