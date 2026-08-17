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

"""Tests for the opt-in online Cosmos/RECAP evaluation bridge."""

import numpy as np
import pytest
import torch

from rlinf.data.cosmos_recap.cache import stable_sample_seed
from rlinf.data.cosmos_recap.online import (
    attach_online_cosmos_prediction,
    prepare_online_cosmos_batch,
    select_action_execution_prefix,
    validate_online_cosmos_value_override,
)
from rlinf.runners.cosmos_recap_eval_runner import (
    aggregate_online_cosmos_metrics,
)
from rlinf.workers.rollout.hf.cosmos_recap_worker import (
    validate_online_cosmos_settings,
)


def _env_obs(batch_size: int = 2) -> dict:
    primary = np.arange(batch_size * 2 * 3 * 3, dtype=np.uint8).reshape(
        batch_size,
        2,
        3,
        3,
    )
    wrist = np.ascontiguousarray(255 - primary)
    states = np.asarray(
        [
            [1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 0.1, 0.2],
            [4.0, 5.0, 6.0, 0.0, 0.0, 0.0, 0.3, 0.4],
        ],
        dtype=np.float32,
    )[:batch_size]
    return {
        "main_images": torch.from_numpy(primary.copy()),
        "wrist_images": torch.from_numpy(wrist.copy()),
        "states": torch.from_numpy(states.copy()),
        "task_descriptions": [f"task {index}" for index in range(batch_size)],
    }


def test_prepare_online_cosmos_batch_converts_orientation_state_and_seed():
    env_obs = _env_obs()
    original_primary = env_obs["main_images"].clone()
    request = prepare_online_cosmos_batch(
        env_obs,
        base_seed=195,
        worker_rank=3,
        query_index=7,
    )

    np.testing.assert_array_equal(
        request.primary_images,
        original_primary.numpy()[:, :, ::-1, :],
    )
    np.testing.assert_array_equal(env_obs["main_images"], original_primary)
    np.testing.assert_allclose(
        request.proprios[0],
        np.asarray([0.1, 0.2, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0]),
    )
    assert request.task_descriptions == ("task 0", "task 1")
    np.testing.assert_array_equal(
        request.seeds,
        np.asarray(
            [
                stable_sample_seed(195, "online-eval-rank-3-slot-0", 7),
                stable_sample_seed(195, "online-eval-rank-3-slot-1", 7),
            ]
        ),
    )


def test_attach_online_cosmos_prediction_validates_and_preserves_source():
    env_obs = _env_obs()
    seeds = np.asarray([11, 12], dtype=np.int64)
    latents = np.ones((2, 16, 2, 28, 28), dtype=np.float32)
    augmented = attach_online_cosmos_prediction(
        env_obs,
        {
            "values": np.asarray([0.25, 0.75], dtype=np.float32),
            "future_visual_latents": latents,
            "seeds": seeds.copy(),
        },
        expected_seeds=seeds,
    )

    assert "cosmos_value" not in env_obs
    assert augmented["cosmos_value"].dtype == torch.float32
    assert tuple(augmented["cosmos_future_latent"].shape) == (2, 16, 2, 28, 28)
    np.testing.assert_array_equal(augmented["cosmos_value"].numpy(), [0.25, 0.75])
    np.testing.assert_array_equal(
        augmented["cosmos_future_latent"].numpy(),
        latents,
    )
    with pytest.raises(ValueError, match="seeds"):
        attach_online_cosmos_prediction(
            env_obs,
            {
                "values": np.asarray([0.25, 0.75], dtype=np.float32),
                "future_visual_latents": latents,
                "seeds": np.asarray([11, 13], dtype=np.int64),
            },
            expected_seeds=seeds,
        )


def test_attach_online_cosmos_prediction_overrides_only_policy_value():
    env_obs = _env_obs()
    seeds = np.asarray([11, 12], dtype=np.int64)
    values = np.asarray([0.25, 0.75], dtype=np.float32)
    latents = np.arange(2 * 16 * 2 * 28 * 28, dtype=np.float32).reshape(
        2, 16, 2, 28, 28
    )
    prediction = {
        "values": values.copy(),
        "future_visual_latents": latents.copy(),
        "seeds": seeds.copy(),
    }

    augmented = attach_online_cosmos_prediction(
        env_obs,
        prediction,
        expected_seeds=seeds,
        value_override=0.5,
    )

    np.testing.assert_array_equal(augmented["cosmos_value"].numpy(), [0.5, 0.5])
    np.testing.assert_array_equal(
        augmented["cosmos_future_latent"].numpy(), latents
    )
    np.testing.assert_array_equal(prediction["values"], values)
    np.testing.assert_array_equal(prediction["future_visual_latents"], latents)


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan, np.inf])
def test_online_cosmos_value_override_rejects_values_outside_contract(value):
    with pytest.raises(ValueError, match="finite and in"):
        validate_online_cosmos_value_override(value)


def test_online_cosmos_value_override_rejects_boolean():
    with pytest.raises(TypeError, match="float or null"):
        validate_online_cosmos_value_override(True)


@pytest.mark.parametrize("container", ["numpy", "torch"])
def test_select_action_execution_prefix_is_float32_and_contiguous(container):
    raw = np.arange(2 * 10 * 7, dtype=np.float64).reshape(2, 10, 7)
    actions = torch.from_numpy(raw) if container == "torch" else raw
    selected = select_action_execution_prefix(actions, execution_steps=5)

    assert selected.shape == (2, 5, 7)
    if container == "torch":
        assert selected.dtype == torch.float32
        assert selected.is_contiguous()
        np.testing.assert_allclose(selected.numpy(), raw[:, :5])
    else:
        assert selected.dtype == np.float32
        assert selected.flags.c_contiguous
        np.testing.assert_allclose(selected, raw[:, :5])


def test_aggregate_online_cosmos_metrics_weights_values_and_keeps_workers():
    workers = [
        {
            "enabled": True,
            "query_batches": 2,
            "query_samples": 4,
            "latency_seconds": 3.0,
            "value_mean": 0.25,
            "value_min": 0.1,
            "value_max": 0.4,
        },
        {
            "enabled": True,
            "query_batches": 3,
            "query_samples": 6,
            "latency_seconds": 5.0,
            "value_mean": 0.75,
            "value_min": 0.2,
            "value_max": 0.9,
        },
    ]
    result = aggregate_online_cosmos_metrics(workers)

    assert result["query_batches"] == 5
    assert result["query_samples"] == 10
    assert result["aggregate_gpu_seconds"] == pytest.approx(8.0)
    assert result["max_worker_seconds"] == pytest.approx(5.0)
    assert result["seconds_per_sample"] == pytest.approx(0.8)
    assert result["value_mean"] == pytest.approx(0.55)
    assert result["value_min"] == pytest.approx(0.1)
    assert result["value_max"] == pytest.approx(0.9)
    assert result["value_override"] is None
    assert result["conditioning_value_mean"] == pytest.approx(0.55)
    assert result["workers"] is workers


def test_aggregate_online_cosmos_metrics_keeps_raw_and_fixed_values_separate():
    workers = [
        {
            "enabled": True,
            "query_batches": 2,
            "query_samples": 4,
            "latency_seconds": 3.0,
            "value_mean": 0.25,
            "value_min": 0.1,
            "value_max": 0.4,
            "value_override": 0.5,
            "conditioning_value_mean": 0.5,
            "conditioning_value_min": 0.5,
            "conditioning_value_max": 0.5,
        },
        {
            "enabled": True,
            "query_batches": 3,
            "query_samples": 6,
            "latency_seconds": 5.0,
            "value_mean": 0.75,
            "value_min": 0.2,
            "value_max": 0.9,
            "value_override": 0.5,
            "conditioning_value_mean": 0.5,
            "conditioning_value_min": 0.5,
            "conditioning_value_max": 0.5,
        },
    ]

    result = aggregate_online_cosmos_metrics(workers)

    assert result["value_mean"] == pytest.approx(0.55)
    assert result["value_override"] == pytest.approx(0.5)
    assert result["conditioning_value_mean"] == pytest.approx(0.5)
    assert result["conditioning_value_min"] == pytest.approx(0.5)
    assert result["conditioning_value_max"] == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("online_enabled", "conditioning_enabled", "allow_dormant_projector"),
    [
        (False, False, False),
        (True, True, False),
        (False, True, True),
    ],
)
def test_online_cosmos_settings_accept_explicit_supported_modes(
    online_enabled,
    conditioning_enabled,
    allow_dormant_projector,
):
    validate_online_cosmos_settings(
        online_enabled=online_enabled,
        conditioning_enabled=conditioning_enabled,
        allow_dormant_projector=allow_dormant_projector,
        only_eval=True,
    )


@pytest.mark.parametrize(
    (
        "online_enabled",
        "conditioning_enabled",
        "allow_dormant_projector",
        "only_eval",
    ),
    [
        (True, False, False, True),
        (False, True, False, True),
        (False, False, True, True),
        (True, True, True, True),
        (True, True, False, False),
    ],
)
def test_online_cosmos_settings_reject_ambiguous_modes(
    online_enabled,
    conditioning_enabled,
    allow_dormant_projector,
    only_eval,
):
    with pytest.raises(ValueError):
        validate_online_cosmos_settings(
            online_enabled=online_enabled,
            conditioning_enabled=conditioning_enabled,
            allow_dormant_projector=allow_dormant_projector,
            only_eval=only_eval,
        )
