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

"""Online LIBERO observation bridge for Cosmos-conditioned rollouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .cache import stable_sample_seed
from .cosmos_value import COSMOS_LIBERO_ACTION_SHAPE, COSMOS_LIBERO_FUTURE_VISUAL_SHAPE
from .libero import (
    cosmos_proprio_from_openpi_state,
    openpi_world_pilot_actions_from_cosmos_rollout,
)


@dataclass(frozen=True)
class OnlineCosmosBatch:
    """Canonical Cosmos request derived from one RLinf rollout observation."""

    primary_images: np.ndarray
    wrist_images: np.ndarray
    proprios: np.ndarray
    task_descriptions: tuple[str, ...]
    seeds: np.ndarray


def _to_numpy(value: Any, *, name: str) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().contiguous().numpy()
    try:
        return np.asarray(value)
    except Exception as exc:
        raise TypeError(f"Cannot convert {name} to a NumPy array") from exc


def validate_online_cosmos_value_override(value: Any) -> float | None:
    """Validate an optional scalar used instead of Cosmos' predicted value.

    The frozen Cosmos runtime is still queried when an override is active so
    the policy receives the matching future visual latent.  Only the scalar
    value token is replaced, which enables a fixed/fixed conditioning
    experiment without changing the Cosmos server or its raw-value metrics.
    """

    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("Online Cosmos value_override must be a float or null")
    try:
        override = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError("Online Cosmos value_override must be a float or null") from exc
    if not np.isfinite(override) or not 0.0 <= override <= 1.0:
        raise ValueError("Online Cosmos value_override must be finite and in [0, 1]")
    return override


def prepare_online_cosmos_batch(
    env_obs: dict[str, Any],
    *,
    base_seed: int,
    worker_rank: int,
    query_index: int,
    reverse_openpi_horizontal_flip: bool = True,
) -> OnlineCosmosBatch:
    """Convert RLinf's LIBERO observation into the frozen Cosmos contract.

    RLinf's LIBERO wrapper rotates raw camera images by 180 degrees for OpenPI.
    The downloaded Cosmos rollout contract contains only LIBERO's vertical
    correction, so online Cosmos queries reverse the extra horizontal flip.
    """

    if query_index < 0:
        raise ValueError("query_index must be non-negative")
    required = ("main_images", "wrist_images", "states", "task_descriptions")
    missing = [name for name in required if name not in env_obs]
    if missing:
        raise KeyError(f"Online Cosmos observation is missing fields: {missing}")

    primary = _to_numpy(env_obs["main_images"], name="main_images")
    wrist = _to_numpy(env_obs["wrist_images"], name="wrist_images")
    states = _to_numpy(env_obs["states"], name="states").astype(
        np.float32,
        copy=False,
    )
    if primary.ndim != 4 or primary.shape[-1] != 3:
        raise ValueError(f"main_images must have BHWC RGB shape, got {primary.shape}")
    if wrist.shape != primary.shape:
        raise ValueError(
            "wrist_images must match main_images shape, got "
            f"{wrist.shape} and {primary.shape}"
        )
    if primary.dtype != np.uint8 or wrist.dtype != np.uint8:
        raise TypeError(
            f"Online Cosmos images must be uint8, got {primary.dtype} and {wrist.dtype}"
        )
    batch_size = int(primary.shape[0])
    if states.shape != (batch_size, 8):
        raise ValueError(
            f"Online OpenPI states must have shape {(batch_size, 8)}, "
            f"got {states.shape}"
        )
    tasks = tuple(str(task).strip() for task in env_obs["task_descriptions"])
    if len(tasks) != batch_size or any(not task for task in tasks):
        raise ValueError(
            f"Expected {batch_size} non-empty task descriptions, got {tasks}"
        )

    if reverse_openpi_horizontal_flip:
        primary = np.flip(primary, axis=2)
        wrist = np.flip(wrist, axis=2)
    proprios = np.stack(
        [cosmos_proprio_from_openpi_state(state) for state in states],
    )
    seeds = np.asarray(
        [
            stable_sample_seed(
                base_seed,
                f"online-eval-rank-{worker_rank}-slot-{slot}",
                query_index,
            )
            for slot in range(batch_size)
        ],
        dtype=np.int64,
    )
    return OnlineCosmosBatch(
        primary_images=np.ascontiguousarray(primary),
        wrist_images=np.ascontiguousarray(wrist),
        proprios=np.ascontiguousarray(proprios, dtype=np.float32),
        task_descriptions=tasks,
        seeds=seeds,
    )


def attach_online_cosmos_prediction(
    env_obs: dict[str, Any],
    prediction: dict[str, Any],
    *,
    expected_seeds: np.ndarray,
    value_override: float | None = None,
) -> dict[str, Any]:
    """Validate a Cosmos response and return an augmented observation copy.

    ``value_override`` changes only the value supplied to the OpenPI policy.
    The prediction dictionary and future visual latent remain untouched.
    """

    values = np.asarray(prediction.get("values"), dtype=np.float32)
    latents = np.asarray(
        prediction.get("future_visual_latents"),
        dtype=np.float32,
    )
    seeds = np.asarray(prediction.get("seeds"), dtype=np.int64)
    expected_seeds = np.asarray(expected_seeds, dtype=np.int64)
    batch_size = int(expected_seeds.shape[0])
    if values.shape != (batch_size,):
        raise ValueError(
            f"Online Cosmos values must have shape {(batch_size,)}, got {values.shape}"
        )
    expected_latent_shape = (batch_size, *COSMOS_LIBERO_FUTURE_VISUAL_SHAPE)
    if latents.shape != expected_latent_shape:
        raise ValueError(
            "Online Cosmos future latents must have shape "
            f"{expected_latent_shape}, got {latents.shape}"
        )
    if not np.array_equal(seeds, expected_seeds):
        raise ValueError("Online Cosmos response seeds do not match the request")
    if not np.isfinite(values).all() or not np.isfinite(latents).all():
        raise ValueError("Online Cosmos response contains non-finite values")
    if not np.logical_and(values >= 0.0, values <= 1.0).all():
        raise ValueError("Online Cosmos normalized values leave [0, 1]")

    override = validate_online_cosmos_value_override(value_override)
    conditioning_values = (
        values
        if override is None
        else np.full(values.shape, override, dtype=np.float32)
    )

    augmented = dict(env_obs)
    augmented["cosmos_future_latent"] = torch.from_numpy(np.ascontiguousarray(latents))
    augmented["cosmos_value"] = torch.from_numpy(
        np.ascontiguousarray(conditioning_values)
    )
    return augmented


def attach_online_world_pilot_prediction(
    env_obs: dict[str, Any],
    prediction: dict[str, Any],
    *,
    expected_seeds: np.ndarray,
    include_latent: bool = True,
    include_action: bool = True,
    intervention_mode: str = "none",
) -> dict[str, Any]:
    """Attach paired WAM outputs without introducing a Cosmos value field.

    ``joint_shuffle`` and ``zero`` are evaluation-only controls.  The former
    applies one permutation to both outputs so their internal pairing is kept
    while their correspondence to the current observation is broken.  The
    latter replaces both outputs with zeros before they reach OpenPI.
    """

    if intervention_mode not in {"none", "joint_shuffle", "zero"}:
        raise ValueError(
            "World Pilot intervention_mode must be one of none/joint_shuffle/zero; "
            f"got {intervention_mode!r}"
        )

    forbidden = sorted(
        key
        for key in ("value", "raw_value", "values", "raw_values", "cosmos_value")
        if key in prediction
    )
    if forbidden:
        raise ValueError(
            "World Pilot IPC response contains forbidden Cosmos value fields: "
            f"{forbidden}"
        )
    seeds = np.asarray(prediction.get("seeds"), dtype=np.int64)
    expected_seeds = np.asarray(expected_seeds, dtype=np.int64)
    batch_size = int(expected_seeds.shape[0])
    latents = np.asarray(prediction.get("future_visual_latents"), dtype=np.float32)
    actions = np.asarray(prediction.get("actions"), dtype=np.float32)
    expected_latent_shape = (batch_size, *COSMOS_LIBERO_FUTURE_VISUAL_SHAPE)
    expected_action_shape = (batch_size, *COSMOS_LIBERO_ACTION_SHAPE)
    if latents.shape != expected_latent_shape:
        raise ValueError(
            f"World Pilot future latent shape {latents.shape}; expected {expected_latent_shape}"
        )
    if actions.shape != expected_action_shape:
        raise ValueError(
            f"World Pilot action prior shape {actions.shape}; expected {expected_action_shape}"
        )
    if not np.array_equal(seeds, expected_seeds):
        raise ValueError("World Pilot response seeds do not match request")
    if not np.isfinite(latents).all() or not np.isfinite(actions).all():
        raise ValueError("World Pilot response contains non-finite values")
    # The IPC action is still in Cosmos' continuous signed convention. Convert
    # it once at the observation boundary so native OpenPI receives the same
    # binary [0, 1] gripper contract as the offline cache.
    actions = openpi_world_pilot_actions_from_cosmos_rollout(actions)
    if intervention_mode == "joint_shuffle":
        # Keep the latent/action pair intact while breaking its association
        # with the current observation.  A cyclic shift is deterministic and
        # avoids introducing another random seed into evaluation.
        permutation = np.roll(np.arange(batch_size), 1)
        latents = np.ascontiguousarray(latents[permutation])
        actions = np.ascontiguousarray(actions[permutation])
    elif intervention_mode == "zero":
        latents = np.zeros_like(latents)
        actions = np.zeros_like(actions)
    augmented = dict(env_obs)
    if include_latent:
        augmented["world_pilot_future_latent"] = torch.from_numpy(
            np.ascontiguousarray(latents)
        )
    else:
        augmented.pop("world_pilot_future_latent", None)
    if include_action:
        augmented["world_pilot_action_prior"] = torch.from_numpy(
            np.ascontiguousarray(actions)
        )
    else:
        augmented.pop("world_pilot_action_prior", None)
    return augmented


def attach_online_world_pilot_e3_plus_prediction(
    env_obs: dict[str, Any],
    prediction: dict[str, Any],
    *,
    expected_seeds: np.ndarray,
) -> dict[str, Any]:
    """Attach the paired future latent and normalized value used by E3+."""

    augmented = attach_online_cosmos_prediction(
        env_obs,
        prediction,
        expected_seeds=expected_seeds,
    )
    augmented["world_pilot_future_latent"] = augmented.pop("cosmos_future_latent")
    augmented["world_pilot_value"] = augmented.pop("cosmos_value")
    return augmented


def select_action_execution_prefix(
    actions: torch.Tensor | np.ndarray,
    *,
    execution_steps: int,
) -> torch.Tensor | np.ndarray:
    """Select a fixed action prefix and canonicalize it to contiguous float32."""

    if execution_steps < 1:
        raise ValueError("execution_steps must be positive")
    if actions.ndim != 3 or actions.shape[1] < execution_steps:
        raise ValueError(
            "Policy action chunk cannot satisfy execution prefix: "
            f"shape={actions.shape}, prefix={execution_steps}"
        )
    selected = actions[:, :execution_steps]
    if isinstance(selected, np.ndarray):
        return np.ascontiguousarray(selected, dtype=np.float32)
    if torch.is_tensor(selected):
        return selected.to(dtype=torch.float32).contiguous()
    raise TypeError(f"Unsupported action container: {type(actions).__name__}")


__all__ = [
    "OnlineCosmosBatch",
    "attach_online_cosmos_prediction",
    "attach_online_world_pilot_prediction",
    "attach_online_world_pilot_e3_plus_prediction",
    "prepare_online_cosmos_batch",
    "select_action_execution_prefix",
    "validate_online_cosmos_value_override",
]
