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

"""Explicit observation transforms between OpenPI and Cosmos LIBERO."""

from __future__ import annotations

import numpy as np


def openpi_images_from_cosmos_rollout(
    primary_image: np.ndarray,
    wrist_image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Map downloaded Cosmos rollout images to OpenPI orientation.

    Cosmos rollout JPEGs already contain LIBERO's vertical correction.  The
    released OpenPI LIBERO policy additionally reverses the horizontal axis,
    so the policy-facing images need exactly one width-axis reversal.  This
    helper is intentionally separate from JPEG decoding because the frozen
    Cosmos value model must continue to receive the unmodified rollout image.

    Args:
        primary_image: Third-person RGB image with HWC layout.
        wrist_image: Wrist-camera RGB image with HWC layout.

    Returns:
        Contiguous primary and wrist images in OpenPI orientation.
    """

    primary = np.asarray(primary_image)
    wrist = np.asarray(wrist_image)
    if primary.ndim != 3 or primary.shape[-1] != 3:
        raise ValueError(
            f"Expected primary RGB image with HWC layout, got {primary.shape}"
        )
    if wrist.shape != primary.shape:
        raise ValueError(
            "Expected wrist image to match the primary image shape, got "
            f"{wrist.shape} and {primary.shape}"
        )
    return (
        np.ascontiguousarray(primary[:, ::-1]),
        np.ascontiguousarray(wrist[:, ::-1]),
    )


def openpi_actions_from_cosmos_rollout(actions: np.ndarray) -> np.ndarray:
    """Map signed Cosmos/LIBERO actions to the PI0.5 few-shot contract.

    The downloaded Cosmos rollouts store the physical LIBERO command
    ``-1=open, +1=closed``.  The PI0.5 few-shot checkpoint and its
    normalization statistics use the binary coordinate ``1=open, 0=closed``.
    Only the gripper coordinate is changed; the six arm coordinates are copied
    exactly.

    Args:
        actions: One action or an action chunk whose final dimension is seven.

    Returns:
        A contiguous float32 copy using the OpenPI binary gripper coordinate.

    Raises:
        ValueError: If the action shape or signed gripper labels are invalid.
    """

    source = np.asarray(actions)
    if source.ndim < 1 or source.shape[-1] != 7:
        raise ValueError(
            "Cosmos LIBERO actions must have exactly 7 action dimensions; "
            f"got shape {source.shape}."
        )
    converted = np.array(source, dtype=np.float32, copy=True, order="C")
    if not np.isfinite(converted).all():
        raise ValueError("Cosmos LIBERO actions contain non-finite values")
    gripper = converted[..., -1]
    is_open = np.isclose(gripper, -1.0, atol=1e-6, rtol=0.0)
    is_closed = np.isclose(gripper, 1.0, atol=1e-6, rtol=0.0)
    if not np.all(is_open | is_closed):
        unexpected = np.unique(gripper[~(is_open | is_closed)])[:5]
        raise ValueError(
            "Cosmos LIBERO gripper actions must use signed -1/+1 labels; "
            f"found {unexpected.tolist()}."
        )
    converted[..., -1] = is_open.astype(np.float32)
    return np.ascontiguousarray(converted)


def openpi_world_pilot_actions_from_cosmos_rollout(
    actions: np.ndarray,
) -> np.ndarray:
    """Map continuous signed World Pilot gripper commands to OpenPI ``[0, 1]``.

    The frozen Cosmos World Pilot action head uses the normalized signed
    convention ``-1=open, +1=closed``.  Its sampled gripper values are not
    guaranteed to be exactly ``-1`` or ``+1`` (the released model can produce
    values such as ``-1.04`` or ``+1.03``), so World Pilot uses a sign
    threshold rather than the strict label validator used by the historical
    Cosmos/RECAP dataset path.  Continuous arm coordinates are copied.

    Args:
        actions: One action or an action chunk with final dimension seven.

    Returns:
        A contiguous float32 copy with OpenPI's ``1=open, 0=closed`` gripper.

    Raises:
        ValueError: If the action shape, finiteness, or normalized signed range
            is invalid.
    """

    source = np.asarray(actions)
    if source.ndim < 1 or source.shape[-1] != 7:
        raise ValueError(
            "World Pilot Cosmos actions must have exactly 7 action dimensions; "
            f"got shape {source.shape}."
        )
    converted = np.array(source, dtype=np.float32, copy=True, order="C")
    if not np.isfinite(converted).all():
        raise ValueError("World Pilot Cosmos actions contain non-finite values")
    gripper = converted[..., -1]
    if np.any(np.abs(gripper) > 1.5):
        unexpected = np.unique(gripper[np.abs(gripper) > 1.5])[:5]
        raise ValueError(
            "World Pilot Cosmos gripper values must be in the signed normalized "
            f"range [-1.5, 1.5]; found {unexpected.tolist()}"
        )
    converted[..., -1] = (gripper < 0.0).astype(np.float32)
    return np.ascontiguousarray(converted)


def quat_xyzw_to_axis_angle(quaternion: np.ndarray) -> np.ndarray:
    """Convert a scalar-last LIBERO quaternion to OpenPI axis-angle."""

    quaternion = np.asarray(quaternion, dtype=np.float64)
    if quaternion.shape != (4,):
        raise ValueError(
            f"Expected an xyzw quaternion with shape (4,), got {quaternion.shape}"
        )
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-8:
        raise ValueError("Cannot convert a zero-norm quaternion")
    quaternion = quaternion / norm
    scalar = float(np.clip(quaternion[3], -1.0, 1.0))
    denominator = float(np.sqrt(max(0.0, 1.0 - scalar * scalar)))
    if denominator <= 1e-8:
        return np.zeros(3, dtype=np.float32)
    return np.asarray(
        quaternion[:3] * (2.0 * np.arccos(scalar) / denominator),
        dtype=np.float32,
    )


def axis_angle_to_quat_xyzw(axis_angle: np.ndarray) -> np.ndarray:
    """Invert OpenPI's LIBERO axis-angle representation."""

    axis_angle = np.asarray(axis_angle, dtype=np.float64)
    if axis_angle.shape != (3,):
        raise ValueError(
            f"Expected an axis-angle vector with shape (3,), got {axis_angle.shape}"
        )
    angle = float(np.linalg.norm(axis_angle))
    if angle <= 1e-8:
        return np.asarray([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    half_angle = 0.5 * angle
    vector = axis_angle / angle * np.sin(half_angle)
    quaternion = np.concatenate((vector, np.asarray([np.cos(half_angle)])))
    return np.asarray(quaternion / np.linalg.norm(quaternion), dtype=np.float32)


def cosmos_proprio_from_openpi_state(state: np.ndarray) -> np.ndarray:
    """Map OpenPI state to Cosmos ``[gripper2, xyz, quat_xyzw]`` proprio."""

    state = np.asarray(state, dtype=np.float32)
    if state.shape != (8,):
        raise ValueError(f"Expected OpenPI LIBERO state shape (8,), got {state.shape}")
    return np.concatenate(
        (
            state[6:8],
            state[0:3],
            axis_angle_to_quat_xyzw(state[3:6]),
        )
    ).astype(np.float32)


def openpi_state_from_cosmos_proprio(proprio: np.ndarray) -> np.ndarray:
    """Map Cosmos ``[gripper2, xyz, quat_xyzw]`` proprio to OpenPI state."""

    proprio = np.asarray(proprio, dtype=np.float32)
    if proprio.shape != (9,):
        raise ValueError(
            f"Expected Cosmos LIBERO proprio shape (9,), got {proprio.shape}"
        )
    return np.concatenate(
        (
            proprio[2:5],
            quat_xyzw_to_axis_angle(proprio[5:9]),
            proprio[:2],
        )
    ).astype(np.float32)


__all__ = [
    "axis_angle_to_quat_xyzw",
    "cosmos_proprio_from_openpi_state",
    "openpi_actions_from_cosmos_rollout",
    "openpi_world_pilot_actions_from_cosmos_rollout",
    "openpi_images_from_cosmos_rollout",
    "openpi_state_from_cosmos_proprio",
    "quat_xyzw_to_axis_angle",
]
