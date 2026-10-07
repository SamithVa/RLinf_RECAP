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

"""Pure NumPy calibration and RECAP labelling for frozen Cosmos values.

These functions preserve the equations used by the StarVLA Cosmos pipeline,
but have no dependency on StarVLA, OpenPI, or the Cosmos runtime. Keeping this
layer pure makes the data contract testable before a multi-GPU value-model job
is launched.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np

from rlinf.data.process.advantage import apply_boolean_label, quantile_threshold

AdvantageLabelRule = Literal["starvla", "top_fraction"]


@dataclass(frozen=True)
class IsotonicModel:
    """Piecewise-constant increasing calibration model."""

    block_max_x: np.ndarray
    block_values: np.ndarray

    def predict(self, values: np.ndarray) -> np.ndarray:
        """Calibrate raw values, clipping outside the fitted input range."""

        values = np.asarray(values)
        indices = np.searchsorted(self.block_max_x, values, side="left")
        indices = np.clip(indices, 0, len(self.block_values) - 1)
        return self.block_values[indices].astype(np.float32, copy=False)


@dataclass(frozen=True)
class NStepAdvantage:
    """Frame-aligned outputs of the Cosmos RECAP N-step equation."""

    continuous: np.ndarray
    value_next: np.ndarray
    reward_sum_raw: np.ndarray
    num_valid_rewards: np.ndarray


def stable_episode_split(
    episode_name: str,
    *,
    seed: int,
    validation_fraction: float,
) -> str:
    """Assign an episode deterministically to calibration train or validation."""

    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    digest = hashlib.sha256(f"{seed}:{episode_name}".encode()).digest()
    uniform = int.from_bytes(digest[:8], "little") / float(2**64)
    return "validation" if uniform < validation_fraction else "train"


def make_rewards_and_returns(
    num_frames: int,
    *,
    success: bool,
    gamma: float = 1.0,
    failure_reward: float = -300.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct RECAP rewards and discounted returns for one episode."""

    if num_frames < 1:
        raise ValueError("num_frames must be positive")
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1]")
    if failure_reward >= 0.0:
        raise ValueError("failure_reward must be negative")

    rewards = np.full(num_frames, -1.0, dtype=np.float32)
    rewards[-1] = 0.0 if success else np.float32(failure_reward)
    returns = np.empty_like(rewards)
    running = np.float32(0.0)
    for index in range(num_frames - 1, -1, -1):
        running = rewards[index] + np.float32(gamma) * running
        returns[index] = running
    return rewards, returns


def normalize_minus_one_zero(
    values: np.ndarray,
    minimum: float,
    maximum: float,
) -> np.ndarray:
    """Map values linearly from a shared return range into ``[-1, 0]``."""

    width = maximum - minimum
    if width <= 0:
        raise ValueError(f"Invalid return range: [{minimum}, {maximum}]")
    values = np.asarray(values, dtype=np.float32)
    return ((values - minimum) / width - 1.0).astype(np.float32)


def make_evo_normalized_targets(
    num_frames: int,
    *,
    success: bool,
    task_max_frames: int,
    failure_coef: float = 1.0,
) -> np.ndarray:
    """Construct Evo-RL task-relative value targets directly in ``[-1, 0]``.

    Successful and failed trajectories share a task-specific time scale. A
    failed trajectory receives an additional ``task_max_frames *
    failure_coef`` cost before normalization. With the default coefficient,
    successful targets occupy ``[-0.5, 0]`` and failed targets occupy
    ``[-1, -0.5]`` when an episode reaches the task maximum length.
    """

    if num_frames < 1:
        raise ValueError("num_frames must be positive")
    if task_max_frames < num_frames:
        raise ValueError(
            "task_max_frames must be at least num_frames, got "
            f"{task_max_frames} and {num_frames}"
        )
    if not np.isfinite(failure_coef) or failure_coef < 0.0:
        raise ValueError("failure_coef must be finite and non-negative")

    failure_cost = task_max_frames * failure_coef
    denominator = task_max_frames + failure_cost
    if denominator <= 0.0:
        raise ValueError("The target normalization denominator must be positive")
    remaining = np.arange(num_frames - 1, -1, -1, dtype=np.float32)
    costs = remaining + (0.0 if success else failure_cost)
    return np.clip(-costs / denominator, -1.0, 0.0).astype(np.float32)


def make_dense_rewards_from_targets(targets: np.ndarray) -> np.ndarray:
    """Convert normalized value targets into telescoping dense rewards."""

    targets = np.asarray(targets, dtype=np.float32)
    if targets.ndim != 1 or len(targets) == 0:
        raise ValueError(f"targets must be a non-empty vector, got {targets.shape}")
    if not np.isfinite(targets).all():
        raise ValueError("targets must contain only finite values")
    rewards = np.empty_like(targets)
    rewards[:-1] = targets[:-1] - targets[1:]
    rewards[-1] = targets[-1]
    return rewards


def fit_isotonic_increasing(x: np.ndarray, y: np.ndarray) -> IsotonicModel:
    """Fit increasing isotonic regression with the pool-adjacent-violators rule."""

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or y.shape != x.shape or len(x) == 0:
        raise ValueError(f"Invalid isotonic inputs: {x.shape}/{y.shape}")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Isotonic inputs must be finite")

    order = np.argsort(x, kind="mergesort")
    sorted_x = x[order]
    sorted_y = y[order]
    unique_x, starts, counts = np.unique(
        sorted_x,
        return_index=True,
        return_counts=True,
    )
    sums = np.add.reduceat(sorted_y, starts)
    means = sums / counts

    block_ends: list[int] = []
    block_weights: list[float] = []
    block_values: list[float] = []
    for index, (mean, count) in enumerate(zip(means, counts, strict=True)):
        block_ends.append(index)
        block_weights.append(float(count))
        block_values.append(float(mean))
        while len(block_values) >= 2 and block_values[-2] > block_values[-1]:
            merged_weight = block_weights[-2] + block_weights[-1]
            merged_value = (
                block_values[-2] * block_weights[-2]
                + block_values[-1] * block_weights[-1]
            ) / merged_weight
            block_ends[-2] = block_ends[-1]
            block_weights[-2] = merged_weight
            block_values[-2] = merged_value
            block_ends.pop()
            block_weights.pop()
            block_values.pop()

    return IsotonicModel(
        block_max_x=np.asarray(
            [unique_x[end] for end in block_ends],
            dtype=np.float32,
        ),
        block_values=np.asarray(block_values, dtype=np.float32),
    )


def compute_n_step_advantage(
    rewards: np.ndarray,
    returns: np.ndarray,
    calibrated_values: np.ndarray,
    *,
    lookahead: int,
    gamma: float,
    return_min: float,
    return_max: float,
) -> NStepAdvantage:
    """Compute the frame-aligned N-step TD advantage used by Cosmos RECAP."""

    rewards = np.asarray(rewards, dtype=np.float32)
    returns = np.asarray(returns, dtype=np.float32)
    calibrated_values = np.asarray(calibrated_values, dtype=np.float32)
    if rewards.ndim != 1 or returns.shape != rewards.shape:
        raise ValueError(
            f"Invalid rewards/returns shapes: {rewards.shape}/{returns.shape}"
        )
    if calibrated_values.shape != rewards.shape:
        raise ValueError(
            "calibrated_values must be frame-aligned with rewards: "
            f"{calibrated_values.shape}/{rewards.shape}"
        )
    if len(rewards) == 0:
        raise ValueError("At least one reward is required")
    if lookahead < 1:
        raise ValueError("lookahead must be positive")
    if not 0.0 < gamma <= 1.0:
        raise ValueError("gamma must be in (0, 1]")

    length = len(rewards)
    continuous = np.empty(length, dtype=np.float32)
    value_next = np.empty(length, dtype=np.float32)
    reward_sum_raw = np.empty(length, dtype=np.float32)
    num_valid_rewards = np.empty(length, dtype=np.int16)
    gamma_powers = np.asarray(
        [gamma**step for step in range(lookahead)],
        dtype=np.float32,
    )

    for index in range(length):
        next_index = index + lookahead
        valid = min(lookahead, length - index)
        terminal_bootstrap = next_index >= length
        if abs(gamma - 1.0) < 1e-8:
            raw_sum = (
                float(returns[index])
                if terminal_bootstrap
                else float(returns[index] - returns[next_index])
            )
        else:
            raw_sum = float(
                np.sum(gamma_powers[:valid] * rewards[index : index + valid])
            )
        next_value = 0.0 if terminal_bootstrap else float(calibrated_values[next_index])
        normalized_reward = float(
            normalize_minus_one_zero(
                np.asarray([raw_sum], dtype=np.float32),
                return_min,
                return_max,
            )[0]
        )
        continuous[index] = (
            normalized_reward + (gamma**valid) * next_value - calibrated_values[index]
        )
        value_next[index] = next_value
        reward_sum_raw[index] = raw_sum
        num_valid_rewards[index] = valid

    return NStepAdvantage(
        continuous=continuous,
        value_next=value_next,
        reward_sum_raw=reward_sum_raw,
        num_valid_rewards=num_valid_rewards,
    )


def compute_n_step_advantage_from_dense_rewards(
    rewards: np.ndarray,
    calibrated_values: np.ndarray,
    *,
    lookahead: int,
) -> NStepAdvantage:
    """Compute Evo-RL's undiscounted N-step advantage on normalized rewards."""

    rewards = np.asarray(rewards, dtype=np.float32)
    calibrated_values = np.asarray(calibrated_values, dtype=np.float32)
    if rewards.ndim != 1 or len(rewards) == 0:
        raise ValueError(f"rewards must be a non-empty vector, got {rewards.shape}")
    if calibrated_values.shape != rewards.shape:
        raise ValueError(
            "calibrated_values must be frame-aligned with rewards: "
            f"{calibrated_values.shape}/{rewards.shape}"
        )
    if not np.isfinite(rewards).all() or not np.isfinite(calibrated_values).all():
        raise ValueError(
            "rewards and calibrated_values must contain only finite values"
        )
    if lookahead < 1:
        raise ValueError("lookahead must be positive")

    length = len(rewards)
    continuous = np.empty(length, dtype=np.float32)
    value_next = np.empty(length, dtype=np.float32)
    reward_sum = np.empty(length, dtype=np.float32)
    num_valid_rewards = np.empty(length, dtype=np.int16)
    for index in range(length):
        next_index = index + lookahead
        valid = min(lookahead, length - index)
        dense_sum = float(np.sum(rewards[index : index + valid], dtype=np.float64))
        next_value = (
            0.0 if next_index >= length else float(calibrated_values[next_index])
        )
        continuous[index] = dense_sum + next_value - calibrated_values[index]
        value_next[index] = next_value
        reward_sum[index] = dense_sum
        num_valid_rewards[index] = valid

    return NStepAdvantage(
        continuous=continuous,
        value_next=value_next,
        reward_sum_raw=reward_sum,
        num_valid_rewards=num_valid_rewards,
    )


def compute_raw_progress_advantage(
    raw_values: np.ndarray,
    *,
    success: bool,
    lookahead: int,
    success_terminal_value: float = 1.0,
    failure_terminal_value: float = 0.0,
) -> NStepAdvantage:
    """Compute ``V(t + N) - V(t)`` directly on uncalibrated Cosmos values.

    Raw Cosmos values behave like task progress in ``[0, 1]``. Frames whose
    lookahead runs past the episode end bootstrap from an outcome-dependent
    terminal value, so stalling before a timeout scores below steady progress.
    """

    raw_values = np.asarray(raw_values, dtype=np.float32)
    if raw_values.ndim != 1 or len(raw_values) == 0:
        raise ValueError(
            f"raw_values must be a non-empty vector, got {raw_values.shape}"
        )
    if not np.isfinite(raw_values).all():
        raise ValueError("raw_values must contain only finite values")
    if lookahead < 1:
        raise ValueError("lookahead must be positive")

    length = len(raw_values)
    terminal = success_terminal_value if success else failure_terminal_value
    indices = np.arange(length)
    next_indices = indices + lookahead
    value_next = np.where(
        next_indices < length,
        raw_values[np.minimum(next_indices, length - 1)],
        np.float32(terminal),
    ).astype(np.float32)
    return NStepAdvantage(
        continuous=(value_next - raw_values).astype(np.float32),
        value_next=value_next,
        reward_sum_raw=np.zeros(length, dtype=np.float32),
        num_valid_rewards=np.minimum(lookahead, length - indices).astype(np.int16),
    )


def compute_task_threshold(
    failure_advantages: list[np.ndarray],
    train_advantages: list[np.ndarray],
    *,
    positive_fraction: float,
    label_rule: AdvantageLabelRule = "starvla",
) -> float:
    """Fit a per-task threshold using the selected RECAP labeling rule.

    ``starvla`` preserves the released pipeline: fit on failed training
    episodes, falling back to all training frames when no failures exist.
    ``top_fraction`` fits on every training frame so the requested top fraction
    is independent of episode outcome.
    """

    if label_rule == "starvla":
        source = failure_advantages or train_advantages
    elif label_rule == "top_fraction":
        source = train_advantages
    else:
        raise ValueError(f"Unsupported advantage label rule: {label_rule!r}")
    if not source:
        raise ValueError("At least one training episode is required")
    values = np.concatenate([np.asarray(item) for item in source])
    return quantile_threshold(values, positive_fraction)


def make_advantage_labels(
    continuous: np.ndarray,
    *,
    success: bool,
    threshold: float,
    label_rule: AdvantageLabelRule = "starvla",
) -> np.ndarray:
    """Convert continuous advantages to labels under one explicit rule."""

    continuous = np.asarray(continuous)
    if continuous.ndim != 1:
        raise ValueError(f"continuous must be one-dimensional, got {continuous.shape}")
    if label_rule == "starvla" and success:
        return np.ones(continuous.shape, dtype=np.bool_)
    if label_rule not in {"starvla", "top_fraction"}:
        raise ValueError(f"Unsupported advantage label rule: {label_rule!r}")
    return np.asarray(
        apply_boolean_label(continuous, threshold, inclusive=True),
        dtype=np.bool_,
    )


def make_exact_top_fraction_labels(
    continuous: np.ndarray,
    *,
    positive_fraction: float,
    tie_breaker: np.ndarray | None = None,
) -> np.ndarray:
    """Select exactly the highest requested fraction with deterministic ties."""

    continuous = np.asarray(continuous)
    if continuous.ndim != 1:
        raise ValueError(f"continuous must be one-dimensional, got {continuous.shape}")
    if not 0.0 < positive_fraction < 1.0:
        raise ValueError("positive_fraction must be in (0, 1)")
    if not np.isfinite(continuous).all():
        raise ValueError("continuous must contain only finite values")
    if tie_breaker is None:
        tie_breaker = np.arange(continuous.size, dtype=np.int64)
    else:
        tie_breaker = np.asarray(tie_breaker)
        if tie_breaker.shape != continuous.shape:
            raise ValueError(
                "tie_breaker must match continuous shape, got "
                f"{tie_breaker.shape} and {continuous.shape}"
            )
    positive_count = int(np.ceil(continuous.size * positive_fraction))
    order = np.lexsort((tie_breaker, -continuous.astype(np.float64, copy=False)))
    labels = np.zeros(continuous.shape, dtype=np.bool_)
    labels[order[:positive_count]] = True
    return labels


__all__ = [
    "IsotonicModel",
    "NStepAdvantage",
    "compute_n_step_advantage",
    "compute_n_step_advantage_from_dense_rewards",
    "compute_task_threshold",
    "fit_isotonic_increasing",
    "make_advantage_labels",
    "make_dense_rewards_from_targets",
    "make_evo_normalized_targets",
    "make_exact_top_fraction_labels",
    "make_rewards_and_returns",
    "normalize_minus_one_zero",
    "stable_episode_split",
]
