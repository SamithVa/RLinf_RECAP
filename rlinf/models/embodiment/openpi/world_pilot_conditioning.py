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

"""Small trainable adapters for the native OpenPI World Pilot extension.

Cosmos is a frozen teacher.  The modules in this file only consume detached
Cosmos outputs and produce conditioning representations for Pi0.5; no Cosmos
parameter is imported or called from the model process.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class WorldPilotConfig:
    """Configuration for latent and action steering on native Pi0.5."""

    enabled: bool = False
    use_latent_steering: bool = False
    use_action_steering: bool = False
    use_value_steering: bool = False
    use_recap_cfg: bool = False
    recap_unconditional_prob: float = 0.1
    recap_guidance_scale: float = 1.5
    recap_positive_suffix: str = "\nAdvantage: positive"
    condition_dropout_prob: float = 0.3
    condition_dropout_mode: str = "joint"
    shuffle_pair: bool = False
    latent_channels: int = 16
    latent_frames: int = 2
    latent_resolution: int = 28
    latent_tokens_per_view: int = 32
    latent_token_count: int = 64
    latent_output_dim: int = 2048
    prefix_hidden_dim: int = 2048
    cross_attention_heads: int = 8
    residual_scale_init: float = 0.0
    action_horizon: int = 10
    action_dim: int = 7
    action_hidden_dim: int = 256
    action_encoder_layers: int = 2
    action_encoder_heads: int = 4
    action_prior_dim: int = 1024
    cosmos_action_horizon: int = 16
    cosmos_action_frequency_hz: float = 20.0
    pi05_action_frequency_hz: float = 20.0
    cosmos_action_representation: str = "minmax_normalized_minus1_plus1"
    pi05_action_representation: str = "openpi_normalized_gripper_0_1"
    gripper_alignment: str = "nearest"
    paired_cache_schema: str = "rlinf.cosmos-world-pilot-libero.v1"
    value_input_dim: int = 3
    value_hidden_dim: int = 256
    value_epsilon: float = 1e-4

    def __post_init__(self) -> None:
        if (
            self.use_latent_steering
            or self.use_action_steering
            or self.use_value_steering
        ) and not self.enabled:
            raise ValueError("World Pilot steering requires world_pilot.enabled=true")
        if self.use_recap_cfg and not self.enabled:
            raise ValueError("World Pilot RECAP requires world_pilot.enabled=true")
        if not 0.0 <= self.recap_unconditional_prob <= 1.0:
            raise ValueError("recap_unconditional_prob must be in [0, 1]")
        if self.recap_guidance_scale < 0.0:
            raise ValueError("recap_guidance_scale must be non-negative")
        if not 0.0 <= float(self.condition_dropout_prob) <= 1.0:
            raise ValueError("condition_dropout_prob must be in [0, 1]")
        if self.condition_dropout_mode not in {"none", "joint", "latent", "action"}:
            raise ValueError(
                "condition_dropout_mode must be one of none/joint/latent/action"
            )
        if self.use_value_steering and not self.use_latent_steering:
            raise ValueError("World Pilot value steering requires latent steering")
        if self.value_input_dim != 3:
            raise ValueError("World Pilot value_input_dim must be 3")
        if self.value_hidden_dim < 1:
            raise ValueError("World Pilot value_hidden_dim must be positive")
        if not 0.0 < self.value_epsilon < 0.5:
            raise ValueError("World Pilot value_epsilon must be in (0, 0.5)")
        if self.latent_channels < 1 or self.latent_frames < 1:
            raise ValueError("World Pilot latent dimensions must be positive")
        if self.latent_token_count != self.latent_frames * self.latent_tokens_per_view:
            raise ValueError(
                "latent_token_count must equal latent_frames * latent_tokens_per_view"
            )
        if self.latent_output_dim != self.prefix_hidden_dim:
            raise ValueError(
                "latent_output_dim must match prefix_hidden_dim for cross-attention"
            )
        if (
            self.cross_attention_heads < 1
            or self.prefix_hidden_dim % self.cross_attention_heads
        ):
            raise ValueError(
                "prefix_hidden_dim must be divisible by cross_attention_heads"
            )
        if self.action_horizon < 1 or self.action_dim < 1:
            raise ValueError("World Pilot action dimensions must be positive")
        if (
            self.action_encoder_heads < 1
            or self.action_hidden_dim % self.action_encoder_heads
        ):
            raise ValueError(
                "action_hidden_dim must be divisible by action_encoder_heads"
            )
        if self.action_prior_dim < 1:
            raise ValueError("action_prior_dim must be positive")
        if self.cosmos_action_frequency_hz <= 0 or self.pi05_action_frequency_hz <= 0:
            raise ValueError("World Pilot action frequencies must be positive")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "WorldPilotConfig":
        """Build the dataclass from an OmegaConf or Python mapping."""

        if value is None:
            return cls()
        known = {field.name for field in fields(cls)}
        kwargs = {key: value[key] for key in value if key in known}
        return cls(**kwargs)


def align_world_pilot_actions(
    actions: torch.Tensor,
    *,
    target_horizon: int,
    target_dim: int,
    source_frequency_hz: float = 1.0,
    target_frequency_hz: float = 1.0,
    gripper_alignment: str = "nearest",
) -> torch.Tensor:
    """Map a Cosmos ``[B, H, 7]`` trajectory to the Pi0.5 prior horizon.

    The six continuous dimensions use linear interpolation at the target
    timestamps.  The gripper is a command, not a continuous pose coordinate,
    and is therefore sampled with nearest-neighbour/zero-order hold.  Cosmos
    uses ``-1=open,+1=closed``; the OpenPI few-shot checkpoint uses
    ``1=open,0=closed``.
    """

    if actions.ndim != 3:
        raise ValueError(
            f"World Pilot actions must be [B,H,D], got {tuple(actions.shape)}"
        )
    if actions.shape[-1] != target_dim:
        raise ValueError(
            f"World Pilot action dimension is {actions.shape[-1]}, expected {target_dim}"
        )
    if target_horizon < 1:
        raise ValueError("target_horizon must be positive")
    if source_frequency_hz <= 0 or target_frequency_hz <= 0:
        raise ValueError("Action frequencies must be positive")
    if gripper_alignment not in {"nearest", "zero_order_hold"}:
        raise ValueError("gripper_alignment must be nearest or zero_order_hold")
    source = actions.detach().to(dtype=torch.float32)
    source_continuous = source[..., :-1]
    source_horizon = source.shape[1]
    if source_horizon < 1:
        raise ValueError("World Pilot action horizon must be positive")
    # Index the WAM trajectory by physical time instead of compressing its
    # full horizon into the Pi0.5 horizon.  At equal 20 Hz frequencies,
    # target steps 0..9 therefore use source steps 0..9 and the tail is held
    # only when the target horizon extends beyond the source horizon.
    positions = (
        torch.arange(target_horizon, device=source.device, dtype=torch.float32)
        * float(source_frequency_hz)
        / float(target_frequency_hz)
    )
    left = positions.floor().long().clamp(0, max(source_horizon - 1, 0))
    right = positions.ceil().long().clamp(0, max(source_horizon - 1, 0))
    weight = (positions - positions.floor()).to(dtype=source.dtype)
    left_values = source_continuous.index_select(1, left)
    right_values = source_continuous.index_select(1, right)
    continuous = left_values + (right_values - left_values) * weight[None, :, None]
    indices = positions.round().long().clamp(0, max(source_horizon - 1, 0))
    raw_gripper = source[..., -1]
    # Cosmos/LIBERO uses -1=open,+1=closed, while the OpenPI few-shot
    # checkpoint uses 1=open,0=closed.  The cache is already converted to the
    # latter representation, so accept both forms without silently mapping an
    # OpenPI ``1`` to closed.
    if bool(torch.any(raw_gripper < -0.5)):
        if bool(torch.any(raw_gripper.abs() > 1.5)):
            raise ValueError("Signed World Pilot gripper values must be in [-1.5, 1.5]")
        open_gripper = (raw_gripper < 0.0).to(dtype=source.dtype)
    else:
        binary_labels = torch.isclose(
            raw_gripper,
            raw_gripper.round(),
            atol=1e-5,
            rtol=0.0,
        ) & ((raw_gripper.round() == 0.0) | (raw_gripper.round() == 1.0))
        if not bool(torch.all(binary_labels)):
            raise ValueError("OpenPI World Pilot gripper values must be 0 or 1")
        open_gripper = raw_gripper
    gripper = open_gripper.index_select(1, indices)
    return torch.cat([continuous, gripper[..., None]], dim=-1)


def normalize_world_pilot_action_prior(
    actions: torch.Tensor,
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    q01: torch.Tensor | None = None,
    q99: torch.Tensor | None = None,
    use_quantiles: bool = False,
) -> torch.Tensor:
    """Apply the same OpenPI action normalization as the SFT target.

    Pi0.5 uses quantile normalization, whereas Pi0 uses z-score
    normalization.  World Pilot fields bypass the generic OpenPI transform,
    so the model calls this helper explicitly after temporal/gripper alignment.
    """

    actions = torch.as_tensor(actions)
    action_dim = actions.shape[-1]
    if mean.numel() < action_dim or std.numel() < action_dim:
        raise ValueError("OpenPI action normalization has too few dimensions")
    mean = mean.flatten()[:action_dim].to(device=actions.device, dtype=actions.dtype)
    std = std.flatten()[:action_dim].to(device=actions.device, dtype=actions.dtype)
    if use_quantiles:
        if q01 is None or q99 is None:
            raise ValueError(
                "Quantile OpenPI action normalization requires q01 and q99"
            )
        q01 = q01.flatten()[:action_dim].to(device=actions.device, dtype=actions.dtype)
        q99 = q99.flatten()[:action_dim].to(device=actions.device, dtype=actions.dtype)
        return (actions - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0
    return (actions - mean) / (std + 1e-6)


class WorldPilotDynamicsEncoder(nn.Module):
    """Encode two Cosmos future views into fixed-size future tokens."""

    def __init__(self, config: WorldPilotConfig) -> None:
        super().__init__()
        self.config = config
        self.input_norm = nn.LayerNorm(config.latent_channels)
        self.projection = nn.Sequential(
            nn.Linear(config.latent_channels, config.prefix_hidden_dim // 4),
            nn.GELU(),
            nn.Linear(config.prefix_hidden_dim // 4, config.latent_output_dim),
        )
        self.output_norm = nn.LayerNorm(config.latent_output_dim)
        self.view_embeddings = nn.Parameter(
            torch.zeros(config.latent_frames, config.latent_output_dim)
        )
        self.position_embeddings = nn.Parameter(
            torch.zeros(config.latent_tokens_per_view, config.latent_output_dim)
        )
        self.type_embedding = nn.Parameter(torch.zeros(1, config.latent_output_dim))
        nn.init.normal_(self.view_embeddings, std=0.02)
        nn.init.normal_(self.position_embeddings, std=0.02)
        nn.init.normal_(self.type_embedding, std=0.02)

    def forward(self, future_latent: torch.Tensor) -> torch.Tensor:
        """Return ``[B, latent_token_count, prefix_hidden_dim]`` tokens."""

        if future_latent.ndim != 5:
            raise ValueError(
                "World Pilot future latent must have [B,C,V,H,W] shape, got "
                f"{tuple(future_latent.shape)}"
            )
        expected = (
            self.config.latent_channels,
            self.config.latent_frames,
            self.config.latent_resolution,
            self.config.latent_resolution,
        )
        if tuple(future_latent.shape[1:]) != expected:
            raise ValueError(
                f"World Pilot future latent shape {tuple(future_latent.shape[1:])}; "
                f"expected {expected}"
            )
        latent = future_latent.detach().to(
            device=self.view_embeddings.device,
            dtype=self.view_embeddings.dtype,
        )
        # Adaptive pooling to (4, 8) gives 32 spatial tokens per future view.
        latent = latent.permute(0, 2, 1, 3, 4).flatten(0, 1)
        latent = F.adaptive_avg_pool2d(latent, (4, 8))
        latent = latent.flatten(2).transpose(1, 2)
        latent = self.projection(self.input_norm(latent))
        latent = self.output_norm(latent)
        batch_size = future_latent.shape[0]
        latent = latent.reshape(
            batch_size,
            self.config.latent_frames,
            self.config.latent_tokens_per_view,
            self.config.latent_output_dim,
        )
        latent = (
            latent
            + self.view_embeddings[None, :, None, :]
            + self.position_embeddings[None, None, :, :]
            + self.type_embedding[None, None, None, :]
        )
        return latent.reshape(batch_size, self.config.latent_token_count, -1)


class WorldPilotLatentCrossAttention(nn.Module):
    """Residual cross-attention from Pi0.5 prefix to future latent tokens."""

    def __init__(self, config: WorldPilotConfig) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(config.prefix_hidden_dim)
        self.key_norm = nn.LayerNorm(config.latent_output_dim)
        self.attention = nn.MultiheadAttention(
            config.prefix_hidden_dim,
            config.cross_attention_heads,
            batch_first=True,
        )
        self.output = nn.Linear(config.prefix_hidden_dim, config.prefix_hidden_dim)
        self.residual_scale = nn.Parameter(
            # FSDP rejects zero-dimensional parameters.  Keep this as a
            # single-element tensor; broadcasting in ``forward`` preserves
            # the intended scalar residual gate.
            torch.tensor([float(config.residual_scale_init)])
        )

    def forward(
        self,
        prefix: torch.Tensor,
        future_tokens: torch.Tensor,
        residual_keep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply one residual cross-attention operation."""

        if prefix.shape[-1] != future_tokens.shape[-1]:
            raise ValueError(
                "Future tokens and Pi0.5 prefix must use the same width: "
                f"{prefix.shape[-1]} != {future_tokens.shape[-1]}"
            )
        query = self.query_norm(prefix)
        key_value = self.key_norm(future_tokens)
        attended, _ = self.attention(query, key_value, key_value, need_weights=False)
        residual = torch.tanh(self.residual_scale) * self.output(attended)
        if residual_keep is not None:
            if residual_keep.ndim != 1 or residual_keep.shape[0] != prefix.shape[0]:
                raise ValueError(
                    "World Pilot latent keep mask must have shape [batch], got "
                    f"{tuple(residual_keep.shape)} for batch {prefix.shape[0]}"
                )
            residual = residual * residual_keep[:, None, None].to(
                device=residual.device, dtype=residual.dtype
            )
        return prefix + residual


class WorldPilotActionPriorEncoder(nn.Module):
    """Compress an anticipated action trajectory into one expert token."""

    def __init__(self, config: WorldPilotConfig) -> None:
        super().__init__()
        self.config = config
        self.input_projection = nn.Linear(config.action_dim, config.action_hidden_dim)
        self.position_embeddings = nn.Parameter(
            torch.zeros(1, config.action_horizon, config.action_hidden_dim)
        )
        layer = nn.TransformerEncoderLayer(
            d_model=config.action_hidden_dim,
            nhead=config.action_encoder_heads,
            dim_feedforward=config.action_hidden_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(
            layer,
            num_layers=config.action_encoder_layers,
        )
        self.output = nn.Sequential(
            nn.LayerNorm(config.action_hidden_dim),
            nn.Linear(config.action_hidden_dim, config.action_prior_dim),
        )
        nn.init.normal_(self.position_embeddings, std=0.02)

    def forward(self, anticipated_actions: torch.Tensor) -> torch.Tensor:
        """Return one ``[B, 1, action_prior_dim]`` token per sample."""

        if anticipated_actions.ndim != 3:
            raise ValueError(
                "World Pilot anticipated actions must be [B,H,D], got "
                f"{tuple(anticipated_actions.shape)}"
            )
        config = self.config
        if tuple(anticipated_actions.shape[1:]) != (
            config.action_horizon,
            config.action_dim,
        ):
            raise ValueError(
                "World Pilot anticipated action shape "
                f"{tuple(anticipated_actions.shape[1:])}; expected "
                f"{(config.action_horizon, config.action_dim)}"
            )
        actions = anticipated_actions.detach().to(
            device=self.position_embeddings.device,
            dtype=self.position_embeddings.dtype,
        )
        hidden = self.input_projection(actions) + self.position_embeddings
        hidden = self.temporal_encoder(hidden)
        pooled = hidden.mean(dim=1, keepdim=True)
        return self.output(pooled)


class WorldPilotValueEncoder(nn.Module):
    """Encode one normalized Cosmos value as an E3+ conditioning token."""

    def __init__(self, config: WorldPilotConfig) -> None:
        super().__init__()
        self.value_epsilon = float(config.value_epsilon)
        self.type_embedding = nn.Parameter(torch.zeros(1, config.prefix_hidden_dim))
        self.input_norm = nn.LayerNorm(config.value_input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(config.value_input_dim, config.value_hidden_dim),
            nn.GELU(),
            nn.Linear(config.value_hidden_dim, config.prefix_hidden_dim),
        )
        self.output_norm = nn.LayerNorm(config.prefix_hidden_dim)
        nn.init.normal_(self.type_embedding, std=0.02)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        """Return one token per sample from a normalized value in ``[0, 1]``."""

        value = value.detach().reshape(-1).to(dtype=torch.float32)
        if not torch.isfinite(value).all():
            raise ValueError("World Pilot value contains non-finite entries")
        if torch.any((value < 0.0) | (value > 1.0)):
            raise ValueError("World Pilot normalized value must lie in [0, 1]")
        value = value.clamp(self.value_epsilon, 1.0 - self.value_epsilon)
        features = torch.stack(
            [value, 1.0 - value, torch.log(value) - torch.log1p(-value)], dim=-1
        )
        weight = self.mlp[0].weight
        features = features.to(device=weight.device, dtype=weight.dtype)
        token = self.output_norm(self.mlp(self.input_norm(features)))
        return token[:, None, :] + self.type_embedding[None, :, :]


__all__ = [
    "WorldPilotActionPriorEncoder",
    "WorldPilotConfig",
    "WorldPilotDynamicsEncoder",
    "WorldPilotLatentCrossAttention",
    "WorldPilotValueEncoder",
    "align_world_pilot_actions",
    "normalize_world_pilot_action_prior",
]
