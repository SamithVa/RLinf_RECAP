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

"""Cosmos future-visual and value conditioning for OpenPI CFG models."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class CosmosFutureVisualValueProjector(nn.Module):
    """Project frozen Cosmos outputs into PaliGemma prefix tokens.

    Cosmos Policy emits a latent with shape ``[B, C, T, H, W]``. The
    LIBERO joint-generation contract uses semantic index 0 for future
    proprio and indices 1 and 2 for future wrist and primary images. Caches
    may already contain only the two visual indices.

    Args:
        latent_channels: Number of Cosmos latent channels.
        latent_resolution: Height and width of each latent view.
        patch_size: Non-overlapping latent patch size.
        hidden_dim: Hidden dimension of both projector MLPs.
        output_dim: PaliGemma language-model embedding dimension.
        visual_indices: Semantic indices of wrist and primary future views.
        value_epsilon: Clamp used before computing the value logit feature.
    """

    def __init__(
        self,
        *,
        latent_channels: int,
        latent_resolution: int,
        patch_size: int,
        hidden_dim: int,
        output_dim: int,
        visual_indices: Sequence[int] = (1, 2),
        value_epsilon: float = 1e-4,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.latent_resolution = int(latent_resolution)
        self.patch_size = int(patch_size)
        self.output_dim = int(output_dim)
        self.visual_indices = tuple(int(index) for index in visual_indices)
        self.value_epsilon = float(value_epsilon)

        if len(self.visual_indices) != 2:
            raise ValueError(
                "Expected exactly two future visual indices, "
                f"got {self.visual_indices}"
            )
        if len(set(self.visual_indices)) != len(self.visual_indices):
            raise ValueError(
                f"Future visual indices must be unique, got {self.visual_indices}"
            )
        if min(self.visual_indices) < 0:
            raise ValueError(
                "Future visual indices must be non-negative, "
                f"got {self.visual_indices}"
            )
        if self.latent_resolution % self.patch_size != 0:
            raise ValueError(
                f"latent_resolution={self.latent_resolution} must be divisible "
                f"by patch_size={self.patch_size}"
            )
        if not 0.0 < self.value_epsilon < 0.5:
            raise ValueError(
                f"value_epsilon must be in (0, 0.5), got {self.value_epsilon}"
            )

        patch_dim = self.latent_channels * self.patch_size * self.patch_size
        patches_per_axis = self.latent_resolution // self.patch_size
        self.num_patches_per_view = patches_per_axis**2
        self.num_visual_tokens = (
            len(self.visual_indices) * self.num_patches_per_view
        )

        self.patch_norm = nn.LayerNorm(patch_dim)
        self.patch_mlp = nn.Sequential(
            nn.Linear(patch_dim, int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), self.output_dim),
        )
        self.visual_output_norm = nn.LayerNorm(self.output_dim)
        self.view_embeddings = nn.Parameter(
            torch.empty(len(self.visual_indices), self.output_dim)
        )
        self.patch_position_embeddings = nn.Parameter(
            torch.empty(self.num_patches_per_view, self.output_dim)
        )

        self.value_mlp = nn.Sequential(
            nn.Linear(3, int(hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(hidden_dim), self.output_dim),
        )
        self.value_output_norm = nn.LayerNorm(self.output_dim)
        self.value_type_embedding = nn.Parameter(torch.empty(1, self.output_dim))

        nn.init.normal_(self.view_embeddings, std=0.02)
        nn.init.normal_(self.patch_position_embeddings, std=0.02)
        nn.init.normal_(self.value_type_embedding, std=0.02)

    def _select_visual_latents(self, future_latent: torch.Tensor) -> torch.Tensor:
        if future_latent.ndim != 5:
            raise ValueError(
                "Cosmos future latent must have shape [B, C, T, H, W], "
                f"got {tuple(future_latent.shape)}"
            )
        _, channels, semantic_frames, height, width = future_latent.shape
        if channels != self.latent_channels:
            raise ValueError(
                f"Expected {self.latent_channels} latent channels, got {channels}"
            )
        if (height, width) != (
            self.latent_resolution,
            self.latent_resolution,
        ):
            raise ValueError(
                "Expected latent resolution "
                f"{(self.latent_resolution, self.latent_resolution)}, "
                f"got {(height, width)}"
            )

        if semantic_frames == len(self.visual_indices):
            return future_latent
        if semantic_frames <= max(self.visual_indices):
            raise ValueError(
                f"Future latent has {semantic_frames} semantic frames but visual "
                f"indices {self.visual_indices} were requested"
            )
        indices = torch.as_tensor(self.visual_indices, device=future_latent.device)
        return torch.index_select(future_latent, dim=2, index=indices)

    def _project_visual_tokens(self, future_latent: torch.Tensor) -> torch.Tensor:
        visual_latent = self._select_visual_latents(future_latent)
        batch_size, channels, num_views, height, width = visual_latent.shape
        visual_latent = visual_latent.permute(0, 2, 1, 3, 4).reshape(
            batch_size * num_views,
            channels,
            height,
            width,
        )
        visual_latent = visual_latent.to(
            device=self.patch_mlp[0].weight.device,
            dtype=self.patch_mlp[0].weight.dtype,
        )
        patches = F.unfold(
            visual_latent,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        ).transpose(1, 2)
        tokens = self.patch_mlp(self.patch_norm(patches))
        tokens = self.visual_output_norm(tokens)
        tokens = tokens.reshape(
            batch_size,
            num_views,
            self.num_patches_per_view,
            self.output_dim,
        )
        tokens = tokens + self.view_embeddings[None, :, None, :]
        tokens = tokens + self.patch_position_embeddings[None, None, :, :]
        return tokens.flatten(1, 2)

    def _project_value_token(
        self,
        value: torch.Tensor,
        batch_size: int,
    ) -> torch.Tensor:
        if value.numel() != batch_size:
            raise ValueError(
                f"Expected one Cosmos value per sample ({batch_size}), "
                f"got shape {tuple(value.shape)}"
            )
        value = value.reshape(batch_size).to(
            device=self.value_mlp[0].weight.device,
            dtype=torch.float32,
        )
        value = value.clamp(self.value_epsilon, 1.0 - self.value_epsilon)
        value_features = torch.stack(
            [
                value,
                1.0 - value,
                torch.log(value) - torch.log1p(-value),
            ],
            dim=-1,
        ).to(dtype=self.value_mlp[0].weight.dtype)
        token = self.value_output_norm(self.value_mlp(value_features))
        return token[:, None, :] + self.value_type_embedding[None, :, :]

    def forward(
        self,
        future_latent: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return visual-future tokens and one scalar-value token."""

        visual_tokens = self._project_visual_tokens(future_latent.detach())
        value_token = self._project_value_token(
            value.detach(),
            visual_tokens.shape[0],
        )
        return visual_tokens, value_token


__all__ = ["CosmosFutureVisualValueProjector"]
