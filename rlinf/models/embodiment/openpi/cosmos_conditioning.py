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

"""Small, frozen-Cosmos adapters used by the native OpenPI extension.

The adapter is intentionally independent of the StarVLA package.  Cosmos is
run offline (or by the evaluation worker) and its outputs are detached before
they reach this module; only the adapter parameters are trained.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


class CosmosFutureVisualValueProjector(nn.Module):
    """Project Cosmos future visual latents and a scalar value into prefix tokens.

    Cosmos LIBERO latents use ``[B, C, T, H, W]`` with semantic indices 1 and
    2 corresponding to wrist and primary future views.  Cached data may
    already contain only those two views, which this class also accepts.
    """

    def __init__(
        self,
        *,
        latent_channels: int = 16,
        latent_resolution: int = 28,
        patch_size: int = 7,
        hidden_dim: int = 512,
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
                "Cosmos LIBERO conditioning expects exactly two visual indices, "
                f"got {self.visual_indices}."
            )
        if len(set(self.visual_indices)) != len(self.visual_indices):
            raise ValueError("Cosmos visual indices must be unique.")
        if min(self.visual_indices) < 0:
            raise ValueError("Cosmos visual indices must be non-negative.")
        if self.latent_resolution % self.patch_size:
            raise ValueError(
                "latent_resolution must be divisible by patch_size: "
                f"{self.latent_resolution} % {self.patch_size} != 0"
            )
        if not 0.0 < self.value_epsilon < 0.5:
            raise ValueError("value_epsilon must be in (0, 0.5).")

        patch_dim = self.latent_channels * self.patch_size * self.patch_size
        patches_per_axis = self.latent_resolution // self.patch_size
        self.num_patches_per_view = patches_per_axis**2
        self.num_visual_tokens = len(self.visual_indices) * self.num_patches_per_view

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
                "Cosmos future latent must have shape [B, C, T, H, W], got "
                f"{tuple(future_latent.shape)}."
            )
        _, channels, semantic_frames, height, width = future_latent.shape
        if channels != self.latent_channels:
            raise ValueError(
                f"Expected {self.latent_channels} Cosmos latent channels, got {channels}."
            )
        if (height, width) != (self.latent_resolution, self.latent_resolution):
            raise ValueError(
                "Unexpected Cosmos latent resolution: "
                f"expected {(self.latent_resolution, self.latent_resolution)}, "
                f"got {(height, width)}."
            )
        if semantic_frames == len(self.visual_indices):
            return future_latent
        if semantic_frames <= max(self.visual_indices):
            raise ValueError(
                f"Cosmos latent has {semantic_frames} semantic frames, but indices "
                f"{self.visual_indices} were requested."
            )
        indices = torch.as_tensor(self.visual_indices, device=future_latent.device)
        return torch.index_select(future_latent, dim=2, index=indices)

    def _project_visual_tokens(self, future_latent: torch.Tensor) -> torch.Tensor:
        visual_latent = self._select_visual_latents(future_latent)
        batch_size, channels, num_views, height, width = (
            visual_latent.shape[0],
            visual_latent.shape[1],
            visual_latent.shape[2],
            visual_latent.shape[3],
            visual_latent.shape[4],
        )
        visual_latent = visual_latent.permute(0, 2, 1, 3, 4).reshape(
            batch_size * num_views, channels, height, width
        )
        weight = self.patch_mlp[0].weight
        visual_latent = visual_latent.to(device=weight.device, dtype=weight.dtype)
        patches = F.unfold(
            visual_latent,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        ).transpose(1, 2)
        tokens = self.patch_mlp(self.patch_norm(patches))
        tokens = self.visual_output_norm(tokens)
        tokens = tokens.reshape(
            batch_size, num_views, self.num_patches_per_view, self.output_dim
        )
        tokens = tokens + self.view_embeddings[None, :, None, :]
        tokens = tokens + self.patch_position_embeddings[None, None, :, :]
        return tokens.flatten(1, 2)

    def _project_value_token(self, value: torch.Tensor, batch_size: int) -> torch.Tensor:
        if value.numel() != batch_size:
            raise ValueError(
                f"Expected one Cosmos value per sample ({batch_size}), got "
                f"shape {tuple(value.shape)}."
            )
        weight = self.value_mlp[0].weight
        value = value.reshape(batch_size).to(device=weight.device, dtype=torch.float32)
        value = value.clamp(self.value_epsilon, 1.0 - self.value_epsilon)
        value_features = torch.stack(
            [value, 1.0 - value, torch.log(value) - torch.log1p(-value)], dim=-1
        ).to(dtype=weight.dtype)
        token = self.value_output_norm(self.value_mlp(value_features))
        return token[:, None, :] + self.value_type_embedding[None, :, :]

    def forward(
        self, future_latent: torch.Tensor, value: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return visual-future tokens and one value token per sample."""

        # Cosmos is a frozen teacher.  Detaching here makes that contract
        # explicit even if callers accidentally pass tensors with gradients.
        future_latent = future_latent.detach()
        value = value.detach()
        visual_tokens = self._project_visual_tokens(future_latent)
        value_token = self._project_value_token(value, visual_tokens.shape[0])
        return visual_tokens, value_token


__all__ = ["CosmosFutureVisualValueProjector"]
