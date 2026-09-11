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

"""Native OpenPI Pi0.5 model with World Pilot steering paths.

The implementation intentionally subclasses RLinf's native OpenPI policy.  A
disabled instance is never constructed by the factory; the baseline therefore
uses the unmodified OpenPI class.  Enabled instances add one residual latent
cross-attention operation before PaliGemma block 0 and, optionally, one
anticipated-action token before the noisy action tokens in the Action Expert.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from openpi.models import model as _model
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
from torch.utils._pytree import tree_map

from rlinf.models.embodiment.openpi.cosmos_recap_action_model import (
    apply_cfg_velocity,
    compute_cfg_routing_masks,
)
from rlinf.models.embodiment.openpi.openpi_action_model import (
    OpenPi0Config,
    OpenPi0ForRLActionPrediction,
)
from rlinf.models.embodiment.openpi.world_pilot_conditioning import (
    WorldPilotActionPriorEncoder,
    WorldPilotConfig,
    WorldPilotDynamicsEncoder,
    WorldPilotLatentCrossAttention,
    WorldPilotValueEncoder,
    align_world_pilot_actions,
    normalize_world_pilot_action_prior,
)
from rlinf.utils.pytree import register_pytree_dataclasses


@dataclass(frozen=True)
class WorldPilotOpenPi0Config(OpenPi0Config):
    """Native OpenPI config carrying optional World Pilot adapters."""

    world_pilot: WorldPilotConfig = field(default_factory=WorldPilotConfig)


def requires_world_pilot_sampling(config: WorldPilotConfig) -> bool:
    """Return whether rollout needs the World Pilot sampling path."""

    return bool(
        config.use_latent_steering
        or config.use_action_steering
        or config.use_value_steering
        or config.use_recap_cfg
    )


class OpenPi0ForWorldPilotActionPrediction(OpenPi0ForRLActionPrediction):
    """Pi0.5 with frozen-Cosmos future latent and action-prior conditioning."""

    config: WorldPilotOpenPi0Config

    def __init__(self, config: WorldPilotOpenPi0Config):
        super().__init__(config)
        pilot = config.world_pilot
        if not pilot.enabled:
            raise ValueError(
                "OpenPi0ForWorldPilotActionPrediction requires world_pilot.enabled=true"
            )
        if (
            pilot.prefix_hidden_dim
            != self.paligemma_with_expert.paligemma.language_model.config.hidden_size
        ):
            raise ValueError(
                "World Pilot prefix_hidden_dim must match the Pi0.5 VLM width: "
                f"{pilot.prefix_hidden_dim} != "
                f"{self.paligemma_with_expert.paligemma.language_model.config.hidden_size}"
            )
        expert_width = self.paligemma_with_expert.gemma_expert.config.hidden_size
        if pilot.action_prior_dim != expert_width:
            raise ValueError(
                "World Pilot action_prior_dim must match the Pi0.5 Action Expert width: "
                f"{pilot.action_prior_dim} != {expert_width}"
            )
        if pilot.action_horizon != config.action_horizon:
            raise ValueError(
                "World Pilot action_horizon must match native OpenPI action_horizon"
            )
        if pilot.action_dim != config.action_env_dim:
            raise ValueError(
                "World Pilot action_dim must match native OpenPI action_dim"
            )

        # OpenPI's joint PaliGemma/Action-Expert forward always checkpoints
        # Gemma expert layers while training.  Set that state once here instead
        # of disabling it at the start of every SFT micro-batch and making the
        # upstream forward force-enable it again.  Keep the outer PI0 flag
        # disabled to avoid nesting a whole-forward checkpoint around the
        # expert's per-layer checkpoints.
        expert = self.paligemma_with_expert.gemma_expert.model
        if hasattr(expert, "gradient_checkpointing"):
            expert.gradient_checkpointing = True

        self.world_pilot_dynamics_encoder = WorldPilotDynamicsEncoder(pilot)
        self.world_pilot_latent_cross_attention = WorldPilotLatentCrossAttention(pilot)
        self.world_pilot_action_encoder = WorldPilotActionPriorEncoder(pilot)
        self.world_pilot_e3_plus_value_encoder = WorldPilotValueEncoder(pilot)
        self.world_pilot_null_action_prior = torch.nn.Parameter(
            torch.zeros(1, 1, pilot.action_prior_dim)
        )
        self.world_pilot_action_type_embedding = torch.nn.Parameter(
            torch.zeros(1, 1, pilot.action_prior_dim)
        )
        torch.nn.init.normal_(self.world_pilot_action_type_embedding, std=0.02)
        # These are deliberately non-persistent buffers: the base few-shot
        # checkpoint has no World Pilot parameters, while the prior must use
        # exactly the same seven-dimensional OpenPI statistics at train and
        # online-eval time.
        self.register_buffer(
            "world_pilot_action_prior_mean",
            torch.zeros(pilot.action_dim),
            persistent=False,
        )
        self.register_buffer(
            "world_pilot_action_prior_std",
            torch.ones(pilot.action_dim),
            persistent=False,
        )
        self.register_buffer(
            "world_pilot_action_prior_q01",
            torch.zeros(pilot.action_dim),
            persistent=False,
        )
        self.register_buffer(
            "world_pilot_action_prior_q99",
            torch.ones(pilot.action_dim),
            persistent=False,
        )
        self._world_pilot_action_stats_set = False
        self._world_pilot_action_use_quantiles = False
        self._active_world_pilot_action_prior: torch.Tensor | None = None

    def setup_wrappers(self, transforms=(), output_transforms=()):
        super().setup_wrappers(transforms, output_transforms)
        self._tokenize_transform = next(
            (
                item
                for item in self._input_transform.transforms
                if type(item).__name__ == "TokenizePrompt"
            ),
            None,
        )

    def _positive_prompts(self, prompts: Sequence[str], state: torch.Tensor):
        suffix = self.config.world_pilot.recap_positive_suffix
        tokens, masks = [], []
        for prompt, sample_state in zip(prompts, state, strict=True):
            result = self._tokenize_transform(
                {"prompt": f"{prompt}{suffix}", "state": sample_state}
            )
            tokens.append(result["tokenized_prompt"])
            masks.append(result["tokenized_prompt_mask"])
        return (
            torch.as_tensor(np.stack(tokens), device=state.device),
            torch.as_tensor(np.stack(masks), device=state.device),
        )

    def set_world_pilot_action_stats(
        self,
        mean: Any,
        std: Any,
        *,
        q01: Any | None = None,
        q99: Any | None = None,
        use_quantiles: bool = False,
    ) -> None:
        """Set the OpenPI action normalization used by the anticipated prior.

        Pi0.5 uses quantile normalization by default, while Pi0 uses z-score
        normalization.  The World Pilot condition is not part of the generic
        OpenPI observation tree, so it must apply the same transform here
        explicitly rather than relying on the dataset ``Normalize`` transform.
        """

        mean_tensor = torch.as_tensor(mean, dtype=torch.float32).flatten()
        std_tensor = torch.as_tensor(std, dtype=torch.float32).flatten()
        if mean_tensor.numel() < self.config.world_pilot.action_dim:
            raise ValueError("OpenPI action mean must contain seven dimensions")
        if std_tensor.numel() < self.config.world_pilot.action_dim:
            raise ValueError("OpenPI action std must contain seven dimensions")
        mean_tensor = mean_tensor[: self.config.world_pilot.action_dim]
        std_tensor = std_tensor[: self.config.world_pilot.action_dim]
        if (
            not torch.isfinite(mean_tensor).all()
            or not torch.isfinite(std_tensor).all()
        ):
            raise ValueError("OpenPI action normalization contains non-finite values")
        if torch.any(std_tensor <= 0):
            raise ValueError("OpenPI action normalization std must be positive")
        q01_tensor = torch.zeros_like(mean_tensor)
        q99_tensor = torch.ones_like(mean_tensor)
        if use_quantiles:
            if q01 is None or q99 is None:
                raise ValueError(
                    "Quantile OpenPI action normalization requires q01 and q99"
                )
            q01_tensor = torch.as_tensor(q01, dtype=torch.float32).flatten()
            q99_tensor = torch.as_tensor(q99, dtype=torch.float32).flatten()
            if q01_tensor.numel() < self.config.world_pilot.action_dim:
                raise ValueError("OpenPI action q01 must contain seven dimensions")
            if q99_tensor.numel() < self.config.world_pilot.action_dim:
                raise ValueError("OpenPI action q99 must contain seven dimensions")
            q01_tensor = q01_tensor[: self.config.world_pilot.action_dim]
            q99_tensor = q99_tensor[: self.config.world_pilot.action_dim]
            if (
                not torch.isfinite(q01_tensor).all()
                or not torch.isfinite(q99_tensor).all()
            ):
                raise ValueError("OpenPI action quantile normalization is non-finite")
            if torch.any(q99_tensor <= q01_tensor):
                raise ValueError("OpenPI action q99 must be greater than q01")
        self.world_pilot_action_prior_mean.copy_(mean_tensor)
        self.world_pilot_action_prior_std.copy_(std_tensor)
        self.world_pilot_action_prior_q01.copy_(q01_tensor)
        self.world_pilot_action_prior_q99.copy_(q99_tensor)
        self._world_pilot_action_use_quantiles = bool(use_quantiles)
        self._world_pilot_action_stats_set = True

    @property
    def _world_pilot_use_latent(self) -> bool:
        return bool(self.config.world_pilot.use_latent_steering)

    @property
    def _world_pilot_use_action(self) -> bool:
        return bool(self.config.world_pilot.use_action_steering)

    @property
    def _world_pilot_use_value(self) -> bool:
        return bool(self.config.world_pilot.use_value_steering)

    def _condition_keep_masks(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample the configured condition dropout masks for one training batch."""

        pilot = self.config.world_pilot
        keep = torch.ones(batch_size, device=device, dtype=torch.bool)
        if self.training and pilot.condition_dropout_mode != "none":
            keep = torch.rand(batch_size, device=device) >= float(
                pilot.condition_dropout_prob
            )
        latent_keep = keep.clone()
        action_keep = keep.clone()
        if self.training and pilot.condition_dropout_mode == "latent":
            latent_keep = keep
            action_keep = torch.ones_like(keep)
        elif self.training and pilot.condition_dropout_mode == "action":
            latent_keep = torch.ones_like(keep)
            action_keep = keep
        return latent_keep, action_keep

    def _prepare_future_latent(
        self,
        future_latent: torch.Tensor | None,
        *,
        keep: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not self._world_pilot_use_latent:
            if future_latent is not None:
                raise ValueError("Future latent was supplied to an action-only arm")
            return None
        if future_latent is None:
            raise ValueError("Latent-steering arm requires world_pilot_future_latent")
        future_latent = torch.as_tensor(future_latent)
        if keep is not None:
            future_latent = future_latent * keep[:, None, None, None, None]
        return future_latent

    def _prepare_action_prior(
        self,
        action_prior: torch.Tensor | None,
        *,
        keep: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if not self._world_pilot_use_action:
            if action_prior is not None:
                raise ValueError("Action prior was supplied to a latent-only arm")
            return None
        if action_prior is None:
            raise ValueError("Action-steering arm requires world_pilot_action_prior")
        action_prior = torch.as_tensor(action_prior)
        config = self.config.world_pilot
        if action_prior.ndim != 3:
            raise ValueError(
                "world_pilot_action_prior must have shape [batch,horizon,dim], "
                f"got {tuple(action_prior.shape)}"
            )
        if action_prior.shape[-1] != config.action_dim:
            raise ValueError(
                "world_pilot_action_prior has unexpected action dimension: "
                f"{action_prior.shape[-1]} != {config.action_dim}"
            )
        # Always pass through the adapter, even when the horizons already
        # match, so a direct signed Cosmos trajectory cannot bypass the
        # gripper conversion at the model boundary.
        action_prior = align_world_pilot_actions(
            action_prior,
            target_horizon=config.action_horizon,
            target_dim=config.action_dim,
            source_frequency_hz=config.cosmos_action_frequency_hz,
            target_frequency_hz=config.pi05_action_frequency_hz,
            gripper_alignment=config.gripper_alignment,
        )
        if not self._world_pilot_action_stats_set:
            raise RuntimeError(
                "World Pilot action normalization is unset; load OpenPI norm_stats "
                "before training or evaluation"
            )
        if self._world_pilot_action_use_quantiles:
            action_prior = normalize_world_pilot_action_prior(
                action_prior,
                mean=self.world_pilot_action_prior_mean,
                std=self.world_pilot_action_prior_std,
                q01=self.world_pilot_action_prior_q01,
                q99=self.world_pilot_action_prior_q99,
                use_quantiles=True,
            )
        else:
            action_prior = normalize_world_pilot_action_prior(
                action_prior,
                mean=self.world_pilot_action_prior_mean,
                std=self.world_pilot_action_prior_std,
                use_quantiles=False,
            )
        if keep is not None:
            # The null token is selected in embed_suffix; zeroing here only
            # keeps this tensor detached from a dropped condition in callers
            # that inspect the forward inputs.
            action_prior = action_prior * keep[:, None, None]
        return action_prior

    def embed_prefix(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        *,
        world_pilot_future_latent: torch.Tensor | None = None,
        world_pilot_value: torch.Tensor | None = None,
        world_pilot_latent_keep: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed native prefix and apply one latent residual before block 0."""

        prefix_embs, prefix_pad_masks, prefix_att_masks = super().embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        if not self._world_pilot_use_latent:
            if world_pilot_future_latent is not None:
                raise ValueError("Latent fields are disabled for this World Pilot arm")
            if world_pilot_value is not None:
                raise ValueError("Value fields are disabled for this World Pilot arm")
            return prefix_embs, prefix_pad_masks, prefix_att_masks
        latent = self._prepare_future_latent(
            world_pilot_future_latent,
            keep=world_pilot_latent_keep,
        )
        assert latent is not None
        latent_tokens = self.world_pilot_dynamics_encoder(latent)
        if self._world_pilot_use_value:
            if world_pilot_value is None:
                raise ValueError("Value-steering arm requires world_pilot_value")
            value_token = self.world_pilot_e3_plus_value_encoder(world_pilot_value)
            if world_pilot_latent_keep is not None:
                value_token = value_token * world_pilot_latent_keep[:, None, None]
            latent_tokens = torch.cat([latent_tokens, value_token], dim=1)
        elif world_pilot_value is not None:
            raise ValueError("Value field was supplied to a no-value arm")
        latent_tokens = latent_tokens.to(
            device=prefix_embs.device, dtype=prefix_embs.dtype
        )
        # New adapter modules are loaded in bf16 by the factory.  The residual
        # is masked on invalid image/language positions but keeps the native
        # prefix length and all OpenPI position conventions.
        try:
            adapter_dtype = next(
                self.world_pilot_latent_cross_attention.parameters()
            ).dtype
        except StopIteration:
            # With FSDP ``use_orig_params=False``, the child module's
            # parameters are deregistered outside the unsharded forward
            # context.  The factory records the adapter dtype before FSDP
            # wrapping so this path remains valid during the first forward.
            adapter_dtype = getattr(
                self.world_pilot_latent_cross_attention,
                "_fsdp_fallback_dtype",
                prefix_embs.dtype,
            )
        prefix = self.world_pilot_latent_cross_attention(
            prefix_embs.to(dtype=adapter_dtype),
            latent_tokens.to(dtype=adapter_dtype),
            residual_keep=world_pilot_latent_keep,
        ).to(dtype=prefix_embs.dtype)
        prefix = prefix * prefix_pad_masks[:, :, None].to(dtype=prefix.dtype)
        return prefix, prefix_pad_masks, prefix_att_masks

    def embed_suffix(
        self,
        state,
        noisy_actions,
        timestep,
        *,
        world_pilot_action_prior: torch.Tensor | None = None,
        world_pilot_action_keep: torch.Tensor | None = None,
    ):
        """Embed native action tokens, optionally prepending one prior token."""

        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = (
            super().embed_suffix(state, noisy_actions, timestep)
        )
        if not self._world_pilot_use_action:
            if world_pilot_action_prior is not None:
                raise ValueError("Action-prior fields are disabled for this arm")
            return suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond

        batch_size = suffix_embs.shape[0]
        prior = self._prepare_action_prior(
            world_pilot_action_prior,
            keep=world_pilot_action_keep,
        )
        if prior is None:
            raise AssertionError("Action-prior preparation unexpectedly returned None")
        if world_pilot_action_keep is not None:
            keep = world_pilot_action_keep.to(device=suffix_embs.device)
            encoded = self.world_pilot_action_encoder(prior)
            null = self.world_pilot_null_action_prior.to(
                device=encoded.device, dtype=encoded.dtype
            ).expand(batch_size, -1, -1)
            encoded = torch.where(keep[:, None, None], encoded, null)
        else:
            encoded = self.world_pilot_action_encoder(prior)
        encoded = encoded + self.world_pilot_action_type_embedding.to(
            device=encoded.device, dtype=encoded.dtype
        )
        encoded = encoded.to(device=suffix_embs.device, dtype=suffix_embs.dtype)
        prior_pad = torch.ones(
            batch_size, 1, dtype=torch.bool, device=suffix_pad_masks.device
        )
        # The prior starts its own attention block; the first noisy action
        # starts a second block and can read the prior, while the prior cannot
        # read any noisy action token.
        prior_att = torch.ones(
            batch_size, 1, dtype=suffix_att_masks.dtype, device=suffix_att_masks.device
        )
        suffix_att_masks = suffix_att_masks.to(dtype=prior_att.dtype)
        suffix_att_masks = torch.cat(
            [
                prior_att,
                torch.ones_like(suffix_att_masks[:, :1]),
                suffix_att_masks[:, 1:],
            ],
            dim=1,
        )
        return (
            torch.cat([encoded, suffix_embs], dim=1),
            torch.cat([prior_pad, suffix_pad_masks], dim=1),
            suffix_att_masks,
            adarms_cond,
        )

    def _compute_flow_loss(
        self,
        observation: _model.Observation,
        actions: torch.Tensor,
        *,
        future_latent: torch.Tensor | None,
        action_prior: torch.Tensor | None,
        value: torch.Tensor | None = None,
        prompt_tokens: torch.Tensor | None = None,
        prompt_masks: torch.Tensor | None = None,
    ) -> torch.Tensor:
        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation, train=True)
        )
        device = actions.device
        images = [image.to(device) for image in images]
        img_masks = [mask.to(device) for mask in img_masks]
        state = state.to(device)
        actions = actions.to(device=device, dtype=torch.float32)
        if prompt_tokens is not None:
            lang_tokens, lang_masks = prompt_tokens, prompt_masks
        time = self.sample_time(actions.shape[0], device)
        noise = self.sample_noise(actions.shape, device)
        x_t = time[:, None, None] * noise + (1.0 - time[:, None, None]) * actions
        u_t = noise - actions
        latent_keep, action_keep = self._condition_keep_masks(actions.shape[0], device)
        future_latent = self._prepare_future_latent(future_latent, keep=latent_keep)
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images,
            img_masks,
            lang_tokens.to(device),
            lang_masks.to(device),
            world_pilot_future_latent=future_latent,
            world_pilot_value=value,
            world_pilot_latent_keep=latent_keep,
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = (
            self.embed_suffix(
                state,
                x_t,
                time,
                world_pilot_action_prior=action_prior,
                world_pilot_action_keep=action_keep,
            )
        )
        backbone_dtype = self.paligemma_with_expert.paligemma.language_model.layers[
            0
        ].self_attn.q_proj.weight.dtype
        prefix_embs = prefix_embs.to(dtype=backbone_dtype)
        suffix_embs = suffix_embs.to(dtype=backbone_dtype)
        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        if self._world_pilot_use_action:
            # Keep the original action positions and give the prior its own
            # position immediately before them.  Without this adjustment the
            # extra prior would shift every action position by one.  Shifting
            # the complete suffix back by one preserves the native action
            # positions and leaves the prior at the immediately preceding
            # position instead of sharing the first action's rotary position.
            suffix_start = prefix_pad_masks.shape[1]
            position_ids[:, suffix_start:] -= 1
        masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        def forward_func(prefix, suffix, masks, positions, adarms):
            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=masks,
                position_ids=positions,
                past_key_values=None,
                inputs_embeds=[prefix, suffix],
                use_cache=False,
                adarms_cond=[None, adarms],
            )
            return suffix_out

        suffix_out = self._apply_checkpoint(
            forward_func,
            prefix_embs,
            suffix_embs,
            masks_4d,
            position_ids,
            adarms_cond,
        )
        suffix_out = suffix_out[:, -self.config.action_horizon :].to(torch.float32)
        velocity = self._apply_checkpoint(self.action_out_proj, suffix_out)
        return F.mse_loss(u_t, velocity, reduction="none")

    def sft_forward(self, data, use_action_chunk_loss: bool = False, **kwargs):
        """Run native Pi0.5 flow matching with the selected World Pilot paths."""
        observation = data["observation"] if isinstance(data, dict) else data[0]
        actions = data["actions"] if isinstance(data, dict) else data[1]
        device = next(self.parameters()).device
        register_pytree_dataclasses(observation)
        observation = tree_map(
            lambda value: (
                torch.as_tensor(value, device=device).contiguous().clone()
                if value is not None
                else value
            ),
            observation,
        )
        actions = torch.as_tensor(actions, device=device, dtype=torch.float32)
        future_latent = data.get("world_pilot_future_latent")
        action_prior = data.get("world_pilot_action_prior")
        value = data.get("world_pilot_value")
        if self._world_pilot_use_latent and future_latent is None:
            raise ValueError("SFT batch is missing world_pilot_future_latent")
        if self._world_pilot_use_action and action_prior is None:
            raise ValueError("SFT batch is missing world_pilot_action_prior")
        if self._world_pilot_use_value and value is None:
            raise ValueError("SFT batch is missing world_pilot_value")
        if not self._world_pilot_use_latent and future_latent is not None:
            raise ValueError(
                "Latent field is present in an action-only World Pilot arm"
            )
        if not self._world_pilot_use_action and action_prior is not None:
            raise ValueError("Action-prior field is present in a latent-only arm")
        if future_latent is not None:
            future_latent = torch.as_tensor(future_latent, device=device)
        if action_prior is not None:
            action_prior = torch.as_tensor(action_prior, device=device)
        if value is not None:
            value = torch.as_tensor(value, device=device)
        prompt_tokens = prompt_masks = None
        metrics = {}
        if self.config.world_pilot.use_recap_cfg:
            advantage = torch.as_tensor(data["advantage"], device=device).bool()
            prompts = data["prompt"]
            if isinstance(prompts, str):
                prompts = [prompts] * actions.shape[0]
            positive_tokens, positive_masks = self._positive_prompts(
                prompts, observation.state
            )
            routing = compute_cfg_routing_masks(
                advantage,
                unconditional_prob=self.config.world_pilot.recap_unconditional_prob,
            )
            conditional = routing["conditional_mask"]
            prompt_tokens = torch.where(
                conditional[:, None], positive_tokens, observation.tokenized_prompt
            )
            prompt_masks = torch.where(
                conditional[:, None],
                positive_masks,
                observation.tokenized_prompt_mask,
            )
            metrics["recap_positive_count"] = float(advantage.sum().item())
        loss = self._compute_flow_loss(
            observation,
            actions,
            future_latent=future_latent,
            action_prior=action_prior,
            value=value,
            prompt_tokens=prompt_tokens,
            prompt_masks=prompt_masks,
        )
        if use_action_chunk_loss:
            loss = loss[:, : self.config.action_chunk, : self.config.action_env_dim]
        scalar_loss = loss.mean()
        metrics["loss"] = float(scalar_loss.detach().item())
        return scalar_loss, metrics

    def _build_prefix_cache(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        *,
        world_pilot_future_latent: torch.Tensor | None = None,
        world_pilot_value: torch.Tensor | None = None,
    ):
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            world_pilot_future_latent=world_pilot_future_latent,
            world_pilot_value=world_pilot_value,
        )
        masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        positions = torch.cumsum(prefix_pad_masks, dim=1) - 1
        masks_4d = self._prepare_attention_masks_4d(masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        (prefix_output, _), past_key_values = self.paligemma_with_expert.forward(
            attention_mask=masks_4d,
            position_ids=positions,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        return prefix_output, prefix_pad_masks, past_key_values

    def get_suffix_out(
        self,
        state,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Run one action-expert step with the active prior token."""

        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = (
            self.embed_suffix(
                state,
                x_t,
                timestep,
                world_pilot_action_prior=self._active_world_pilot_action_prior,
            )
        )
        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            batch_size, suffix_len, prefix_len
        )
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)
        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
        if self._world_pilot_use_action:
            # The first suffix token is the prior.  Keep the 50/10 noisy
            # action positions identical to native OpenPI and reserve the
            # immediately preceding position for the prior token.  The
            # complete suffix is shifted back so the extra prefix token does
            # not move the native action rotary positions.
            position_ids -= 1
        masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = (
            "eager"
        )
        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )
        suffix_out = outputs_embeds[1][:, -self.config.action_horizon :]
        return suffix_out.to(dtype=torch.float32)

    @torch.no_grad()
    def sample_actions(
        self,
        observation: _model.Observation,
        noise=None,
        mode: str = "train",
        compute_values: bool = True,
        *,
        world_pilot_future_latent: torch.Tensor | None = None,
        world_pilot_action_prior: torch.Tensor | None = None,
        world_pilot_value: torch.Tensor | None = None,
        recap_prompts: Sequence[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample actions with optional paired World Pilot conditions."""

        if not requires_world_pilot_sampling(self.config.world_pilot):
            return super().sample_actions(
                observation,
                noise=noise,
                mode=mode,
                compute_values=compute_values,
            )
        if self._world_pilot_use_latent and world_pilot_future_latent is None:
            raise ValueError("Latent-steering rollout requires future latent")
        if self._world_pilot_use_action and world_pilot_action_prior is None:
            raise ValueError("Action-steering rollout requires action prior")
        if self._world_pilot_use_value and world_pilot_value is None:
            raise ValueError("Value-steering rollout requires value")
        device = observation.state.device
        if world_pilot_future_latent is not None:
            world_pilot_future_latent = world_pilot_future_latent.to(device=device)
        if world_pilot_action_prior is not None:
            world_pilot_action_prior = world_pilot_action_prior.to(device=device)
        if world_pilot_value is not None:
            world_pilot_value = world_pilot_value.to(device=device)
        images, img_masks, lang_tokens, lang_masks, state = (
            self._preprocess_observation(observation, train=False)
        )
        images = [image.to(device) for image in images]
        img_masks = [mask.to(device) for mask in img_masks]
        prefix = self._build_prefix_cache(
            images,
            img_masks,
            lang_tokens.to(device),
            lang_masks.to(device),
            world_pilot_future_latent=world_pilot_future_latent,
            world_pilot_value=world_pilot_value,
        )
        positive_prefix = None
        if self.config.world_pilot.use_recap_cfg:
            if recap_prompts is None:
                raise ValueError("RECAP evaluation requires task prompts")
            positive_tokens, positive_masks = self._positive_prompts(
                recap_prompts, state
            )
            positive_prefix = self._build_prefix_cache(
                images,
                img_masks,
                positive_tokens,
                positive_masks,
                world_pilot_future_latent=world_pilot_future_latent,
                world_pilot_value=world_pilot_value,
            )
        self._active_world_pilot_action_prior = world_pilot_action_prior
        try:
            if positive_prefix is not None:
                batch_size = state.shape[0]
                if noise is None:
                    noise = self.sample_noise(
                        (
                            batch_size,
                            self.config.action_horizon,
                            self.config.action_dim,
                        ),
                        device,
                    )
                x_t = noise
                chains = [x_t]
                dt = torch.tensor(-1.0 / self.config.num_steps, device=device)
                time = torch.tensor(1.0, device=device)
                while time >= -dt / 2:
                    expanded_time = time.expand(batch_size)
                    base_velocity, _ = self.get_velocity(
                        state, x_t, expanded_time, prefix[1], prefix[2]
                    )
                    positive_velocity, _ = self.get_velocity(
                        state,
                        x_t,
                        expanded_time,
                        positive_prefix[1],
                        positive_prefix[2],
                    )
                    x_t = x_t + dt * apply_cfg_velocity(
                        base_velocity,
                        positive_velocity,
                        self.config.world_pilot.recap_guidance_scale,
                    )
                    chains.append(x_t)
                    time += dt
                return {
                    "actions": x_t,
                    "chains": torch.stack(chains, dim=1),
                    "denoise_inds": torch.full(
                        (batch_size, self.config.num_steps),
                        -1,
                        dtype=torch.long,
                        device=device,
                    ),
                    "prev_logprobs": torch.zeros(
                        batch_size,
                        self.config.action_chunk,
                        self.config.action_env_dim,
                        device=device,
                    ),
                    "prev_values": torch.zeros(batch_size, 1, device=device),
                }
            return super()._sample_actions_with_prefix_cache(
                state,
                *prefix,
                noise=noise,
                mode=mode,
                compute_values=compute_values,
            )
        finally:
            self._active_world_pilot_action_prior = None

    def predict_action_batch(
        self,
        env_obs,
        mode: Literal["train", "eval"] = "train",
        compute_values=True,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Convert rollout observations and run native OpenPI inference."""

        to_process_obs = self.obs_processor(env_obs)
        processed_obs = self.input_transform(to_process_obs, transpose=False)
        processed_obs = self.precision_processor(processed_obs)
        observation = _model.Observation.from_dict(processed_obs)
        device = observation.state.device
        latent = env_obs.get("world_pilot_future_latent")
        action_prior = env_obs.get("world_pilot_action_prior")
        value = env_obs.get("world_pilot_value")
        if self._world_pilot_use_latent and latent is None:
            raise ValueError("Rollout observation is missing world_pilot_future_latent")
        if self._world_pilot_use_action and action_prior is None:
            raise ValueError("Rollout observation is missing world_pilot_action_prior")
        if self._world_pilot_use_value and value is None:
            raise ValueError("Rollout observation is missing world_pilot_value")
        latent = torch.as_tensor(latent, device=device) if latent is not None else None
        action_prior = (
            torch.as_tensor(action_prior, device=device)
            if action_prior is not None
            else None
        )
        value = torch.as_tensor(value, device=device) if value is not None else None
        outputs = self.sample_actions(
            observation,
            mode=mode,
            compute_values=compute_values,
            world_pilot_future_latent=latent,
            world_pilot_action_prior=action_prior,
            world_pilot_value=value,
            recap_prompts=(
                list(env_obs["task_descriptions"])
                if self.config.world_pilot.use_recap_cfg
                else None
            ),
        )
        actions = self.output_transform(
            {"actions": outputs["actions"], "state": observation.state}
        )["actions"]
        forward_inputs = {
            "chains": outputs.get("chains"),
            "denoise_inds": outputs.get("denoise_inds"),
            "tokenized_prompt": processed_obs["tokenized_prompt"],
            "tokenized_prompt_mask": processed_obs["tokenized_prompt_mask"],
            "action": actions.reshape(actions.shape[0], -1).contiguous(),
            "model_action": outputs["actions"].reshape(outputs["actions"].shape[0], -1),
        }
        if latent is not None:
            forward_inputs["world_pilot_future_latent"] = latent
        if action_prior is not None:
            forward_inputs["world_pilot_action_prior"] = action_prior
        if value is not None:
            forward_inputs["world_pilot_value"] = value
        forward_inputs.update(
            {key: value for key, value in to_process_obs.items() if key != "prompt"}
        )
        return actions, {
            "prev_logprobs": outputs.get("prev_logprobs"),
            "prev_values": outputs.get("prev_values"),
            "forward_inputs": forward_inputs,
        }


__all__ = [
    "OpenPi0ForWorldPilotActionPrediction",
    "WorldPilotOpenPi0Config",
]
