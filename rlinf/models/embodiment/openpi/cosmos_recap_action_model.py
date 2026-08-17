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

"""Native OpenPI extension for the StarVLA Cosmos/RECAP experiment.

The class in this module deliberately subclasses RLinf's native
``OpenPi0ForRLActionPrediction``.  The default path remains the unmodified
OpenPI flow-matching implementation; the subclass only adds the optional
Cosmos prefix and the positive-advantage prompt route used by StarVLA's new
RECAP experiment.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
from torch.utils._pytree import tree_map

from rlinf.models.embodiment.openpi.cosmos_conditioning import (
    CosmosFutureVisualValueProjector,
)
from rlinf.models.embodiment.openpi.openpi_action_model import (
    OpenPi0Config,
    OpenPi0ForRLActionPrediction,
)
from rlinf.utils.pytree import register_pytree_dataclasses


@dataclass(frozen=True)
class CosmosRecapConfig:
    """Configuration for one native OpenPI Cosmos/RECAP arm.

    ``enabled`` selects the subclass in the model factory.  The two feature
    switches are independent so the four planned arms can use the same model
    class and differ only in data/conditioning:

    ``baseline`` = both false, ``cosmos_only`` = Cosmos true, ``recap_only``
    = RECAP true, and ``cosmos_recap`` = both true.
    """

    enabled: bool = False
    use_cosmos_tokens: bool = False
    use_recap_cfg: bool = False
    latent_channels: int = 16
    latent_resolution: int = 28
    visual_indices: tuple[int, ...] = (1, 2)
    patch_size: int = 7
    hidden_dim: int = 512
    dropout_prob: float = 0.0
    unconditional_prob: float = 0.1
    guidance_scale: float = 1.5
    positive_suffix: str = "\nAdvantage: positive"

    def __post_init__(self) -> None:
        if self.use_cosmos_tokens and not self.enabled:
            raise ValueError("use_cosmos_tokens requires cosmos_recap.enabled=true")
        if self.use_recap_cfg and not self.enabled:
            raise ValueError("use_recap_cfg requires cosmos_recap.enabled=true")
        if len(tuple(self.visual_indices)) != 2:
            raise ValueError("Cosmos LIBERO conditioning requires two visual indices")
        if not 0.0 <= float(self.dropout_prob) <= 1.0:
            raise ValueError("Cosmos dropout_prob must be in [0, 1]")
        if not 0.0 <= float(self.unconditional_prob) <= 1.0:
            raise ValueError("RECAP unconditional_prob must be in [0, 1]")
        if not self.positive_suffix:
            raise ValueError("RECAP positive_suffix must not be empty")

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any] | None) -> "CosmosRecapConfig":
        """Build a validated config from an OmegaConf/Python mapping."""

        if value is None:
            return cls()
        known = {field.name for field in cls.__dataclass_fields__.values()}
        kwargs = {key: value[key] for key in value if key in known}
        if "visual_indices" in kwargs:
            kwargs["visual_indices"] = tuple(kwargs["visual_indices"])
        return cls(**kwargs)


@dataclass(frozen=True)
class CosmosRecapOpenPi0Config(OpenPi0Config):
    """OpenPI config carrying the optional native Cosmos/RECAP settings."""

    cosmos_recap: CosmosRecapConfig = field(default_factory=CosmosRecapConfig)


def compute_cfg_routing_masks(
    advantage: torch.Tensor,
    *,
    unconditional_prob: float,
    random_values: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Route positive RECAP frames to the conditional prompt branch.

    This matches StarVLA's new RECAP rule: positive frames are conditional
    with probability ``1 - unconditional_prob`` (using an inclusive ``>=``
    boundary); failures always use the base prompt.  No negative suffix is
    introduced by this experiment.
    """

    positive_mask = advantage.to(dtype=torch.bool)
    if positive_mask.ndim != 1:
        positive_mask = positive_mask.reshape(-1)
    if random_values is None:
        random_values = torch.rand_like(positive_mask, dtype=torch.float32)
    else:
        random_values = random_values.to(device=positive_mask.device)
    if random_values.shape != positive_mask.shape:
        raise ValueError(
            "random_values must have the same shape as advantage: "
            f"{tuple(random_values.shape)} != {tuple(positive_mask.shape)}"
        )
    conditional_mask = positive_mask & (
        random_values >= float(unconditional_prob)
    )
    return {
        "positive_mask": positive_mask,
        "negative_mask": ~positive_mask,
        "conditional_mask": conditional_mask,
        "positive_conditional_mask": conditional_mask,
        "positive_unconditional_mask": positive_mask & ~conditional_mask,
        "negative_conditional_mask": torch.zeros_like(positive_mask),
        "negative_unconditional_mask": ~positive_mask,
    }


def apply_cfg_velocity(
    velocity_base: torch.Tensor,
    velocity_positive: torch.Tensor,
    guidance_scale: float,
) -> torch.Tensor:
    """Apply StarVLA's base/positive classifier-free guidance equation."""

    if velocity_base.shape != velocity_positive.shape:
        raise ValueError(
            "CFG branches must have matching velocity shapes: "
            f"{tuple(velocity_base.shape)} != {tuple(velocity_positive.shape)}"
        )
    return (1.0 - float(guidance_scale)) * velocity_base + float(
        guidance_scale
    ) * velocity_positive


class OpenPi0ForCosmosRecapActionPrediction(OpenPi0ForRLActionPrediction):
    """Native OpenPI Pi0.5 with optional Cosmos prefix and positive RECAP CFG."""

    config: CosmosRecapOpenPi0Config

    def __init__(self, config: CosmosRecapOpenPi0Config):
        super().__init__(config)
        self.cosmos_prefix_projector: CosmosFutureVisualValueProjector | None = None
        if config.cosmos_recap.use_cosmos_tokens:
            output_dim = int(
                self.paligemma_with_expert.paligemma.language_model.config.hidden_size
            )
            self.cosmos_prefix_projector = CosmosFutureVisualValueProjector(
                latent_channels=config.cosmos_recap.latent_channels,
                latent_resolution=config.cosmos_recap.latent_resolution,
                patch_size=config.cosmos_recap.patch_size,
                hidden_dim=config.cosmos_recap.hidden_dim,
                output_dim=output_dim,
                visual_indices=config.cosmos_recap.visual_indices,
            )
            # Native OpenPI's Pi0.5 checkpoint is loaded in bfloat16 before
            # FSDP wraps the module.  Keep the newly-created projector in the
            # same dtype; otherwise the root FSDP handle rejects the mixed
            # bfloat16/float32 parameter set before training starts.
            # ``PI0Pytorch`` is constructed in fp32 and only selected
            # backbone parameters are converted to bf16 after the checkpoint
            # is loaded (see the OpenPI model factory).  Use the eventual
            # checkpoint dtype here rather than the constructor-time dtype.
            self.cosmos_prefix_projector.to(dtype=torch.bfloat16)
            for name, module in self.cosmos_prefix_projector.named_modules():
                path = f"cosmos_prefix_projector.{name}".rstrip(".")
                setattr(module, "_fsdp_wrap_name", path.rsplit(".", 1)[-1])

    @property
    def _cosmos_enabled(self) -> bool:
        return bool(self.config.cosmos_recap.use_cosmos_tokens)

    @property
    def _recap_enabled(self) -> bool:
        return bool(self.config.cosmos_recap.use_recap_cfg)

    def setup_wrappers(
        self,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
    ):
        super().setup_wrappers(transforms, output_transforms)
        self._tokenize_transform = next(
            (
                transform
                for transform in self._input_transform.transforms
                if type(transform).__name__ == "TokenizePrompt"
            ),
            None,
        )
        if self._recap_enabled and self._tokenize_transform is None:
            raise ValueError("RECAP requires an OpenPI TokenizePrompt transform")

    def _tokenize_positive_prompts(
        self,
        prompts: Sequence[str],
        state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._tokenize_transform is None:
            raise RuntimeError("setup_wrappers must run before RECAP tokenization")
        tokens = []
        masks = []
        state_values = (
            [state[index] for index in range(len(prompts))]
            if torch.is_tensor(state)
            else [None] * len(prompts)
        )
        for prompt, sample_state in zip(prompts, state_values, strict=True):
            result = self._tokenize_transform(
                {
                    "prompt": f"{prompt}{self.config.cosmos_recap.positive_suffix}",
                    **(
                        {"state": sample_state}
                        if self._tokenize_transform.discrete_state_input
                        else {}
                    ),
                }
            )
            tokens.append(np.asarray(result["tokenized_prompt"]))
            masks.append(np.asarray(result["tokenized_prompt_mask"]))
        device = state.device if torch.is_tensor(state) else next(self.parameters()).device
        return (
            torch.as_tensor(np.stack(tokens), device=device),
            torch.as_tensor(np.stack(masks), device=device),
        )

    def embed_prefix(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        *,
        cosmos_future_latent: torch.Tensor | None = None,
        cosmos_value: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build native OpenPI prefix and append detached Cosmos tokens."""

        prefix_embs, prefix_pad_masks, prefix_att_masks = super().embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        if cosmos_future_latent is None and cosmos_value is None:
            if self._cosmos_enabled:
                raise ValueError(
                    "This Cosmos arm requires future latent and value fields."
                )
            return prefix_embs, prefix_pad_masks, prefix_att_masks
        if cosmos_future_latent is None or cosmos_value is None:
            raise ValueError(
                "Cosmos conditioning requires both future latent and value fields."
            )
        if not self._cosmos_enabled or self.cosmos_prefix_projector is None:
            raise RuntimeError(
                "Cosmos fields were supplied to an arm with Cosmos tokens disabled."
            )

        future_latent = cosmos_future_latent
        value = cosmos_value
        if self.training and self.config.cosmos_recap.dropout_prob > 0.0:
            keep = torch.rand(
                future_latent.shape[0], device=future_latent.device
            ) >= float(self.config.cosmos_recap.dropout_prob)
            future_latent = future_latent * keep[:, None, None, None, None]
            value = value * keep
        visual_tokens, value_token = self.cosmos_prefix_projector(
            future_latent, value
        )
        privileged = torch.cat([visual_tokens, value_token], dim=1).to(
            device=prefix_embs.device, dtype=prefix_embs.dtype
        )
        batch_size, token_count = privileged.shape[:2]
        privileged_pad = torch.ones(
            batch_size,
            token_count,
            dtype=torch.bool,
            device=prefix_pad_masks.device,
        )
        privileged_att = torch.zeros_like(privileged_pad)
        return (
            torch.cat([prefix_embs, privileged], dim=1),
            torch.cat([prefix_pad_masks, privileged_pad], dim=1),
            torch.cat([prefix_att_masks, privileged_att], dim=1),
        )

    def _compute_flow_loss(
        self,
        observation: _model.Observation,
        actions: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_masks: torch.Tensor,
        *,
        cosmos_future_latent: torch.Tensor | None,
        cosmos_value: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute OpenPI flow matching loss and detached per-sample loss."""

        images, img_masks, _, _, state = self._preprocess_observation(
            observation, train=True
        )
        device = actions.device
        images = [image.to(device) for image in images]
        img_masks = [mask.to(device) for mask in img_masks]
        state = state.to(device)
        actions = actions.to(device=device, dtype=torch.float32)
        time = self.sample_time(actions.shape[0], device)
        noise = self.sample_noise(actions.shape, device)
        x_t = time[:, None, None] * noise + (1.0 - time[:, None, None]) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images,
            img_masks,
            lang_tokens.to(device),
            lang_masks.to(device),
            cosmos_future_latent=cosmos_future_latent,
            cosmos_value=cosmos_value,
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(
            state, x_t, time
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
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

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
            att_2d_masks_4d,
            position_ids,
            adarms_cond,
        )
        suffix_out = suffix_out[:, -self.config.action_horizon :].to(torch.float32)
        velocity = self._apply_checkpoint(self.action_out_proj, suffix_out)
        per_element_loss = F.mse_loss(u_t, velocity, reduction="none")
        per_element_loss = per_element_loss[
            :, : self.config.action_chunk, : self.config.action_env_dim
        ]
        return per_element_loss.mean(), per_element_loss.detach().mean(dim=(-1, -2))

    def sft_forward(self, data, use_action_chunk_loss: bool = False, **kwargs):
        """Run native OpenPI SFT, adding only the selected arm's conditioning."""

        if not self._cosmos_enabled and not self._recap_enabled:
            return super().sft_forward(
                data, use_action_chunk_loss=use_action_chunk_loss, **kwargs
            )
        if hasattr(self, "gradient_checkpointing_disable"):
            self.gradient_checkpointing_disable()
        observation = data["observation"]
        actions = data["actions"]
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

        advantage = data.get("advantage")
        if self._recap_enabled and advantage is None:
            raise ValueError("RECAP SFT requires a boolean advantage field")
        if advantage is None:
            advantage = torch.zeros(actions.shape[0], dtype=torch.bool, device=device)
        advantage = torch.as_tensor(advantage, device=device).to(dtype=torch.bool)

        cosmos_future_latent = data.get("cosmos_future_latent")
        cosmos_value = data.get("cosmos_value")
        if self._cosmos_enabled and (
            cosmos_future_latent is None or cosmos_value is None
        ):
            raise ValueError("Cosmos SFT requires future latent and value fields")
        if not self._cosmos_enabled and (
            cosmos_future_latent is not None or cosmos_value is not None
        ):
            raise ValueError("Cosmos fields must be omitted for this ablation")
        if cosmos_future_latent is not None:
            cosmos_future_latent = torch.as_tensor(
                cosmos_future_latent, device=device
            )
            cosmos_value = torch.as_tensor(
                cosmos_value, device=device, dtype=torch.float32
            )

        lang_tokens = observation.tokenized_prompt.to(device)
        lang_masks = observation.tokenized_prompt_mask.to(device)
        metrics: dict[str, Any] = {}
        if self._recap_enabled:
            prompts = data.get("prompt")
            if prompts is None:
                raise ValueError(
                    "RECAP SFT requires the original prompt in the dataloader batch"
                )
            if isinstance(prompts, str):
                prompts = [prompts] * actions.shape[0]
            positive_tokens, positive_masks = self._tokenize_positive_prompts(
                list(prompts), observation.state
            )
            routing = compute_cfg_routing_masks(
                advantage,
                unconditional_prob=self.config.cosmos_recap.unconditional_prob,
            )
            conditional = routing["conditional_mask"]
            lang_tokens = torch.where(
                conditional[:, None], positive_tokens, lang_tokens
            )
            lang_masks = torch.where(
                conditional[:, None], positive_masks, lang_masks
            )
            metrics.update(
                {
                    "positive_count": float(routing["positive_mask"].sum().item()),
                    "conditional_count": float(conditional.sum().item()),
                    "unconditional_count": float((~conditional).sum().item()),
                    "positive_conditional_count": float(
                        routing["positive_conditional_mask"].sum().item()
                    ),
                }
            )

        flow_loss, per_sample_loss = self._compute_flow_loss(
            observation,
            actions,
            lang_tokens,
            lang_masks,
            cosmos_future_latent=cosmos_future_latent,
            cosmos_value=cosmos_value,
        )
        # _compute_flow_loss returns a scalar for the optimized loss.  Keeping
        # the action-dimension restriction here matches native OpenPI's SFT
        # contract and StarVLA's 10 x 7 LIBERO loss.
        if use_action_chunk_loss:
            # The per-sample value is already reduced over all dimensions; the
            # shape restriction is therefore enforced by the configured model
            # action dimensions before this path is used.
            del per_sample_loss
        metrics["loss"] = float(flow_loss.detach().item())
        return flow_loss, metrics

    def _build_conditioned_prefix_cache(
        self,
        images,
        img_masks,
        lang_tokens,
        lang_masks,
        *,
        cosmos_future_latent,
        cosmos_value,
    ):
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            cosmos_future_latent=cosmos_future_latent,
            cosmos_value=cosmos_value,
        )
        masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        positions = torch.cumsum(prefix_pad_masks, dim=1) - 1
        masks_4d = self._prepare_attention_masks_4d(masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = (
            "eager"
        )
        (prefix_output, _), past_key_values = self.paligemma_with_expert.forward(
            attention_mask=masks_4d,
            position_ids=positions,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        return prefix_output, prefix_pad_masks, past_key_values

    @torch.no_grad()
    def sample_actions(
        self,
        observation: _model.Observation,
        noise=None,
        mode: str = "train",
        compute_values: bool = True,
        *,
        cosmos_future_latent: torch.Tensor | None = None,
        cosmos_value: torch.Tensor | None = None,
        recap_prompts: Sequence[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample actions with optional Cosmos conditioning and RECAP CFG."""

        if not self._recap_enabled:
            if not self._cosmos_enabled:
                return super().sample_actions(
                    observation,
                    noise=noise,
                    mode=mode,
                    compute_values=compute_values,
                )
            if cosmos_future_latent is None or cosmos_value is None:
                raise ValueError("Cosmos sampling requires latent and value fields")
            images, img_masks, lang_tokens, lang_masks, state = (
                self._preprocess_observation(observation, train=False)
            )
            device = state.device
            images = [image.to(device) for image in images]
            img_masks = [mask.to(device) for mask in img_masks]
            prefix = self._build_conditioned_prefix_cache(
                images,
                img_masks,
                lang_tokens,
                lang_masks,
                cosmos_future_latent=cosmos_future_latent.to(device),
                cosmos_value=cosmos_value.to(device),
            )
            return self._sample_actions_with_prefix_cache(
                state,
                *prefix,
                noise=noise,
                mode=mode,
                compute_values=compute_values,
            )

        if cosmos_future_latent is not None:
            cosmos_future_latent = cosmos_future_latent.to(next(self.parameters()).device)
            cosmos_value = cosmos_value.to(next(self.parameters()).device)
        elif self._cosmos_enabled:
            raise ValueError("Cosmos+RECAP sampling requires latent and value fields")

        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(
            observation, train=False
        )
        device = state.device
        images = [image.to(device) for image in images]
        img_masks = [mask.to(device) for mask in img_masks]
        prompts = recap_prompts
        if prompts is None:
            raise ValueError(
                "RECAP evaluation requires prompts attached by predict_action_batch"
            )
        positive_tokens, positive_masks = self._tokenize_positive_prompts(
            prompts, state
        )
        base_prefix = self._build_conditioned_prefix_cache(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            cosmos_future_latent=cosmos_future_latent,
            cosmos_value=cosmos_value,
        )
        positive_prefix = self._build_conditioned_prefix_cache(
            images,
            img_masks,
            positive_tokens,
            positive_masks,
            cosmos_future_latent=cosmos_future_latent,
            cosmos_value=cosmos_value,
        )
        batch_size = state.shape[0]
        if noise is None:
            noise = self.sample_noise(
                (batch_size, self.config.action_horizon, self.config.action_dim),
                device,
            )
        x_t = noise
        chains = [x_t]
        dt = torch.tensor(-1.0 / self.config.num_steps, device=device)
        time = torch.tensor(1.0, device=device)
        while time >= -dt / 2:
            expanded_time = time.expand(batch_size)
            velocity_base, _ = self.get_velocity(
                state,
                x_t,
                expanded_time,
                base_prefix[1],
                base_prefix[2],
            )
            velocity_positive, _ = self.get_velocity(
                state,
                x_t,
                expanded_time,
                positive_prefix[1],
                positive_prefix[2],
            )
            x_t = x_t + dt * apply_cfg_velocity(
                velocity_base,
                velocity_positive,
                self.config.cosmos_recap.guidance_scale,
            )
            chains.append(x_t)
            time = time + dt
        denoise_inds = torch.full(
            (batch_size, self.config.num_steps),
            -1,
            dtype=torch.long,
            device=device,
        )
        return {
            "actions": x_t,
            "chains": torch.stack(chains, dim=1),
            "denoise_inds": denoise_inds,
            "prev_logprobs": torch.zeros(
                batch_size,
                self.config.action_chunk,
                self.config.action_env_dim,
                device=device,
            ),
            "prev_values": torch.zeros(batch_size, 1, device=device),
        }

    def predict_action_batch(
        self,
        env_obs,
        mode: Literal["train", "eval"] = "train",
        compute_values=True,
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Predict environment actions while keeping Cosmos outside Observation."""

        to_process_obs = self.obs_processor(env_obs)
        processed_obs = self.input_transform(to_process_obs, transpose=False)
        processed_obs = self.precision_processor(processed_obs)
        observation = _model.Observation.from_dict(processed_obs)
        latent = env_obs.get("cosmos_future_latent") if self._cosmos_enabled else None
        value = env_obs.get("cosmos_value") if self._cosmos_enabled else None
        if self._cosmos_enabled and (latent is None or value is None):
            raise ValueError("Cosmos evaluation requires latent and value fields")
        if latent is not None:
            latent = torch.as_tensor(latent, device=observation.state.device)
            value = torch.as_tensor(
                value, device=observation.state.device, dtype=torch.float32
            )
        if self._recap_enabled:
            prompts = list(env_obs["task_descriptions"])
        outputs = self.sample_actions(
            observation,
            mode=mode,
            compute_values=compute_values,
            cosmos_future_latent=latent,
            cosmos_value=value,
            recap_prompts=prompts if self._recap_enabled else None,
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
            forward_inputs["cosmos_future_latent"] = latent
            forward_inputs["cosmos_value"] = value
        forward_inputs.update(
            {
                key: tensor
                for key, tensor in to_process_obs.items()
                if key not in {"prompt"}
            }
        )
        return actions, {
            "prev_logprobs": outputs.get("prev_logprobs"),
            "prev_values": outputs.get("prev_values"),
            "forward_inputs": forward_inputs,
        }


__all__ = [
    "CosmosRecapConfig",
    "CosmosRecapOpenPi0Config",
    "OpenPi0ForCosmosRecapActionPrediction",
    "apply_cfg_velocity",
    "compute_cfg_routing_masks",
]
