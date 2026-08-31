# Copyright 2025 The RLinf Authors.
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

"""RLinf model factory for native OpenPI and its optional extensions."""

from __future__ import annotations

import dataclasses
import glob
import json
import os
import pathlib
from collections.abc import Mapping
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf


def _to_plain_mapping(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, Mapping):
        raise TypeError(f"Expected a mapping, got {type(value).__name__}")
    return dict(value)


def _make_model_config(actor_train_config, openpi_cfg: Mapping[str, Any]):
    """Merge Hydra overrides into the native OpenPI dataclass."""

    from rlinf.models.embodiment.openpi.cosmos_recap_action_model import (
        CosmosRecapConfig,
        CosmosRecapOpenPi0Config,
    )
    from rlinf.models.embodiment.openpi.openpi_action_model import OpenPi0Config
    from rlinf.models.embodiment.openpi.world_pilot_action_model import (
        WorldPilotOpenPi0Config,
    )
    from rlinf.models.embodiment.openpi.world_pilot_conditioning import (
        WorldPilotConfig,
    )

    base = dict(actor_train_config.model.__dict__)
    parent_fields = {field.name for field in dataclasses.fields(OpenPi0Config)}
    overrides = dict(openpi_cfg)
    cosmos_mapping = overrides.pop("cosmos_recap", None)
    world_pilot_mapping = overrides.pop("world_pilot", None)
    for key, value in overrides.items():
        if key in parent_fields:
            base[key] = value
    if cosmos_mapping is not None:
        cosmos_config = CosmosRecapConfig.from_mapping(cosmos_mapping)
    else:
        cosmos_config = CosmosRecapConfig()
    world_pilot_config = WorldPilotConfig.from_mapping(world_pilot_mapping)
    if cosmos_config.enabled and world_pilot_config.enabled:
        raise ValueError("cosmos_recap and world_pilot cannot be enabled together")
    if cosmos_config.enabled:
        return CosmosRecapOpenPi0Config(
            **base,
            cosmos_recap=cosmos_config,
        )
    if world_pilot_config.enabled:
        return WorldPilotOpenPi0Config(
            **base,
            world_pilot=world_pilot_config,
        )
    return OpenPi0Config(**base)


def _resolve_native_weights(checkpoint_dir: str) -> str | None:
    candidates = (
        os.path.join(checkpoint_dir, "model_state_dict", "full_weights.pt"),
        os.path.join(checkpoint_dir, "actor", "model_state_dict", "full_weights.pt"),
        os.path.join(checkpoint_dir, "full_weights.pt"),
    )
    return next((path for path in candidates if os.path.isfile(path)), None)


def _load_state_dict(
    model: torch.nn.Module,
    checkpoint_dir: str,
    checkpoint_format: str,
    checkpoint_variant: str = "fp32",
):
    """Load native weights and validate optional-projector compatibility."""

    if checkpoint_format not in {"native", "auto", "starvla_pi05"}:
        raise ValueError(
            "OpenPI checkpoint_format must be native, auto, or starvla_pi05; "
            f"got {checkpoint_format!r}."
        )

    # ``auto`` should prefer RLinf's native full-weights checkpoint when one
    # is present.  The StarVLA converter is only needed for an explicitly
    # StarVLA-format directory (or an auto directory with no native weights).
    native_weights = _resolve_native_weights(checkpoint_dir)
    if checkpoint_format == "starvla_pi05" or (
        checkpoint_format == "auto" and native_weights is None
    ):
        from rlinf.data.cosmos_recap.checkpoint import load_pi05_state_dict

        state_dict = load_pi05_state_dict(
            checkpoint_dir,
            checkpoint_format=checkpoint_format,
            variant=checkpoint_variant,
        )
    else:
        weights_path = native_weights
        if weights_path is not None:
            try:
                state_dict = torch.load(
                    weights_path,
                    map_location="cpu",
                    weights_only=True,
                )
            except TypeError:  # PyTorch < 2.0 compatibility.
                state_dict = torch.load(weights_path, map_location="cpu")
        else:
            import safetensors.torch

            weight_paths = sorted(
                glob.glob(os.path.join(checkpoint_dir, "*.safetensors"))
            )
            if not weight_paths:
                weight_paths = [os.path.join(checkpoint_dir, "model.safetensors")]
            state_dict = {}
            for path in weight_paths:
                if not os.path.isfile(path):
                    raise FileNotFoundError(
                        f"No native OpenPI weights found under {checkpoint_dir}"
                    )
                state_dict.update(safetensors.torch.load_file(path, device="cpu"))

    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    allowed_prefixes = ("cosmos_prefix_projector.", "world_pilot_")
    allowed_missing = {key for key in missing if key.startswith(allowed_prefixes)}
    missing_without_optional = sorted(set(missing) - allowed_missing)
    if unexpected or missing_without_optional:
        raise RuntimeError(
            "Native OpenPI checkpoint is incompatible with the requested model: "
            f"missing={missing_without_optional[:20]}, "
            f"unexpected={list(unexpected)[:20]}"
        )
    if allowed_missing and not (
        hasattr(model, "cosmos_prefix_projector")
        or any(name.startswith("world_pilot_") for name, _ in model.named_modules())
    ):
        raise RuntimeError(
            "Checkpoint is missing non-base parameters, but the selected model "
            "does not expose a Cosmos projector."
        )
    # Full native few-shot checkpoints are multi-gigabyte tensors; release the
    # temporary CPU mapping before building transforms and FSDP state.
    del state_dict


def get_model(cfg: DictConfig, torch_dtype=None):
    """Build an OpenPI model while keeping ``model_type: openpi`` unchanged."""

    import openpi.shared.download as download
    import openpi.transforms as transforms
    from openpi.training import checkpoints as _checkpoints

    from rlinf.models.embodiment.openpi.cosmos_recap_action_model import (
        OpenPi0ForCosmosRecapActionPrediction,
    )
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.models.embodiment.openpi.openpi_action_model import (
        OpenPi0ForRLActionPrediction,
    )
    from rlinf.models.embodiment.openpi.world_pilot_action_model import (
        OpenPi0ForWorldPilotActionPrediction,
    )

    openpi_cfg = _to_plain_mapping(getattr(cfg, "openpi", None))
    config_name = openpi_cfg.get("config_name")
    checkpoint_format = str(openpi_cfg.get("checkpoint_format", "native"))
    data_kwargs = getattr(cfg, "openpi_data", None)
    actor_train_config = get_openpi_config(
        config_name,
        model_path=cfg.model_path,
        data_kwargs=data_kwargs,
    )
    model_config = _make_model_config(actor_train_config, openpi_cfg)
    cosmos_config = getattr(model_config, "cosmos_recap", None)
    world_pilot_config = getattr(model_config, "world_pilot", None)
    if cosmos_config is not None and cosmos_config.enabled:
        model = OpenPi0ForCosmosRecapActionPrediction(model_config)
    elif world_pilot_config is not None and world_pilot_config.enabled:
        model = OpenPi0ForWorldPilotActionPrediction(model_config)
    else:
        model = OpenPi0ForRLActionPrediction(model_config)

    checkpoint_dir = download.maybe_download(str(cfg.model_path))
    _load_state_dict(
        model,
        checkpoint_dir,
        checkpoint_format,
        str(openpi_cfg.get("checkpoint_variant", "fp32")),
    )
    if model_config.train_expert_only:
        model.freeze_vlm()
    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    # The native Pi0.5 backbone is selectively converted to bf16 above.  The
    # optional Cosmos projector is not part of the checkpoint, so normalize
    # its freshly-created parameters as well before FSDP sees the module.
    if getattr(model, "cosmos_prefix_projector", None) is not None:
        model.cosmos_prefix_projector.to(dtype=torch.bfloat16)
    for name in (
        "world_pilot_dynamics_encoder",
        "world_pilot_latent_cross_attention",
        "world_pilot_action_encoder",
        "world_pilot_e3_plus_value_encoder",
    ):
        module = getattr(model, name, None)
        if module is not None:
            module.to(dtype=torch.bfloat16)
            if name == "world_pilot_latent_cross_attention":
                # FSDP with use_orig_params=False removes child parameters
                # outside forward, so retain the dtype without enumerating
                # parameters from the wrapped child module.
                module._fsdp_fallback_dtype = torch.bfloat16
    if hasattr(model, "world_pilot_null_action_prior"):
        model.world_pilot_null_action_prior.data = (
            model.world_pilot_null_action_prior.data.to(dtype=torch.bfloat16)
        )
    if hasattr(model, "world_pilot_action_type_embedding"):
        model.world_pilot_action_type_embedding.data = (
            model.world_pilot_action_type_embedding.data.to(dtype=torch.bfloat16)
        )

    data_config = actor_train_config.data.create(
        actor_train_config.assets_dirs, model_config
    )
    data_kwargs_plain = _to_plain_mapping(data_kwargs)
    norm_stats_path = data_kwargs_plain.get("norm_stats_path")
    if norm_stats_path is not None:
        norm_stats = data_config.norm_stats
        if norm_stats is None:
            norm_dir = pathlib.Path(norm_stats_path).expanduser()
            if norm_dir.is_file():
                from openpi.shared import normalize as _normalize

                payload = json.loads(norm_dir.read_text(encoding="utf-8"))
                payload = {"norm_stats": payload.get("norm_stats", payload)}
                norm_stats = _normalize.deserialize_json(json.dumps(payload))
            else:
                norm_stats = _checkpoints.load_norm_stats(
                    norm_dir.parent, norm_dir.name
                )
    else:
        if data_config.asset_id is None:
            raise ValueError("OpenPI asset_id is required to load normalization stats")
        norm_stats = _checkpoints.load_norm_stats(checkpoint_dir, data_config.asset_id)

    # The anticipated Cosmos action is an input condition rather than a target
    # action, so the generic OpenPI Normalize transform does not touch it.  Set
    # the same seven-dimensional statistics on the World Pilot model itself so
    # cached training pairs and raw online Cosmos outputs follow one contract.
    set_action_stats = getattr(model, "set_world_pilot_action_stats", None)
    if set_action_stats is not None:
        action_stats = norm_stats["actions"]
        action_mean = getattr(action_stats, "mean", None)
        action_std = getattr(action_stats, "std", None)
        action_q01 = getattr(action_stats, "q01", None)
        action_q99 = getattr(action_stats, "q99", None)
        if isinstance(action_stats, Mapping):
            action_mean = action_stats.get("mean", action_mean)
            action_std = action_stats.get("std", action_std)
            action_q01 = action_stats.get("q01", action_q01)
            action_q99 = action_stats.get("q99", action_q99)
        if action_mean is None or action_std is None:
            raise ValueError("OpenPI action normalization must provide mean and std")
        set_action_stats(
            action_mean,
            action_std,
            q01=action_q01,
            q99=action_q99,
            use_quantiles=bool(data_config.use_quantile_norm),
        )

    repack_transforms = transforms.Group()
    model.setup_wrappers(
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(None),
            *data_config.data_transforms.inputs,
            transforms.Normalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            ),
            *data_config.model_transforms.inputs,
        ],
        output_transforms=[
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(
                norm_stats, use_quantiles=data_config.use_quantile_norm
            ),
            *data_config.data_transforms.outputs,
            *repack_transforms.outputs,
        ],
    )
    return model


__all__ = ["get_model"]
