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
import os
import pathlib

import torch
from omegaconf import DictConfig


def get_model(cfg: DictConfig, torch_dtype=None):
    import glob

    import openpi.shared.download as download
    import openpi.transforms as transforms
    import safetensors
    from openpi.training import checkpoints as _checkpoints

    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config
    from rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model import (
        OpenPi0Config,
        OpenPi0ForCFGActionPrediction,
    )

    config_name = getattr(cfg.openpi, "config_name", None)
    checkpoint_format = getattr(cfg.openpi, "checkpoint_format", "native")
    checkpoint_variant = getattr(cfg.openpi, "checkpoint_variant", "fp32")
    data_kwargs = getattr(cfg, "openpi_data", None)
    actor_train_config = get_openpi_config(
        config_name,
        model_path=cfg.model_path,
        data_kwargs=data_kwargs,
    )
    actor_model_config = actor_train_config.model
    actor_model_config = OpenPi0Config(**actor_model_config.__dict__)
    override_config_kwargs = cfg.openpi
    if override_config_kwargs is not None:
        for key, val in override_config_kwargs.items():
            if key in {"checkpoint_format", "checkpoint_variant"}:
                continue
            actor_model_config.__dict__[key] = val
    checkpoint_dir = download.maybe_download(str(cfg.model_path))

    full_weights_path = os.path.join(
        checkpoint_dir, "model_state_dict", "full_weights.pt"
    )
    actor_full_weights_path = os.path.join(
        checkpoint_dir, "actor", "model_state_dict", "full_weights.pt"
    )

    model: OpenPi0ForCFGActionPrediction = OpenPi0ForCFGActionPrediction(
        actor_model_config
    )
    if actor_model_config.train_expert_only:
        model.freeze_vlm()

    if checkpoint_format in {"starvla_pi05", "auto"}:
        from rlinf.data.cosmos_recap.checkpoint import (
            audit_state_dict_compatibility,
            load_pi05_state_dict,
            require_state_dict_compatibility,
        )

        model_state_dict = load_pi05_state_dict(
            checkpoint_dir,
            checkpoint_format=checkpoint_format,
            variant=checkpoint_variant,
        )
        base_model_state = {
            key: value
            for key, value in model.state_dict().items()
            if not key.startswith("cosmos_prefix_projector.")
        }
        compatibility = audit_state_dict_compatibility(
            base_model_state,
            model_state_dict,
        )
        require_state_dict_compatibility(compatibility)
        incompatible = model.load_state_dict(model_state_dict, strict=False)
        expected_missing = {
            key
            for key in model.state_dict()
            if key.startswith("cosmos_prefix_projector.")
        }
        if set(incompatible.missing_keys) != expected_missing:
            raise RuntimeError(
                "Unexpected missing keys while initializing CFG/Cosmos model: "
                f"{incompatible.missing_keys}"
            )
        if incompatible.unexpected_keys:
            raise RuntimeError(
                "Unexpected checkpoint keys while initializing CFG/Cosmos model: "
                f"{incompatible.unexpected_keys}"
            )
    elif checkpoint_format != "native":
        raise ValueError(
            "openpi.checkpoint_format must be native, auto, or starvla_pi05; "
            f"got {checkpoint_format!r}"
        )
    elif os.path.exists(full_weights_path):
        model_state_dict = torch.load(full_weights_path, map_location="cpu")
        model.load_state_dict(model_state_dict, strict=False)
    elif os.path.exists(actor_full_weights_path):
        model_state_dict = torch.load(actor_full_weights_path, map_location="cpu")
        model.load_state_dict(model_state_dict, strict=False)
    else:
        weight_paths = sorted(glob.glob(os.path.join(checkpoint_dir, "*.safetensors")))
        if not weight_paths:
            weight_paths = [os.path.join(checkpoint_dir, "model.safetensors")]
        for weight_path in weight_paths:
            safetensors.torch.load_model(model, weight_path, strict=False)

    model.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    if model.cosmos_prefix_projector is not None:
        model.cosmos_prefix_projector.to(dtype=torch.bfloat16)
    data_config = actor_train_config.data.create(
        actor_train_config.assets_dirs, actor_model_config
    )
    norm_stats_path = (
        data_kwargs.get("norm_stats_path") if data_kwargs is not None else None
    )
    if norm_stats_path is not None:
        norm_stats = data_config.norm_stats
        if norm_stats is None:
            norm_dir = pathlib.Path(norm_stats_path).expanduser()
            if norm_dir.is_file():
                norm_dir = norm_dir.parent
            norm_stats = _checkpoints.load_norm_stats(norm_dir.parent, norm_dir.name)
    else:
        if data_config.asset_id is None:
            raise ValueError("Asset id is required to load norm stats.")
        norm_stats = _checkpoints.load_norm_stats(
            checkpoint_dir,
            data_config.asset_id,
        )

    repack_transforms = transforms.Group()
    default_prompt = None
    model.setup_wrappers(
        transforms=[
            *repack_transforms.inputs,
            transforms.InjectDefaultPrompt(default_prompt),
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
