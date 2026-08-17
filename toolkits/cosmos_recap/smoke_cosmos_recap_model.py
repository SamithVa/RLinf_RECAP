#!/usr/bin/env python3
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

"""Run a real PI0.5 Cosmos+RECAP model forward and optional optimizer step."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def parse_args() -> argparse.Namespace:
    """Parse model smoke arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("model/pi05_true_base_starvla"),
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=Path("datasets/LIBERO-Cosmos-Policy"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("datasets/derived/cosmos_recap/rollout_cache_v1"),
    )
    parser.add_argument(
        "--advantage-dir",
        type=Path,
        default=Path("datasets/derived/cosmos_recap/advantages"),
    )
    parser.add_argument("--advantage-tag", default="recap_n10_q30_fail300")
    parser.add_argument(
        "--norm-stats",
        type=Path,
        default=Path("datasets/derived/cosmos_recap/libero_10/norm_stats.json"),
    )
    parser.add_argument(
        "--openpi-data-home",
        type=Path,
        default=Path("model/openpi-assets/.cache/openpi"),
    )
    parser.add_argument("--episode-id", type=int, default=450)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--optimizer-step", action="store_true")
    parser.add_argument("--train-full-model", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "reports/cosmos_recap_phase1_20260810/"
            "cosmos_recap_model_smoke.json"
        ),
    )
    args = parser.parse_args()
    if args.frame_index < 0:
        parser.error("--frame-index must be non-negative")
    if args.num_steps < 1:
        parser.error("--num-steps must be positive")
    return args


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    temporary.replace(path)


def _build_sample(args: argparse.Namespace):
    import openpi.transforms as transforms

    from rlinf.data.cosmos_recap import (
        CosmosReCapRolloutDataset,
        PreserveCosmosReCapFieldsDataset,
    )
    from rlinf.data.datasets.recap.cfg_model import TokenizePromptWithGuidance
    from rlinf.models.embodiment.openpi.dataconfig import get_openpi_config

    config = get_openpi_config(
        "pi05_libero",
        model_path=str(args.checkpoint.resolve()),
        batch_size=1,
        data_kwargs={"norm_stats_path": str(args.norm_stats.resolve())},
    )
    data_config = config.data.create(config.assets_dirs, config.model)
    model_transforms = []
    for transform in data_config.model_transforms.inputs:
        if type(transform).__name__ == "TokenizePrompt":
            transform = TokenizePromptWithGuidance(
                tokenizer=transform.tokenizer,
                discrete_state_input=getattr(
                    transform,
                    "discrete_state_input",
                    False,
                ),
            )
        model_transforms.append(transform)
    base_dataset = CosmosReCapRolloutDataset(
        source_dir=args.source_dir,
        cache_dir=args.cache_dir,
        advantage_dir=args.advantage_dir,
        advantage_tag=args.advantage_tag,
        action_horizon=10,
        suite="libero_10",
        episode_ids=[args.episode_id],
        episode_split="train",
    )
    if args.frame_index >= len(base_dataset):
        raise IndexError(
            f"frame index {args.frame_index} is outside episode length "
            f"{len(base_dataset)}"
        )
    pipeline = [
        *data_config.repack_transforms.inputs,
        *data_config.data_transforms.inputs,
        transforms.Normalize(
            data_config.norm_stats,
            use_quantiles=data_config.use_quantile_norm,
        ),
        *model_transforms,
    ]
    dataset = PreserveCosmosReCapFieldsDataset(
        base_dataset,
        pipeline,
        include_cosmos=True,
    )
    sample = dataset[args.frame_index]
    base_dataset.close()
    return sample


def main() -> None:
    """Load the model and run a real annotated sample through both branches."""

    args = parse_args()
    os.environ["OPENPI_DATA_HOME"] = str(args.openpi_data_home.resolve())

    import torch
    from omegaconf import OmegaConf
    from torch.utils._pytree import tree_map
    from torch.utils.data import default_collate

    from rlinf.models.embodiment.openpi_cfg import get_model
    from rlinf.models.embodiment.openpi_cfg.openpi_cfg_action_model import Observation
    from rlinf.utils.pytree import register_pytree_dataclasses

    torch.manual_seed(args.seed)
    sample = _build_sample(args)
    batch = default_collate([sample])
    config = OmegaConf.create(
        {
            "model_path": str(args.checkpoint.resolve()),
            "openpi": {
                "config_name": "pi05_libero",
                "checkpoint_format": "starvla_pi05",
                "checkpoint_variant": "fp32",
                "action_chunk": 10,
                "action_env_dim": 7,
                "num_steps": args.num_steps,
                "train_expert_only": not args.train_full_model,
                "cfgrl_guidance_scale": 1.5,
                "unconditional_prob": 0.1,
                "guidance_type": "positive",
                "positive_only_conditional": True,
                "starvla_routing_compat": True,
                "cosmos_conditioning_enabled": True,
                "cosmos_latent_channels": 16,
                "cosmos_latent_resolution": 28,
                "cosmos_visual_indices": [1, 2],
                "cosmos_patch_size": 7,
                "cosmos_hidden_dim": 512,
                "cosmos_mask_observation_images": False,
                "cosmos_dropout_prob": 0.0,
            },
            "openpi_data": {
                "norm_stats_path": str(args.norm_stats.resolve()),
            },
        }
    )

    load_started = time.perf_counter()
    model = get_model(config)
    load_seconds = time.perf_counter() - load_started
    model = model.to(args.device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    projector_parameter_count = sum(
        parameter.numel() for parameter in model.cosmos_prefix_projector.parameters()
    )

    observation = Observation.from_dict(batch)
    register_pytree_dataclasses(observation)
    observation = tree_map(
        lambda value: (
            torch.as_tensor(value, device=args.device).contiguous()
            if value is not None
            else None
        ),
        observation,
    )
    actions = batch["actions"].to(args.device, dtype=torch.float32)
    advantage = batch["advantage"].to(args.device)
    fixed_time = torch.full(
        (actions.shape[0],),
        0.5,
        device=args.device,
        dtype=torch.float32,
    )
    fixed_noise = torch.zeros_like(actions)

    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(args.device)
        torch.cuda.synchronize(args.device)
    model.train()
    forward_started = time.perf_counter()
    forward_context = nullcontext() if args.optimizer_step else torch.inference_mode()
    with forward_context:
        loss, metrics = model(
            data={
                "observation": observation,
                "actions": actions,
                "advantage": advantage,
            },
            time=fixed_time,
            noise=fixed_noise,
        )
    if args.device.startswith("cuda"):
        torch.cuda.synchronize(args.device)
    forward_seconds = time.perf_counter() - forward_started
    if not torch.isfinite(loss):
        raise RuntimeError("Cosmos+RECAP model produced a non-finite flow loss")

    optimizer_step_seconds = None
    gradient_norm = None
    if args.optimizer_step:
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=args.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
            weight_decay=1e-10,
        )
        optimizer_started = time.perf_counter()
        loss.backward()
        gradient_norm_tensor = torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            max_norm=1.0,
        )
        gradient_norm = float(gradient_norm_tensor)
        if not torch.isfinite(gradient_norm_tensor):
            raise RuntimeError("Cosmos+RECAP optimizer smoke produced non-finite gradients")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if args.device.startswith("cuda"):
            torch.cuda.synchronize(args.device)
        optimizer_step_seconds = time.perf_counter() - optimizer_started

    model.eval()
    inference_noise = torch.zeros(
        (1, model.config.action_horizon, model.config.action_dim),
        device=args.device,
        dtype=torch.float32,
    )
    inference_started = time.perf_counter()
    inference_output = model.sample_actions(observation, noise=inference_noise)
    if args.device.startswith("cuda"):
        torch.cuda.synchronize(args.device)
    inference_seconds = time.perf_counter() - inference_started
    inferred_actions = inference_output["actions"]
    if not torch.isfinite(inferred_actions).all():
        raise RuntimeError("Cosmos+RECAP CFG inference produced non-finite actions")

    payload = {
        "status": "passed",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_format": "starvla_pi05",
        "source_dir": str(args.source_dir.resolve()),
        "episode_id": args.episode_id,
        "frame_index": args.frame_index,
        "advantage": bool(advantage.item()),
        "cosmos_value": float(batch["cosmos_value"].item()),
        "cosmos_future_latent_shape": list(batch["cosmos_future_latent"].shape),
        "parameter_count": parameter_count,
        "trainable_parameter_count": trainable_parameter_count,
        "projector_parameter_count": projector_parameter_count,
        "load_seconds": load_seconds,
        "forward_seconds": forward_seconds,
        "flow_loss": float(loss.detach()),
        "routing_metrics": {key: float(value) for key, value in metrics.items()},
        "optimizer_step": args.optimizer_step,
        "optimizer_step_seconds": optimizer_step_seconds,
        "gradient_norm": gradient_norm,
        "inference_seconds": inference_seconds,
        "inference_action_shape": list(inferred_actions.shape),
        "inference_action_min": float(inferred_actions.min()),
        "inference_action_max": float(inferred_actions.max()),
        "gpu_peak_memory_bytes": (
            torch.cuda.max_memory_allocated(args.device)
            if args.device.startswith("cuda")
            else None
        ),
    }
    _atomic_write_json(args.output, payload)
    print(json.dumps(payload, indent=2))
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
