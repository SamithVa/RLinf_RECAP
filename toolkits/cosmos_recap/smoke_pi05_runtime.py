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

"""Load a StarVLA PI0.5 checkpoint through RLinf and run one GPU inference."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("model/pi05_true_base_starvla"),
    )
    parser.add_argument("--checkpoint-variant", default="fp32")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/LIBERO_LeRobot_v3/libero_10"),
    )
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
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/cosmos_recap_phase1_20260810/pi05_runtime_smoke.json"),
    )
    return parser.parse_args()


def _atomic_write_json(path: Path, payload: dict) -> None:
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


def main() -> None:
    """Load PI0.5, run one synthetic LIBERO inference, and write a report."""

    args = parse_args()
    os.environ["OPENPI_DATA_HOME"] = str(args.openpi_data_home.resolve())

    import torch
    import transformers
    from omegaconf import OmegaConf

    from rlinf.models.embodiment.openpi import get_model

    cfg = OmegaConf.create(
        {
            "model_path": str(args.checkpoint.resolve()),
            "openpi": {
                "config_name": "pi05_libero",
                "checkpoint_format": "starvla_pi05",
                "checkpoint_variant": args.checkpoint_variant,
                "num_images_in_input": 2,
                "noise_level": 0.5,
                "action_chunk": 10,
                "num_steps": args.num_steps,
                "train_expert_only": True,
                "action_env_dim": 7,
                "noise_method": "flow_sde",
                "add_value_head": False,
                "value_after_vlm": False,
                "value_vlm_mode": "mean_token",
                "detach_critic_input": None,
            },
            "openpi_data": {
                "repo_id": str(args.dataset.resolve()),
                "norm_stats_path": str(args.norm_stats.resolve()),
            },
        }
    )

    load_started = time.perf_counter()
    model = get_model(cfg)
    load_seconds = time.perf_counter() - load_started
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    parameter_dtypes = sorted(
        {str(parameter.dtype) for parameter in model.parameters()}
    )

    model = model.to(args.device).eval()
    if args.device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(args.device)
        torch.cuda.synchronize(args.device)
    observation = {
        "main_images": torch.zeros((1, 3, 224, 224), dtype=torch.uint8),
        "wrist_images": torch.zeros((1, 3, 224, 224), dtype=torch.uint8),
        "extra_view_images": None,
        "states": torch.zeros((1, 8), dtype=torch.float32),
        "task_descriptions": ["put the black bowl in the bottom drawer of the cabinet"],
    }
    torch.manual_seed(args.seed)
    forward_started = time.perf_counter()
    with torch.inference_mode():
        actions, metadata = model.predict_action_batch(
            observation,
            mode="eval",
            compute_values=False,
        )
    if args.device.startswith("cuda"):
        torch.cuda.synchronize(args.device)
    forward_seconds = time.perf_counter() - forward_started
    finite = bool(torch.isfinite(actions).all())
    if not finite:
        raise RuntimeError("PI0.5 runtime smoke test produced non-finite actions")

    payload = {
        "status": "passed",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_format": "starvla_pi05",
        "checkpoint_variant": args.checkpoint_variant,
        "dataset": str(args.dataset.resolve()),
        "norm_stats": str(args.norm_stats.resolve()),
        "device": args.device,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "load_seconds": load_seconds,
        "forward_seconds": forward_seconds,
        "parameter_count": parameter_count,
        "parameter_dtypes": parameter_dtypes,
        "action_shape": list(actions.shape),
        "action_dtype": str(actions.dtype),
        "action_finite": finite,
        "action_min": float(actions.min()),
        "action_max": float(actions.max()),
        "prev_logprobs_shape": list(metadata["prev_logprobs"].shape),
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
