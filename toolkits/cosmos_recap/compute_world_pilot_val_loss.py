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

"""Held-out flow-matching loss for World Pilot SFT checkpoints.

World Pilot SFT has no built-in validation loader, so this script rebuilds the
training data pipeline on a selection manifest (for example the successful
validation episodes) and evaluates the training objective with no gradients.
Every batch reseeds the RNG, so flow-matching noise/time and RECAP routing are
identical across checkpoints and loss differences come from the weights alone.

Example:
    python toolkits/cosmos_recap/compute_world_pilot_val_loss.py \
        --config-name cycle2_step80_self_hil_recap_trainsplit_6ep \
        --manifest datasets/derived/.../splits/validation_success.json \
        --checkpoint .../global_step_1795/actor/model_state_dict/full_weights.pt \
        --output .../val_loss/global_step_1795.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from torch.utils._pytree import tree_map
from torch.utils.data import DataLoader, Subset

from rlinf.data.cosmos_recap.world_pilot_training import (
    WorldPilotDataLoaderImpl,
    build_openpi_world_pilot_dataloader,
)
from rlinf.models import get_model
from rlinf.models.embodiment.base_policy import ForwardType
from rlinf.utils.pytree import register_pytree_dataclasses


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config-dir", default="examples/sft/config")
    parser.add_argument("--config-name", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--output", action="append", required=True)
    parser.add_argument("--frame-stride", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if len(args.checkpoint) != len(args.output):
        parser.error("Pass one --output per --checkpoint")
    return args


def _build_cfg(args: argparse.Namespace, manifest: dict):
    overrides = [
        f"data.world_pilot.selection_manifest={Path(args.manifest).resolve()}",
        "data.world_pilot.selection_manifest_key=cosmos_policy",
        f"data.world_pilot.expected_episode_count={int(manifest['episodes'])}",
        f"data.world_pilot.expected_frame_count={int(manifest['frames'])}",
        "data.shuffle=false",
        f"actor.micro_batch_size={args.batch_size}",
        *args.override,
    ]
    with initialize_config_dir(
        config_dir=str(Path(args.config_dir).resolve()), version_base="1.3"
    ):
        return compose(config_name=args.config_name, overrides=overrides)


def _build_loader(cfg, args: argparse.Namespace) -> WorldPilotDataLoaderImpl:
    loader, data_config = build_openpi_world_pilot_dataloader(cfg, world_size=1, rank=0)
    torch_loader = loader._torch_loader
    dataset = torch_loader.dataset
    indices = list(range(0, len(dataset), args.frame_stride))
    subset_loader = DataLoader(
        Subset(dataset, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=torch_loader.collate_fn,
        drop_last=False,
    )
    return WorldPilotDataLoaderImpl(data_config, subset_loader)


@torch.no_grad()
def _evaluate(model, loader, args: argparse.Namespace) -> dict:
    device = torch.device("cuda")
    total = 0.0
    count = 0
    for batch_index, (observation, actions, extras) in enumerate(loader):
        torch.manual_seed(args.seed + batch_index)
        torch.cuda.manual_seed_all(args.seed + batch_index)
        register_pytree_dataclasses(observation)
        observation = tree_map(
            lambda value: value.to(device) if torch.is_tensor(value) else value,
            observation,
        )
        data = {
            "observation": observation,
            "actions": actions.to(device, torch.float32),
        }
        for key, value in extras.items():
            data[key] = value.to(device) if torch.is_tensor(value) else value
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss, _ = model(
                forward_type=ForwardType.SFT, data=data, use_action_chunk_loss=True
            )
        batch_size = int(actions.shape[0])
        # sft_forward returns the batch mean; weight by batch size for the frame mean.
        total += float(loss) * batch_size
        count += batch_size
    return {"val_loss": total / max(count, 1), "frames_evaluated": count}


def main() -> None:
    args = _parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cfg = _build_cfg(args, manifest)
    loader = _build_loader(cfg, args)
    model = get_model(cfg.actor.model).to("cuda")
    model.eval()
    for checkpoint, output in zip(args.checkpoint, args.output):
        started = time.perf_counter()
        state = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(state)
        del state
        result = _evaluate(model, loader, args)
        result.update(
            checkpoint=str(checkpoint),
            manifest=str(Path(args.manifest).resolve()),
            manifest_episodes=int(manifest["episodes"]),
            frame_stride=args.frame_stride,
            seed=args.seed,
            seconds=round(time.perf_counter() - started, 1),
        )
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in ("checkpoint", "val_loss", "frames_evaluated", "seconds")
                }
            )
        )


if __name__ == "__main__":
    main()
