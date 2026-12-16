"""Frozen SigLIP features from the step-20000 policy, both cameras."""

from __future__ import annotations

import io
import json
import os

import h5py
import numpy as np
import torch
from PIL import Image
from transformers import SiglipVisionConfig, SiglipVisionModel

from settings import DATA_ROOT, WEIGHTS, require_checkpoint


def main() -> None:
    require_checkpoint()
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    prefix = "paligemma_with_expert.paligemma.model.vision_tower."
    weights = torch.load(WEIGHTS, map_location="cpu", mmap=True, weights_only=True)
    config = SiglipVisionConfig(
        hidden_size=1152,
        intermediate_size=4304,
        num_attention_heads=16,
        num_hidden_layers=27,
        patch_size=14,
        vision_use_head=False,
    )
    with torch.device("meta"):
        model = SiglipVisionModel(config)
    model.load_state_dict(
        {key[len(prefix) :]: value for key, value in weights.items() if key.startswith(prefix)},
        assign=True,
    )
    model.vision_model.embeddings.position_ids = torch.arange(256).expand(1, -1)
    model.to(device="cuda", dtype=torch.bfloat16).eval()
    records = json.loads((DATA_ROOT / "manifest.json").read_text())
    out = DATA_ROOT / "features"
    out.mkdir(exist_ok=True)
    with torch.inference_mode():
        for row in records[rank::world]:
            name = row["episode"]
            dest = out / (name + ".npy")
            if dest.exists():
                continue
            batches = []
            with h5py.File(io.BytesIO((DATA_ROOT / "source" / name).read_bytes())) as handle:
                for start in range(0, row["frames"], 16):
                    images = []
                    for view in ("primary_images_jpeg", "wrist_images_jpeg"):
                        for raw in handle[view][start : start + 16]:
                            with Image.open(io.BytesIO(bytes(raw))) as image:
                                images.append(
                                    np.array(
                                        image.convert("RGB").resize(
                                            (224, 224), Image.Resampling.BILINEAR
                                        )
                                    )
                                )
                    batch = (
                        torch.from_numpy(np.stack(images))
                        .to(device="cuda", dtype=torch.bfloat16)
                        .permute(0, 3, 1, 2)
                        / 127.5
                        - 1
                    )
                    hidden = model(batch).last_hidden_state.mean(1)
                    batches.append(
                        torch.cat(hidden.chunk(2), dim=-1).float().cpu().numpy().astype(np.float16)
                    )
            temporary = dest.with_suffix(".partial.npy")
            np.save(temporary, np.concatenate(batches))
            temporary.replace(dest)
            print(rank, name, flush=True)


if __name__ == "__main__":
    main()
