"""Cross-fit a return critic by reset, then write top-30% RECAP labels."""

from __future__ import annotations

import json
import os

import h5py
import numpy as np
import torch
from torch import nn

from rlinf.data.cosmos_recap.advantages import make_exact_top_fraction_labels

from settings import DATA_ROOT, HORIZONS


def main() -> None:
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    torch.cuda.set_device(rank)
    torch.set_num_threads(1)
    bins = torch.linspace(-1.0, 0.0, 201, device="cuda")
    records = json.loads((DATA_ROOT / "manifest.json").read_text())
    jobs = [(suite, task) for suite in HORIZONS for task in range(10)]
    for suite, task in jobs[rank::world]:
        horizon = HORIZONS[suite]
        group = [row for row in records if row["suite"] == suite and row["task_id"] == task]
        features = {}
        targets = {}
        for row in group:
            name = row["episode"]
            length = row["frames"]
            features[name] = torch.tensor(
                np.load(DATA_ROOT / "features" / (name + ".npy")),
                dtype=torch.float32,
                device="cuda",
            )
            assert len(features[name]) == length
            targets[name] = -(
                torch.arange(length, 0, -1, device="cuda") + horizon * int(not row["success"])
            ) / (2 * horizon)
        train = [row for row in group if row["split"] == "train"]
        validation = [row for row in group if row["split"] == "validation"]
        advantages = {}
        validation_predictions = {row["episode"]: [] for row in validation}
        for fold in range(3):
            train_fold = [row for row in train if row["trial"] % 3 != fold]
            held = [row for row in train if row["trial"] % 3 == fold]
            assert train_fold and held
            inputs = torch.cat([features[row["episode"]] for row in train_fold])
            outputs = torch.cat([targets[row["episode"]] for row in train_fold])
            torch.manual_seed(48000 + task * 3 + fold)
            mean = inputs.mean(0)
            std = inputs.std(0).clamp_min(0.01)
            inputs = (inputs - mean) / std
            model = nn.Sequential(
                nn.Linear(2304, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(128, 201),
            ).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
            for _ in range(600):
                index = torch.randint(len(outputs), (256,), device="cuda")
                position = ((outputs[index] + 1) * 200).clamp(0, 200)
                lower = position.long()
                fraction = position - lower
                log_probs = model(inputs[index]).log_softmax(-1)
                loss = -(
                    (1 - fraction) * log_probs.gather(1, lower[:, None]).squeeze(1)
                    + fraction
                    * log_probs.gather(1, (lower + 1).clamp_max(200)[:, None]).squeeze(1)
                ).mean()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            model.eval()
            critic_dir = DATA_ROOT / "critics" / "small" / suite
            critic_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                dict(model=model.state_dict(), mean=mean, std=std, held_out_fold=fold),
                critic_dir / f"task{task}_fold{fold}.pt",
            )
            with torch.no_grad():
                for row in held + validation:
                    name = row["episode"]
                    value = (model((features[name] - mean) / std).softmax(-1) @ bins).cpu().numpy()
                    if row["split"] == "validation":
                        validation_predictions[name].append(value)
                        continue
                    count = row["frames"]
                    times = np.arange(count)
                    lookahead = np.minimum(50, count - times)
                    bootstrap = np.where(
                        times + lookahead < count,
                        value[(times + lookahead).clip(max=count - 1)],
                        -0.5 * int(not row["success"]),
                    )
                    advantages[name] = (bootstrap - value - lookahead / (2 * horizon)).astype("f4")
        ordered = [advantages[row["episode"]] for row in train]
        labels = make_exact_top_fraction_labels(
            np.concatenate(ordered), positive_fraction=0.3
        )
        dest = DATA_ROOT / "advantages" / "small" / suite
        dest.mkdir(parents=True, exist_ok=True)
        offset = 0
        for row, score in zip(train, ordered, strict=True):
            count = row["frames"]
            path = dest / (row["episode"][:-5] + ".cosmos-advantage.hdf5")
            with h5py.File(path, "w") as handle:
                handle["advantage"] = labels[offset : offset + count]
                handle["advantage_continuous"] = score
            offset += count
        print(suite, task, len(train), "positive", int(labels.sum()), flush=True)


if __name__ == "__main__":
    main()
