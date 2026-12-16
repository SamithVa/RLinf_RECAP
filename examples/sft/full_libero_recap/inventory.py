"""Build manifest.json and small.json from the recorded trial list."""

from __future__ import annotations

import json

import h5py

from settings import DATA_ROOT, HORIZONS, TRAIN_EPISODES, episode_glob, load_cohort


def main() -> None:
    source = DATA_ROOT / "source"
    rows = []
    missing = []
    for suite, tasks in load_cohort().items():
        horizon = HORIZONS[suite]
        for task_text, splits in tasks.items():
            task = int(task_text)
            for split, trials in splits.items():
                for trial in trials:
                    matches = sorted(source.glob(episode_glob(suite, trial, task)))
                    if len(matches) != 1:
                        missing.append(f"{suite} task {task} trial {trial}")
                        continue
                    path = matches[0]
                    with h5py.File(path) as episode:
                        assert int(episode.attrs["trial_id"]) == trial
                        assert int(episode.attrs["repeat"]) == 0
                        assert episode.attrs["image_orientation"] == "openpi"
                        assert (
                            episode.attrs["action_representation"]
                            == "cosmos_signed_minus1_plus1"
                        )
                        frames = len(episode["actions"])
                        success = bool(episode.attrs["success"])
                        assert 0 < frames <= horizon and (success or frames == horizon)
                        assert episode["actions"].shape == (frames, 7)
                        assert episode["proprio"].shape == (frames, 9)
                    rows.append(
                        dict(
                            suite=suite,
                            task_id=task,
                            trial=int(trial),
                            repeat=0,
                            episode=path.name,
                            path=path.name,
                            frames=frames,
                            success=success,
                            small=split == "train",
                            split=split,
                        )
                    )
    if missing:
        preview = "\n".join(missing[:20])
        raise SystemExit(
            f"{len(missing)} cohort episodes are missing under {source}.\n"
            f"{preview}\n"
            "Run examples/sft/full_libero_recap/pipeline.sh with "
            "FULL_LIBERO_STAGE=collect."
        )
    train = [row for row in rows if row["split"] == "train"]
    if len(train) != TRAIN_EPISODES or len(rows) != 1080:
        raise SystemExit(f"Expected 1000 train / 1080 total episodes, got {len(train)} / {len(rows)}")
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    (DATA_ROOT / "manifest.json").write_text(json.dumps(rows, indent=2) + "\n")
    (DATA_ROOT / "small.json").write_text(
        json.dumps(
            dict(cosmos=train, frames=sum(row["frames"] for row in train)), indent=2
        )
        + "\n"
    )
    print(json.dumps(dict(episodes=len(train), frames=sum(row["frames"] for row in train))))


if __name__ == "__main__":
    main()
