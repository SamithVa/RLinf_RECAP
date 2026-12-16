"""Paths and the recorded four-suite RECAP cohort."""

from __future__ import annotations

import json
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
REPO_PATH = Path(os.environ.get("REPO_PATH", PACKAGE.parents[2]))
DATA_ROOT = Path(
    os.environ.get(
        "FULL_LIBERO_DATA_ROOT",
        REPO_PATH / "datasets" / "derived" / "full_libero_recap1000",
    )
)
CHECKPOINT_DIR = Path(
    os.environ.get(
        "PI05_FEWSHOT_DIR",
        REPO_PATH
        / "checkpoints"
        / "Pi05_few_shot_libero_16_steering_zv"
        / "global_step_20000",
    )
)
WEIGHTS = CHECKPOINT_DIR / "actor" / "model_state_dict" / "full_weights.pt"
NORM_STATS = CHECKPOINT_DIR / "physical-intelligence" / "libero" / "norm_stats.json"
COHORT_PATH = PACKAGE / "cohort_trials.json"

HORIZONS = {
    "libero_spatial": 240,
    "libero_object": 280,
    "libero_goal": 320,
    "libero_10": 512,
}
SUITE_ORDER = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
TRAIN_EPISODES = 1000
TRAIN_STEPS = (12804, 22835)


def policy_seed(suite: str, trial: int) -> int:
    """Return the collection seed used for one reset.

    LIBERO-Object keeps the earlier ``object_selfroll_2k`` seeds
    (``812000 + trial``). The other three suites use
    ``912000 + 1000 * suite_index + trial``.
    """
    if suite == "libero_object":
        return 812000 + trial
    return 912000 + 1000 * SUITE_ORDER.index(suite) + trial


def load_cohort() -> dict:
    return json.loads(COHORT_PATH.read_text())


def trials_for_suite(suite: str) -> list[int]:
    cohort = load_cohort()[suite]
    trials = set()
    for task in cohort.values():
        trials.update(task["train"])
        trials.update(task["validation"])
    return sorted(trials)


def episode_glob(suite: str, trial: int, task: int) -> str:
    seed = policy_seed(suite, trial)
    return f"episode_data--suite={suite}--selfroll{seed}--task={task}--*.hdf5"


def require_checkpoint() -> None:
    missing = [path for path in (WEIGHTS, NORM_STATS) if not path.is_file()]
    if missing:
        lines = "\n".join(f"  {path}" for path in missing)
        raise SystemExit(
            "Missing the step-20000 few-shot checkpoint.\n"
            f"{lines}\n"
            "Download THU-SIGS-EILAB/Pi05_few_shot_libero_16_steering_zv "
            "global_step_20000 into PI05_FEWSHOT_DIR. See FULL_LIBERO_RECAP.md."
        )
