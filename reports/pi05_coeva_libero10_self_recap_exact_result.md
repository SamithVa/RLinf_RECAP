# CoEva LIBERO-10 Self-Rollout RECAP: Exact-Rank Labels

Date: 2026-09-16

## Goal

Test whether RECAP can improve the `checkpoints/coeva` policy using its own
LIBERO-10 rollouts and Cosmos-predicted future latent/value conditioning.

## What changed

The first RECAP run selected positive frames with an inclusive advantage
threshold (`advantage >= threshold`). Cosmos values are isotonic-calibrated, so
many frames have exactly the same advantage. These tied plateaus caused the
nominal top-40% rule to mark **79.4%** of failed training frames positive. Per
task, the realized rates were 40.9%--94.2%, including 88.6% for task 6. The
positive condition therefore had weak and inconsistent contrast with the
unconditioned examples.

The new run keeps the same source rollouts, Cosmos cache, 16-step lookahead,
failure reward, task-wise calibration, selected training cohort, checkpoint,
optimizer, and training length. It changes only the threshold tie policy:

- rank failed training frames by advantage within each task;
- select exactly the top 40%;
- resolve equal-advantage ties deterministically using the training seed,
  episode name, and frame index;
- continue to label every frame from successful episodes positive.

This produces exactly **40.0% positive failed frames for every task**. The
training set contains 371 episodes (297 successful and 74 failed), 119,392
frames, and is trained for 5,595 steps with global batch size 64 on four GPUs.

## Results

Evaluation uses seed 195 and 50 trials for each of the ten tasks.

| Task | CoEva baseline | Inclusive RECAP | Exact-rank RECAP |
|---:|---:|---:|---:|
| 0 | 74% | 98% | 86% |
| 1 | 58% | 68% | 68% |
| 2 | 46% | 42% | 58% |
| 3 | 88% | 98% | 94% |
| 4 | 58% | 50% | 62% |
| 5 | 44% | 34% | 48% |
| 6 | 74% | 42% | 40% |
| 7 | 80% | 76% | 76% |
| 8 | 34% | 36% | 48% |
| 9 | 38% | 32% | 62% |
| **Overall** | **59.4% (297/500)** | **57.6% (288/500)** | **64.2% (321/500)** |

Exact-rank RECAP improves by **4.8 percentage points over the CoEva baseline**
and by **6.6 points over inclusive RECAP**. The largest gains over baseline are
task 9 (+24 points), task 0 (+12), and task 2 (+12). Task 6 remains a major
failure case, falling from 74% to 40%.

## Interpretation

The likely reason for the improvement is better label selectivity. Inclusive
thresholding made most failed frames positive, so classifier-free guidance had
little information for separating useful portions of failed trajectories from
the rest. Exact ranking enforces the intended positive budget and gives the
positive token a more selective training signal.

This result supports exact tie handling for these quantized/calibrated values,
but it does not prove that tie handling alone caused the gain: only one
evaluation seed has been run, and several tasks still regress. Additional
evaluation seeds and a task-6 diagnosis are needed before treating 64.2% as a
stable improvement.

## Reproduce the evaluation

The dedicated evaluation config is
`evaluations/libero/pi05_coeva_libero10_self_recap_exact.yaml`. It reproduces
the verified evaluation contract:

- LIBERO-10 tasks 0--9, with 50 trials per task and ordered fixed reset states;
- environment seed 0 and policy/Cosmos seed 195;
- four GPUs, 32 parallel environments, and a 520-step episode horizon;
- PI0.5 action chunk and execution chunk of 16;
- online Cosmos future-latent and scalar-value conditioning, without Cosmos
  action steering;
- base/positive RECAP CFG with suffix `Advantage: positive` and guidance scale
  1.5.

RECAP labels and advantages are needed during training, but not read from the
offline sidecars during evaluation. Evaluation instead runs two PI0.5 flow
branches for every denoising step: the base task prompt and the task prompt
with the positive suffix. Their velocities are combined as
`(1 - scale) * base + scale * positive`. Because this checkpoint was also
trained with Cosmos future-latent and value inputs, the online Cosmos worker
must be available during evaluation.

Run from the repository root as the `wanshan` user:

```bash
export REPO_PATH="$PWD"
export PYTHONPATH="$REPO_PATH:${PYTHONPATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export RLINF_RECAP_EVAL_ACCELERATORS=0-3

export PI05_RECAP_CHECKPOINT="$REPO_PATH/results/pi05_coeva_libero10_self_recap_exact/coeva_self_rollout_n16_exact/seed_42/pi05_coeva_libero10_self_recap_exact_seed_42/checkpoints/global_step_5595/actor/model_state_dict/full_weights.pt"
export PI05_RECAP_BASE_MODEL="$REPO_PATH/checkpoints/coeva"
export PI05_RECAP_NORM_STATS="$REPO_PATH/checkpoints/coeva/physical-intelligence/libero/norm_stats.json"
export COSMOS_POLICY_DIR="/path/to/Cosmos-Policy-LIBERO-Predict2-2B"
export COSMOS_BASE_MODEL_DIR="/path/to/Cosmos-Predict2-2B-Video2World"
export COSMOS_PYTHON="/path/to/cosmos-policy/.venv/bin/python"

.venv/bin/python evaluations/eval_pi05_libero10_world_pilot.py \
  --config-name pi05_coeva_libero10_self_recap_exact
```

`RLINF_RECAP_EVAL_ACCELERATORS` uses Ray-visible GPU indices. If Ray was
started before changing GPU visibility, restart Ray so its resource view
matches the requested devices. The EGL runtime must expose the selected GPUs;
use the existing EGL container when the host lacks the required GL libraries.

The evaluator fails if the result is not exactly 500 trajectories or if any
task does not contain exactly 50 trials. A successful run writes the resolved
configuration, per-task counts, online-Cosmos usage metrics, and success rates
to:

```text
results/pi05_coeva_libero10_self_recap_exact_eval/eval_result.json
```

Check the main result and the per-task counts without extra dependencies:

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path

result = json.loads(
    Path("results/pi05_coeva_libero10_self_recap_exact_eval/eval_result.json")
    .read_text()
)
metrics = result["metrics"]
print("status:", result["status"])
print("seed:", result["eval_seed"])
print("trajectories:", metrics["num_trajectories"])
print("success_once:", metrics["success_once"])
for task_id in range(10):
    print(task_id, metrics[f"task_{task_id:02d}/success_once"])
PY
```

For a different policy/Cosmos seed, override both seeds together so the
stochastic policy and online conditioner remain matched:

```bash
.venv/bin/python evaluations/eval_pi05_libero10_world_pilot.py \
  --config-name pi05_coeva_libero10_self_recap_exact \
  runner.eval_seed=196 rollout.online_world_pilot.seed=196 \
  experiment.output_root="$REPO_PATH/results/pi05_coeva_libero10_self_recap_exact_eval_seed196"
```

## Artifacts

- Baseline evaluation:
  `results/pi05_coeva_libero10_self_recap/rollout_eval_retry1/eval_result.json`
- Inclusive RECAP evaluation:
  `results/pi05_coeva_libero10_self_recap_eval/eval_result.json`
- Exact-rank evaluation:
  `results/pi05_coeva_libero10_self_recap_exact_eval/eval_result.json`
- Exact-rank checkpoint:
  `results/pi05_coeva_libero10_self_recap_exact/coeva_self_rollout_n16_exact/seed_42/pi05_coeva_libero10_self_recap_exact_seed_42/checkpoints/global_step_5595/actor/model_state_dict/full_weights.pt`
- Label manifest:
  `datasets/derived/pi05_coeva_libero10_self_recap/advantages/manifest_recap_n16_q40_fail300_exact.json`
