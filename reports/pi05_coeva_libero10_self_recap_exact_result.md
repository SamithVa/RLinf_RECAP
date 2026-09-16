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
