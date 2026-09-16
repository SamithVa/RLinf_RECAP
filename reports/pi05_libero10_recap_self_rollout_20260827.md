# Self-rollout RECAP on LIBERO-Spatial

## Goal

Test whether RECAP with future latent/value targets improves the
`pi05_few_shot_teacher_12k` policy using its own rollouts.

## Method

- 370 self-rollout episodes: 296 successful, 74 failed (54,320 frames).
- RECAP training from the teacher-12k checkpoint; action chunk 16.
- Evaluation: 50 trials per task, 500 total, GPUs 6–7.

## Result

Overall success improved from **59.2% (296/500)** to **71.6% (358/500)**:
**+12.4 percentage points**.

Per-task success (teacher → self-rollout RECAP):

| Task | Success |
|---:|---:|
| 0 | 48% → 78% |
| 1 | 58% → 76% |
| 2 | 78% → 70% |
| 3 | 42% → 62% |
| 4 | 62% → 76% |
| 5 | 56% → 70% |
| 6 | 74% → 84% |
| 7 | 86% → 78% |
| 8 | 40% → 62% |
| 9 | 48% → 60% |

The existing Cosmos-rollout RECAP result is **74.4% (372/500)**, but it used a
different suite/reset protocol; a same-suite comparison is still required.

Artifacts:

- Checkpoint: `results/pi05_libero_spatial_recap_teacher12k_self_n16/teacher12k_self_rollout_n16/seed_42/pi05_libero_spatial_recap_teacher12k_self_seed_42/checkpoints/global_step_2544/actor/model_state_dict/full_weights.pt`
- Trajectories: `results/pi05_libero_spatial_recap_teacher12k_self_eval/trajectories/`
