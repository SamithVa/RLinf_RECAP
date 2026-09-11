# PI0.5 LIBERO-10: Self-Rollout RECAP on Teacher-12k

Date: 2026-09-12

## Goal

Test whether RECAP with future visual latent and value conditioning improves the
`pi05_few_shot_teacher_12k` policy when trained only on its own LIBERO-10
self-rollouts.

## Method

- Initialized from the `pi05_few_shot_teacher_12k` checkpoint.
- Collected 320 self-rollout episodes across LIBERO-10, with approximately 20%
  failed episodes.
- Trained on 256 selected episodes: 205 successful and 51 failed, totaling
  88,112 frames.
- Used cached RECAP future-latent/value targets and the corrected LIBERO/OpenPI
  gripper action convention.
- Evaluated with 50 episodes per task, 500 episodes total.

Training configuration:

- Checkpoint:
  `results/pi05_libero10_recap_teacher12k_rollout_20pct_failed/teacher12k_rollout_20pct_failed/seed_42/pi05_libero10_recap_teacher12k_rollout_20pct_failed_seed_42/checkpoints/global_step_2064/actor/model_state_dict/full_weights.pt`
- Self-rollout source:
  `datasets/derived/pi05_libero10_recap_matched_v1/teacher_source`
- Future latent/value cache:
  `datasets/derived/pi05_libero10_recap_matched_v1/teacher_cache`
- RECAP advantages:
  `datasets/derived/pi05_libero10_recap_matched_v1/teacher_advantages`

## Result

| Task | Teacher-12k baseline | RECAP fine-tune | Change |
|---|---:|---:|---:|
| 0 | 50% (25/50) | 58% (29/50) | +8 pp |
| 1 | 68% (34/50) | 70% (35/50) | +2 pp |
| 2 | 52% (26/50) | 82% (41/50) | +30 pp |
| 3 | 78% (39/50) | 84% (42/50) | +6 pp |
| 4 | 12% (6/50) | 40% (20/50) | +28 pp |
| 5 | 38% (19/50) | 48% (24/50) | +10 pp |
| 6 | 50% (25/50) | 68% (34/50) | +18 pp |
| 7 | 44% (22/50) | 76% (38/50) | +32 pp |
| 8 | 8% (4/50) | 20% (10/50) | +12 pp |
| 9 | 28% (14/50) | 46% (23/50) | +18 pp |
| **Overall** | **42.8% (214/500)** | **59.2% (296/500)** | **+16.4 pp** |

RECAP improved the overall success rate from **42.8% to 59.2%**. The largest
gains were on tasks 7, 2, and 4. Task 8 remains the weakest task at 20%.

Evaluation result:

`results/pi05_libero10_recap_teacher12k_self_gripper_fixed_eval/eval_result.json`
