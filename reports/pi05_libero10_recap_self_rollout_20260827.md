# PI0.5 LIBERO-10: RECAP with Self vs. Cosmos Rollouts

Date: 2026-08-27
Updated: 2026-09-01

## Purpose

Test whether RECAP improves a future-conditioned PI0.5 policy, and whether
RECAP benefits more from the policy's own rollout distribution or from Cosmos
Policy rollouts.

Both RECAP arms start from the same expert-SFT checkpoint:

```text
results/pi05_libero10_expert_sft_from_teacher12k_v2/seed_42/
pi05_libero10_expert_sft_from_teacher12k_seed_42/checkpoints/global_step_8000/
actor/model_state_dict/full_weights.pt
```

This checkpoint was initialized from `pi05_few_shot_teacher_12k` and then
trained on LIBERO-10 expert demonstrations with the cached Cosmos 16-step
future latent and value as conditions.

## Experiment

| Arm | RECAP data | Initialization |
| --- | --- | --- |
| SFT baseline | None | Expert-SFT step 8000 |
| Self-rollout RECAP | Baseline policy's own rollouts | Expert-SFT step 8000 |
| Cosmos-rollout RECAP | Existing Cosmos Policy rollouts | Expert-SFT step 8000 |

Keep the model, optimizer, update count, action chunk 16, Cosmos checkpoint,
RECAP labels, and evaluation trials identical between the two RECAP arms.
Evaluate on seeds not used for cohort selection or RECAP training.

## Baseline rollout

The SFT baseline was evaluated with seed 195 for 50 trials per LIBERO-10 task.
Intervention was disabled, so all executed actions came from PI0.5. The run
took 4,306 seconds and saved all 500 trajectories (181,376 frames).

| Task | SFT self rollout | Existing Cosmos rollout |
| --- | ---: | ---: |
| 0 | 42/50 (84%) | 38/50 (76%) |
| 1 | 39/50 (78%) | 46/50 (92%) |
| 2 | 30/50 (60%) | 39/50 (78%) |
| 3 | 44/50 (88%) | 30/50 (60%) |
| 4 | 28/50 (56%) | 37/50 (74%) |
| 5 | 42/50 (84%) | 36/50 (72%) |
| 6 | 34/50 (68%) | 39/50 (78%) |
| 7 | 31/50 (62%) | 45/50 (90%) |
| 8 | 15/50 (30%) | 31/50 (62%) |
| 9 | 25/50 (50%) | 35/50 (70%) |
| **Overall** | **330/500 (66.0%)** | **376/500 (75.2%)** |

## Fair matched cohort

Select the same number of episodes from both sources in every `(task,
success/failure)` cell using seed 42. The resulting locked cohort contains:

- 406 episodes per source;
- 306 successful and 100 failed episodes per source;
- 138,496 self-rollout frames and 110,660 Cosmos-rollout frames.

The sources have equal task/outcome episode counts but different episode
lengths. Use the same optimizer-update count for both training arms rather than
the same epoch count.

## Artifacts and status

- baseline evaluation and raw rollouts:
  `results/pi05_libero10_expert_latent_value_sft_step8000_eval`;
- locked cohort manifest:
  `datasets/derived/pi05_libero10_recap_sftstep8000_matched_v1/cohort_manifest.json`;
- materialized matched self-rollout source:
  `datasets/derived/pi05_libero10_recap_sftstep8000_matched_v1/teacher_source`;
- matched self-rollout future-latent/value cache:
  `datasets/derived/pi05_libero10_recap_sftstep8000_matched_v1/self_rollout_cache`;
- matched self-rollout RECAP advantages:
  `datasets/derived/pi05_libero10_recap_sftstep8000_matched_v1/self_rollout_advantages/recap_n16_q40_fail300`;
- value/advantage videos and previews:
  `results/pi05_libero10_sftstep8000_self_rollout_value_advantage_n16_videos`;
- cache logs:
  `logs/cosmos_recap/pi05_libero10_sftstep8000_self_rollout_cache`;
- existing Cosmos inventory:
  `reports/cosmos_recap_phase1_20260810/rollout_cache_libero10_inventory.json`.

The self-rollout cache is complete for all 406 episodes and 138,496 frames. It
stores a 16-step Cosmos future visual latent, normalized value, and raw value
for every selected frame. RECAP advantages use lookahead 16, positive fraction
0.4, failure reward -300, and StarVLA labeling. Twenty representative videos
cover one successful and one failed episode per task. The online Cosmos queries
used during evaluation were transient and are not used as this training cache.

## RECAP training

Training started on 2026-09-06. Both arms use only GPUs 0-3 and run
sequentially on the same hardware: self rollout first, followed by Cosmos
rollout. Each arm uses 5,000 optimizer updates, micro-batch 16 per GPU, global
batch 64, no gradient accumulation, and saves only its final checkpoint. This
corresponds to approximately 2.31 self-rollout passes and 2.89 Cosmos-rollout
passes.

- output: `results/pi05_libero10_recap_sftstep8000_matched_n16_mb16_5k_v1`;
- logs: `logs/cosmos_recap/pi05_recap_sftstep8000_matched_n16_mb16_5k_v1`.

## Measurement

Evaluate all three arms with the same 50 trials per task and report overall and
per-task success, improvement over the 66.0% SFT baseline, and the difference
between self-rollout and Cosmos-rollout RECAP.
