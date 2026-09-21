# CoEva LIBERO-10 RECAP: Self vs Cosmos Rollout Source

Date: 2026-09-21

## Question

Does RECAP trained on CoEva's own rollouts outperform RECAP trained on
Cosmos-Policy rollouts when task-level success/failure counts, initialization,
conditioning, optimizer updates, and evaluation are matched?

## Protocol

- Initialization: `checkpoints/coeva`.
- Cohort: 353 episodes per source, with 283 successes and 70 failures.
- Each LIBERO-10 task has identical success/failure counts across sources.
- Cached condition: Cosmos future latent and value, chunk 16, seed 42.
- Advantage: 16-step Evo task-relative target, failure coefficient 1, exact
  top-40% failed-frame labels over every selected episode.
- Training: 5,340 updates, global batch 64, four GPUs, training seed 42.
- Evaluation: seeds 195--198, 50 trials per task, fixed ordered reset states,
  online Cosmos future-latent/value conditioning, and CFG scale 1.5.

Per-task matched success/failure episode counts are: `0: 37/5`, `1: 29/4`,
`2: 23/10`, `3: 30/2`, `4: 29/8`, `5: 22/10`, `6: 37/5`,
`7: 40/3`, `8: 17/12`, and `9: 19/11`.

The previous self-rollout checkpoint is not used as the matched arm because its
actual SFT cohort contained calibration-validation failures that were not
included in exact-rank thresholding.

## Results so far

The matched cohort and corrected self-rollout labels are complete and audited:
353 episodes, 113,920 self frames, and exact q40 failed-frame counts for every
task. The Cosmos cohort contains the same task/outcome counts and 96,338
frames. The Cosmos arm has completed training and four-seed evaluation:

| Arm | Seed 195 | Seed 196 | Seed 197 | Seed 198 | Mean |
|---|---:|---:|---:|---:|---:|
| Teacher baseline | 60.8% | 57.0% | 59.4% | 60.8% | 59.5% |
| Existing self-rollout RECAP | 60.4% | 59.8% | 58.8% | 57.4% | 59.1% |
| Matched Cosmos-rollout RECAP | 74.0% | 74.2% | 71.0% | 73.0% | **73.05%** |

The Cosmos arm improves by 13.55 percentage points over the teacher baseline.
Its largest task-level gains are on tasks 2 (+41.0 points), 5 (+37.0 points),
and 9 (+30.5 points); tasks 6 (-3.5 points) and 8 (-3.0 points) regress.

The existing self-rollout result is contextual rather than a controlled source
comparison: that checkpoint used 371 episodes (297 success, 74 failure),
119,392 frames, and 5,595 updates. The prepared matched self arm uses the same
353 task/outcome-matched episodes and 5,340 updates as the Cosmos arm, but has
not yet been trained or evaluated. That arm is required before attributing the
difference solely to rollout source.

Run the stages in order:

```bash
GPU_IDS=0,1,2,3 \
  bash toolkits/cosmos_recap/cache_pi05_coeva_libero10_cosmos_matched_v2.sh

RLINF_RECAP_TRAIN_ACCELERATORS=0-3 \
  bash toolkits/cosmos_recap/train_pi05_coeva_libero10_recap_source_matched_v2.sh

RLINF_RECAP_EVAL_ACCELERATORS=0-3 \
  bash evaluations/run_pi05_coeva_libero10_recap_source_matched_v2.sh
```

The evaluation runner is resumable and accepts `RLINF_RECAP_EVAL_ARMS` to run
only the missing arm. Final source-comparison conclusions should be added only
after the matched self checkpoint passes the complete four-seed contract.
