# Cycle 2 self-rollout RECAP with Cosmos-matched episode counts

This arm tests whether Cycle 2 self-rollouts still underperform Cosmos rollouts
when **each task has the same number of successful and failed training
episodes**. It uses the Cycle 2 step-80 checkpoint, the same 5,340 updates,
global batch 64, action chunk/lookahead 16, Evo task-relative advantage, and
CFG setup as the prior Cycle 2 comparison. The self actions use the corrected
LIBERO-to-OpenPI gripper conversion. Cosmos supplies only future latent/value.

The exact Cosmos cohort quotas are in
`datasets/derived/pi05_coeva_libero10_recap_source_matched_v2/cohort_manifest.json`:

| Task | Success | Failure |
|---|---:|---:|
| 0 | 37 | 5 |
| 1 | 29 | 4 |
| 2 | 23 | 10 |
| 3 | 30 | 2 |
| 4 | 29 | 8 |
| 5 | 22 | 10 |
| 6 | 37 | 5 |
| 7 | 40 | 3 |
| 8 | 17 | 12 |
| 9 | 19 | 11 |
| **Total** | **283** | **70** |

The selected self episodes come from the existing Cycle 2 rollout seeds 42 and
43. Materialization records exact source paths in
`datasets/derived/pi05_coevo_cycle2_self_recap_cosmos_matched/source/materialization_manifest.json`.
The matched self cohort has 353 episodes and 115,056 frames.
Selection hashes the parquet shard path; episodes sharing a shard retain their
source traversal order as a tie-break. The saved `selected_episodes` list is
the authoritative cohort. Changing the selection key would require rebuilding
the cache and retraining, so this run preserves the original rule.
The new source directory has a new dataset fingerprint, so its Cosmos cache is
regenerated before advantage labeling and training. Training config:
`examples/sft/config/pi05_coevo_cycle2_self_recap_cosmos_matched.yaml`.
The pipeline can cache on GPUs 1–3 via `CACHE_GPU_IDS=1,2,3`; it waits for all
GPUs 0–3 to be free before starting four-GPU training.
On 2026-09-29, the matched source passed 353-episode and 115,056-frame checks.
The Cosmos cache pipeline started as `wanshan` on GPUs 1–3; its stage log is
`logs/cosmos_recap/pi05_coevo_cycle2_self_recap_cosmos_matched/pipeline.log`.

The prior Cosmos result used 96,338 frames; equal episode counts do not imply
equal frame counts or action quality. Evaluate this arm on seeds 195–198 with
the same 50-trial-per-task protocol before drawing a conclusion.
