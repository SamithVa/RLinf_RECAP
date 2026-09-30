# Cycle 2 student self-rollout RECAP (LIBERO-10)

Question: does RECAP improve the Cycle 2 step-80 student when trained on that
student's own trajectories?

The unconditioned student generated 50 trials per task with each of policy
seeds 42 and 43 (1,000 episodes). Both outcomes were saved. From those
rollouts, a deterministic seed-42 selection retained **30 successes and 6
failures per task**: 360 episodes, 300 successful, 60 failed, and 114,976
frames. The exact selected source files are recorded in
`datasets/derived/pi05_coevo_cycle2_self_recap_30s6f/source/materialization_manifest.json`.

The selected episodes retain OpenPI-oriented images, but their recorded
actions are post-adapter LIBERO commands (`-1=open`, `+1=closed`). Training
converts the gripper to OpenPI's binary coordinate (`1=open`, `0=closed`).
Cosmos-Policy supplies future latent and value only; the policy
actions remain the student's own. Use a 16-step Evo task-relative advantage,
failure coefficient 1, and exact top-40% positive labels among failed frames
of each task. The training config is
`examples/sft/config/pi05_coevo_cycle2_self_recap_30s6f.yaml`; it starts from
`checkpoints/coevo_cycle2`, uses global batch 64 on four GPUs, and runs 5,340
updates, matching the Cycle 2 Cosmos-rollout arm's update count.

On 2026-09-28, all 360 Cosmos latent/value caches passed validation, with no
partial or rejected episodes. The advantage manifest passed: lookahead 16,
exact thresholding over all episodes, all successful frames positive, and
1,229 positive frames among the 3,072 failed frames of each task. Training
completed 5,340 updates on GPUs 0–3 with an incorrect action-representation
setting that bypassed gripper conversion. Its seed-195 evaluation was 0/500;
the sweep was stopped and the flawed checkpoint removed. Corrected training
uses the same selected episodes, Cosmos cache, labels, and update count, with
outputs in `results/pi05_coevo_cycle2_self_recap_30s6f_gripper_fixed`.
The corrected 5,340-step run completed on 2026-09-29 on GPUs 0–3; its
resolved config confirms signed-source action conversion and the Cycle 2
starting checkpoint. The previous incorrect checkpoint was permanently
removed; its failed seed-195 evaluation remains for diagnosis.
Evaluation uses seeds 195–198, 50 ordered-reset trials per task, online Cosmos
future-latent/value conditioning, and CFG scale 1.5. The prior Cycle 2 Cosmos
arm used 353 episodes with uneven per-task counts, so its result is not an
exact episode-count-matched comparison to this 360-episode experiment.

The corrected evaluation was launched on 2026-09-29, sequentially across seeds
195–198, using physical GPUs 3, 4, 5, and 7 (container-local GPU ranks 0–3).
Results and per-seed logs are under
`results/pi05_coevo_cycle2_self_recap_30s6f_gripper_fixed_eval/self/`.
The resumable `evaluations/run_pi05_coeva_libero10_recap_source_matched_v2.sh`
runner selects this arm with
`RLINF_RECAP_EVAL_SELF_CONFIG=pi05_coevo_cycle2_self_recap_30s6f` and
`RLINF_RECAP_EVAL_ARMS=self`; it requires 500 trials and nonzero Cosmos queries
before advancing to the next seed.

## Cycle 2 student baseline without latent/value steering

The Cycle 2 student checkpoint (`checkpoints/coevo_cycle2/full_weights.pt`)
was also evaluated on LIBERO-10 with both latent (`z`) steering and value
(`v`) steering disabled. With 50 trials per task (500 total), it achieved
**60.8% success-once** (304/500) and **4.2% success-at-end**. Per-task
success-once rates for tasks 0–9 were **86%, 76%, 28%, 88%, 58%, 44%, 70%,
88%, 36%, and 34%**, respectively. This is the no-steering baseline result;
the evaluation record is
`results/pi05_coevo_cycle2_student_nozv_original_reset/seed_42/eval_result.json`.

The original student evaluation saved with the checkpoint is also recorded in
`checkpoints/coevo_cycle2/evaluation/student_step_80_nozv_eval_result.json`.
It scored **67.2% success-once** (336/500) and **4.0% success-at-end** on
LIBERO-10, with 50 trials per task. Per-task success-once rates for tasks 0–9
were **82%, 92%, 36%, 96%, 72%, 42%, 70%, 90%, 44%, and 48%**. This is a
separate original evaluation from the later 60.8% rerun above; the two records
are retained as distinct results.
