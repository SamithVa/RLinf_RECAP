# CoEva LIBERO-10 RECAP: Evo Target Fix

Date: 2026-09-16

## Purpose

Test whether the prior self-rollout RECAP result improves when value targets
use Evo-RL's task-relative failure penalty instead of globally normalizing a
fixed terminal reward of -300. The existing exact-rank result (64.2%) is
preserved in commit `79f7fbc4`.

## Change

For task maximum length `M`, frame `t`, and failure coefficient `c=1`:

```text
G_t = clip(-(remaining_steps + failed * M * c) / (M + M * c), -1, 0)
r_t = G_t - G_(t+1), with terminal r_t = G_t
A_t = sum(r_t ... r_(t+15)) + V_(t+16) - V_t
```

Cosmos values are calibrated per task on training episodes. All successful
frames remain positive; failed training frames use deterministic exact ranking
of the top 40%. The source rollouts, Cosmos cache, selected 371-episode cohort,
action chunk 16, model checkpoint, batch size, and 5,595-step budget are
unchanged.

## Audit

- Sidecars: 500 episodes, 187,504 frames, tag
  `recap_n16_evo_cfail1_q40_exact`.
- Training cohort: 371 episodes (297 success, 74 failure), 119,392 frames.
- Every task selects exactly `ceil(0.4 * failed_training_frames)` failed frames.
- Task 6 episode 10360 terminal advantage changes from `+0.0136` to `-0.1048`.
- Task 2 episode 10045 terminal advantage changes from `+0.0653` to `+0.0042`;
  most of its final 16-frame window is now negative.

The remaining thresholds are all `-0.0151515`. This is expected from long
isotonic plateaus plus the constant 16-step time cost (`-16/1056`); exact rank
tie-breaking is still necessary. Therefore this run isolates target
construction and does not claim to solve value-model resolution.

## Artifacts and status

- Manifest:
  `datasets/derived/pi05_coeva_libero10_self_recap/advantages/manifest_recap_n16_evo_cfail1_q40_exact.json`
- Diagnostic videos:
  `results/pi05_coeva_libero10_self_recap_advantage_video_compare/evo_task_relative/`
- Training config:
  `examples/sft/config/pi05_coeva_libero10_recap_self_evo.yaml`

Training was launched on GPUs 0-3 when they briefly became free. A separate
`Ctrl-World` job then started on the same four GPUs and occupied about 62 GiB
per device. RECAP optimizer initialization consequently ran out of memory
before step 1; container `pi05-coeva-libero10-self-recap-evo` exited with code
255 and produced no checkpoint. The run remains ready to retry when four GPUs
are exclusively available.
