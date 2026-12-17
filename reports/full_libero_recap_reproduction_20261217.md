# Four-suite LIBERO RECAP reproduction

Completed on December 17, 2026, using source commit
`30fa49e49a5fd10887283dae37ca7f4a539b3add`. The run used the fixed cohort of
1,000 training and 80 validation trajectories, containing 207,727 training
frames. Training used eight NVIDIA H20 GPUs, a global batch of 64, and 22,835
optimizer updates. [Repository recipe](../FULL_LIBERO_RECAP.md)

The final checkpoint was evaluated with seeds 195, 196, and 197. Each suite
ran 50 ordered resets for each of ten tasks. Worker logs accounted for all
6,000 episodes and agreed with the per-task counts in the 12 native results.
[Per-task counts and renderers](full_libero_recap_reproduction_20261217.csv)

| Suite | Seed 195 successes | Seed 196 successes | Seed 197 successes | Successes / episodes | Success rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| LIBERO-Spatial | 403 | 408 | 393 | 1,204 / 1,500 | 80.27% |
| LIBERO-Object | 461 | 451 | 457 | 1,369 / 1,500 | 91.27% |
| LIBERO-Goal | 387 | 403 | 402 | 1,192 / 1,500 | 79.47% |
| LIBERO-10 | 291 | 296 | 295 | 882 / 1,500 | 58.80% |
| Overall | 1,542 | 1,558 | 1,547 | 4,647 / 6,000 | **77.45%** |

The recipe reports 79.7% for its corresponding 22,835-update run. The overall
rate here is 2.25 percentage points lower. [Published result](../FULL_LIBERO_RECAP.md#results)

## Runtime and evaluation changes

- Spatial and Object collection used MuJoCo 3.9.0 with EGL. Goal and LIBERO-10
  collection used MuJoCo 3.3.7 with EGL after camera readback failures.
- All final evaluations used MuJoCo 3.3.7 and CUDA policy inference. Goal at
  seeds 195 and 196 and LIBERO-10 at seed 195 used OSMesa camera rendering
  after EGL readback failures. The renderer is recorded for each result.
- With 32 environments, the evaluator allowed 16 waves per suite to cover
  all 500 resets. It aligned each wave to a 16-step action chunk and retained
  the per-episode limits of 240, 280, 320, and 512 steps for Spatial, Object,
  Goal, and LIBERO-10, respectively.
- The evaluator used shorter Ray temporary paths to fit the Unix socket
  path limit. Completed results were reused when evaluations resumed or ran
  on a different GPU node.
