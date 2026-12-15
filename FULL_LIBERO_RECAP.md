# RECAP for π0.5 on all four LIBERO suites

This is the four-suite experiment: LIBERO-Spatial, LIBERO-Object, LIBERO-Goal,
and LIBERO-10, trained and evaluated together. It is a different run from the
LIBERO-10 Cosmos-HIL teacher in [README.md](README.md).

The policy that collects the data, and the policy RECAP is initialized from,
is the same checkpoint:
[`THU-SIGS-EILAB/Pi05_few_shot_libero_16_steering_zv`](https://huggingface.co/THU-SIGS-EILAB/Pi05_few_shot_libero_16_steering_zv)
at `global_step_20000`. Training does not use Cosmos. At test time Z and V
stay off and the prompt carries `Advantage: positive`.

The finished 1,000-episode teacher, at 22,835 updates, scores **79.7%**
success over 2,000 episodes (4 suites × 500), mean of evaluation seeds
195 / 196 / 197. The same protocol scores the starting policy at **76.7%**.
The gain is on Spatial, Object, and Goal. LIBERO-10 is slightly lower than
the starting policy. Numbers are in [Results](#results).

```
 few-shot π0.5, step 20000 (Z/V off at test time, ~76.7%)
   │  1. self-rollout on all 4 suites, both successes and failures
   ▼
 rollout HDF5s (560, then 1,000 training episodes)
   │  2. frozen SigLIP features from this same checkpoint (both cameras)
   ▼
 2304-d frame features
   │  3. cross-fit a return critic per task; label the top 30% of
   │     advantages positive
   ▼
 RECAP labels
   │  4. SFT on π0.5 with the prompt suffix "Advantage: positive"
   │     (10% of positive frames stay on the plain prompt)
   ▼
 RECAP teacher, evaluated with that suffix and no Cosmos
```

The driver scripts live next to the run records:

| Stage | 560-episode run | 1,000-episode run |
|---|---|---|
| Paths | `results/full_libero_recap140/settings.py` | `results/full_libero_recap1000/settings.py` |
| Cohort | `results/full_libero_recap140/inventory.py` | `results/full_libero_recap1000/inventory.py` |
| Rollouts | `results/full_libero_selfroll_8k/collect.py` | `results/full_libero_recap1000/collect.py` |
| Features | `results/full_libero_recap140/features.py` | `results/full_libero_recap1000/features.py` |
| Labels | `results/full_libero_recap140/label.py` | `results/full_libero_recap1000/label.py` |
| Train + eval | `results/full_libero_recap140/experiment.py` | `results/full_libero_recap1000/run.py` |

Episode files, features, critics, labels, and training checkpoints are not in
git. The scripts write them under `/data21/qianb2608/rlinf_local_data/`.
Change `data` in each `settings.py` before rerunning on another machine.

---

## Checkpoints

Two Hugging Face repos hold the policies this experiment starts from. Both
were checked against the Hub on 2026-12-16. The same repository names are not
on ModelScope (`THU-SIGS-EILAB` and `samithva` both return "record not found"
for these model ids). The ModelScope dataset
[`samithva/cycle_2_rollouts`](https://www.modelscope.ai/datasets/samithva/cycle_2_rollouts)
belongs to the LIBERO-10 recipe in [README.md](README.md). Do not train this
four-suite run on it.

In mainland China, set `HF_ENDPOINT=https://hf-mirror.com` before downloading.

### The checkpoint this run uses

| | |
|---|---|
| Repo | [`THU-SIGS-EILAB/Pi05_few_shot_libero_16_steering_zv`](https://huggingface.co/THU-SIGS-EILAB/Pi05_few_shot_libero_16_steering_zv) |
| Revision | `62b34a983d9c50c15d6ae9e97664e11f62e70eb0` |
| Directory | `global_step_20000/` |
| Weights | `actor/model_state_dict/full_weights.pt` (8,575,599,741 bytes) |
| SHA-256 | `3db9c0890c4e10f2d883360c58ba73171e17146aa2a1bd292312c631338139e6` |
| Norm stats | `physical-intelligence/libero/norm_stats.json` |
| What it is | π0.5 (`pi05_libero`), action chunk 16, all four suites, few-shot SFT plus the World-Pilot Z/V steering modules (E3+). Ten checkpoints, every 2,000 steps from 2,000 to 20,000. |

This experiment loads `global_step_20000` and then turns Z and V off. Steering
weights stay in the file, but `use_latent_steering`, `use_value_steering`, and
`use_action_steering` are all false for rollout, training, and evaluation.
The published eval inside that repo (seed 42, Z/V on) is a different number
from the baseline below.

```bash
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
huggingface-cli download THU-SIGS-EILAB/Pi05_few_shot_libero_16_steering_zv \
  --revision 62b34a983d9c50c15d6ae9e97664e11f62e70eb0 \
  --include "global_step_20000/*" "rlinf_model_config.yaml" \
  --local-dir checkpoints/Pi05_few_shot_libero_16_steering_zv
```

Point the collectors and the trainer at

`checkpoints/Pi05_few_shot_libero_16_steering_zv/global_step_20000`

and at

`.../global_step_20000/physical-intelligence/libero/norm_stats.json`.

The recorded run resolves these through
`results/object_critic_ablation/full500/start/resolved.yaml`
(`runner.ckpt_path` and `rollout.model.model_path`). That file is the
`--base-config` in spirit: every later script reads the checkpoint path out
of it. If you move the weights, edit that YAML, or edit `settings.py` where
it points at `prior`.

### The earlier few-shot checkpoints

[`THU-SIGS-EILAB/Pi05_few_shot_libero`](https://huggingface.co/THU-SIGS-EILAB/Pi05_few_shot_libero)
at revision `91965fab2c6360a9857c62306d5f132e93177d16` is the four-suite
few-shot SFT run before Z/V steering was added. It has the same ten steps
(`global_step_2000` through `global_step_20000`), each with
`full_weights.pt` (8,526,557,589 bytes), LIBERO norm stats, and a four-suite
eval. `global_step_12000` has SHA-256
`8655e502cc687d1ef3fa4d3229af7e17c6b652c3cb6d8952c801772e63a1fb48`.

The 1,000-episode RECAP teacher was not initialized from this repo. Use it
when you want to restart RECAP from a few-shot checkpoint that has no
steering modules, or when you want an earlier step than 20,000. Download one
step the same way, with
`--include "global_step_12000/*"` (or whichever step).

Each `full_weights.pt` is a full RLinf native state dict. These checkpoints
use a 16-step action horizon. Upstream RLinf's `pi05_libero` default is 10,
so keep `action_horizon: 16` and `num_action_chunks: 16` when loading them
elsewhere.

### Cosmos weights, only if you collect HIL data

The completed teachers above do not call Cosmos. The follow-up collector in
`results/full_libero_recap1000_cosmos_hil/` does. It needs the same two
checkpoints as the LIBERO-10 recipe:

| Local path | Hugging Face |
|---|---|
| `checkpoints/Cosmos-Policy-LIBERO-Predict2-2B/` | [`nvidia/Cosmos-Policy-LIBERO-Predict2-2B`](https://huggingface.co/nvidia/Cosmos-Policy-LIBERO-Predict2-2B) @ `cb689ec0e3347c13667d70a78a3447388f5c3bb8` |
| `checkpoints/Cosmos-Predict2-2B-Video2World/tokenizer/tokenizer.pth` | tokenizer from [`nvidia/Cosmos-Predict2-2B-Video2World`](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Video2World) |

---

## What was trained

Two nested cohorts, both from the same step-20000 policy, both covering all
40 tasks (10 per suite).

**560 episodes** (`results/full_libero_recap140`). 14 training resets per
task. For Spatial, Goal, and LIBERO-10 the 14 resets are a seed-42 sample of
16 collected trials. LIBERO-Object reuses the earlier
`results/object_selfroll_2k` rollouts. Trials 36 and 37 of every task are
kept for the critic's validation fold and are not trained on. 114,227
training frames.

| Suite | Episodes | Successes | Failures | Frames | Horizon |
|---|---:|---:|---:|---:|---:|
| libero_spatial | 140 | 112 | 28 | 19,320 | 240 |
| libero_object | 140 | 125 | 15 | 21,313 | 280 |
| libero_goal | 140 | 109 | 31 | 21,925 | 320 |
| libero_10 | 140 | 83 | 57 | 51,669 | 512 |
| **Total** | **560** | **429** | **131** | **114,227** | |

**1,000 episodes** (`results/full_libero_recap1000`). This keeps those 14
resets and adds 11 more per task, so every task has 25 distinct training
resets (`trial < 36`). The extra Spatial, Goal, and LIBERO-10 episodes were
collected by `results/full_libero_recap1000/collect.py` (trials 16–26). The
extra Object episodes are linked from `object_selfroll_2k`. Trials 36 and 37
stay validation-only. 203,719 training frames. Manifests:
`manifest.json` (1,080 episodes including validation), `small.json` (the
1,000 training episodes the loader reads), `cohorts.json`.

| Suite | Episodes | Successes | Frames |
|---|---:|---:|---:|
| libero_spatial | 250 | 205 | 33,555 |
| libero_object | 250 | 226 | 37,731 |
| libero_goal | 250 | 193 | 39,462 |
| libero_10 | 250 | 145 | 92,971 |
| **Total** | **1,000** | **769** | **203,719** |

Evaluation always uses 50 fixed resets per task (trials 0–49). Trials 0–35
overlap the training resets. The `uncollected100` column is trials 40–49
only: 100 episodes per suite, 400 across suites, none of which were trained
on.

---

## 0. Setup

Source `logs/setup/env.sh` before every stage. It sets `REPO_PATH`, the RLinf
virtualenv, `PYTHONPATH`, `LIBERO_CONFIG_PATH`, `MUJOCO_GL=egl`, and
`PYOPENGL_PLATFORM=egl`.

Hardware for the recorded run: 8 GPUs. Training uses all 8
(`actor.micro_batch_size: 8`, `actor.global_batch_size: 64`). Feature
extraction and critic fitting are one process per GPU. Collection of the
extra 11 resets used 2 GPUs per suite for Spatial, Goal, and LIBERO-10
(`results/full_libero_recap1000/collect.sh`). Evaluation runs the four suites
at once on GPU pairs `6,7` / `4,5` / `2,3` / `0,1`
(`results/full_libero_recap140/longer_training/cfg_sweep/multi_seed/run.py`).

Run one RLinf job per host. A second job attaches to the same Ray instance,
and the first process to exit tears the other one down. The scripts set
`RAY_ADDRESS=local` and a private `RAY_TMPDIR` so a leftover cluster is not
reused. Do not `ray stop` on a shared account.

---

## Stage 1 — Self-rollout

The step-20000 policy acts in LIBERO. There is no Cosmos takeover in this
cohort. Every episode is one HDF5 file:

`episode_data--suite=<suite>--selfroll<seed>--task=<task>--ep=<id>--success=<True|False>--regen_demo.hdf5`

Datasets inside the file: `primary_images_jpeg`, `wrist_images_jpeg` (variable-length JPEG), `proprio` `(T, 9)`, `actions` `(T, 7)`. Attributes record
`task_description`, `success`, `trial_id`, `policy_seed`, `repeat`,
`checkpoint`, `image_orientation=openpi`, and
`action_representation=cosmos_signed_minus1_plus1`. A failure is kept only
when it ran to the suite horizon. A success can be shorter.

`results/full_libero_recap1000/collect.py` is the collector for the extra
resets (trials 16–26). It loads the policy from `prior/resolved.yaml`, steps
all 10 tasks of one suite in one vectorized env, and chunks actions by 16.
Policy seed is `912000 + 1000 * suite_index + trial`.

```bash
source logs/setup/env.sh
bash results/full_libero_recap1000/collect.sh
```

Then build the cohort. This hardlinks the 560-episode files plus the new
ones, and checks the checkpoint path, gripper convention, and frame counts:

```bash
python results/full_libero_recap1000/inventory.py
```

Expected printout is `cohorts.json`: 250 episodes per suite, 1,000 training
episodes, 203,719 frames.

The 560-episode cohort is the same idea with a smaller draw:

```bash
python results/full_libero_recap140/inventory.py
```

That expects 140 episodes per suite and 114,227 frames. Its source rollouts
already have to be on disk under `full_libero_selfroll_8k` (and
`object_selfroll_2k` for Object).

---

## Stage 2 — SigLIP features

RECAP here does not use Cosmos values. The advantage critic reads frozen
visual features from the same step-20000 checkpoint: the PaliGemma SigLIP
tower (`paligemma_with_expert.paligemma.model.vision_tower`), both cameras,
224×224, mean-pooled, concatenated to 2304 dimensions, stored as float16.

```bash
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  results/full_libero_recap1000/features.py
```

One `.npy` per episode under `$data/features/`. The script skips files that
already exist, and `inventory.py` hardlinks features that were computed for
the 560-episode run. Rank 0 prints one line per episode it writes.

---

## Stage 3 — Return critic and RECAP labels

`results/full_libero_recap1000/label.py`, one GPU shard per task (40 tasks,
8 GPUs).

For each task:

1. Frame target (the thing the critic regresses), with `H` the suite horizon
   and `n` the episode length:

   `y(t) = -( (n - t) + H * [failure] ) / (2 H)`

   Time costs the same as a fraction of the horizon. A failure adds one extra
   horizon of cost. The last saved frame is the state before the last action,
   which is why the remaining-time term counts down from `n` to `1`.

2. Three folds by `trial % 3`. Each fold fits an MLP
   `2304 → 128 → LayerNorm → GELU → Dropout(0.15) → 201` on the other two
   folds (AdamW, lr 5e-4, 600 steps, batch 256). The 201-way head is a
   histogram over `[-1, 0]`; the value is the expected bin center. The critic
   that labels a reset never trained on that reset.

3. Advantage, lookahead `L = min(50, n - t)`:

   `A(t) = V(t+L) - V(t) - L / (2 H)`

   If `t+L` runs past the end, `V` is replaced by `0` on a success and by
   `-0.5` on a failure.

4. Labels: within the task, the exact top 30% of training-frame advantages
   are positive (`make_exact_top_fraction_labels`, `positive_fraction=0.3`).
   Ties are broken so the positive count is exact. Successful and failed
   episodes share one ranking. There is no "all frames of a success are
   positive" rule.

5. Trials 36 and 37 are scored by the average of the three folds and logged
   as validation MAE and outcome AUC. They are not written into the training
   sidecars.

Sidecars go to `$data/advantages/small/<suite>/<episode>.cosmos-advantage.hdf5`
with datasets `advantage` (0/1) and `advantage_continuous`. The training tag
is `small`.

```bash
python -m torch.distributed.run --standalone --nproc-per-node=8 \
  results/full_libero_recap1000/label.py
```

`results/full_libero_recap1000/pipeline.sh` runs inventory, then features,
then labels, then training. It touches `labels_complete` so a rerun skips
the GPU stages.

---

## Stage 4 — Train

Trainer: `examples/sft/train_pi05_libero10_recap_matrix.py`.
The 1,000-episode config that was actually launched is
`results/full_libero_recap1000/train.yaml`. `run.py` regenerates it from the
560-episode config and then trains.

What the YAML fixes:

| Knob | Value |
|---|---|
| Init | step-20000 steering checkpoint, all weights trained (`train_expert_only: false`) |
| Z / V / action steering | off |
| Condition dropout | off (`condition_dropout_mode: none`) |
| RECAP CFG | on. Positive frames get the suffix `Advantage: positive`. `recap_unconditional_prob: 0.1` leaves 10% of positive frames on the plain task prompt |
| Actions | loader converts Cosmos signed gripper to OpenPI (`action_representation: cosmos_signed_minus1_plus1`) |
| Data | `suite: all`, manifest `small.json`, tag `small`, 1,000 episodes, 203,719 frames |
| Batch | global 64 = 8 GPUs × micro-batch 8 |
| Optimizer | AdamW, lr 2.5e-5, 204 warmup steps, then constant |
| Seed | 42 |

Two checkpoints, chosen so the 1,000-episode run can be compared with the
560-episode teacher on equal footing:

| Checkpoint | Steps | Why |
|---|---:|---|
| Matched updates | 12,804 | Same optimizer-step count as the 560-episode teacher |
| Matched exposure | 22,835 | `round(12804 * 203719 / 114227)`. Same number of passes over the data as that teacher |

`save_interval` is 4,268, so the run also writes 4,268 / 8,536 / 17,072 along
the way. The two steps above are the ones that were evaluated.

```bash
source logs/setup/env.sh
cd "$REPO_PATH"
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RAY_ADDRESS=local RAY_TMPDIR=/tmp/r1000train
python examples/sft/train_pi05_libero10_recap_matrix.py \
  --config-path results/full_libero_recap1000 \
  --config-name train \
  hydra.run.dir=results/full_libero_recap1000/hydra
```

Or run the whole recorded sequence, which waits until 8 GPUs have ≥50 GB
free and then trains only the missing steps:

```bash
bash results/full_libero_recap1000/pipeline.sh
```

Weights land at

`$data/training/seed_42/full_libero_recap1000_seed_42/checkpoints/global_step_<N>/actor/model_state_dict/full_weights.pt`.

A checkpoint counts as complete only when `full_weights.pt` is larger than
8 GB and `actor/dcp_checkpoint/.metadata` exists. Resume with
`runner.resume_dir` set to the `global_step_<N>` directory (the parent of
`actor/`).

The 560-episode teacher is `results/full_libero_recap140/experiment.py`.
It trains `small_recap` for `2 * 2134 = 4268` steps from the same
initialization, with the same CFG settings, then evaluates. A later sweep
(`results/full_libero_recap140/longer_training/`) continued that run to
8,536 and 12,804 steps. Step 12,804 of that run is the `recap560` column in
the table below.

---

## Stage 5 — Evaluate

Each suite is evaluated on its own: 10 tasks × 50 trials, ordered fixed
resets, episode horizon from the table above, seed passed as
`runner.eval_seed`. Z and V stay off. `recap_guidance_scale` is **1.0**, so
the action is the positive-prompt branch only
(`(1 - 1) * plain + 1 * positive`). The plain-prompt branch is still what
the 10% unconditional dropout trained.

`results/full_libero_recap1000/run.py` writes one eval config per suite under
`results/full_libero_recap1000/eval_templates/step<N>/<suite>/config.yaml`
and launches them through
`results/full_libero_recap140/longer_training/cfg_sweep/multi_seed/run.py`.
GPU pairs are Spatial `6,7`, Object `4,5`, Goal `2,3`, LIBERO-10 `0,1`.
Seeds 195, 196, 197. A finished suite writes `eval_result.json` with
`status: passed`, `num_trajectories: 500`, and per-task
`task_XX/num_successes`.

To score one suite of one checkpoint by hand:

```bash
source logs/setup/env.sh
python evaluations/eval_pi05_libero10_world_pilot.py \
  --config-path results/full_libero_recap1000/eval_templates/step22835/libero_spatial \
  --config-name config \
  runner.eval_seed=195 \
  hydra.run.dir=results/full_libero_recap1000/eval/195/step22835/libero_spatial/hydra
```

Change `experiment.suite`, `env.eval.task_suite_name`, the horizon, and the
GPU pair together. Keep the reset order, the 50 trials, the pipeline, and
the seed fixed when you compare checkpoints. `run.py` rebuilds
`summary.json` while evals are in flight. `full2000` is all 2,000 episodes.
`uncollected400` is trials 40–49 of every task.

---

## Results

3 seeds × 500 episodes per suite. "Baseline" is step 20000 with Z/V off and
the positive-prompt scale at 0 (plain prompt). "560-ep" is that data trained
for 12,804 steps. "1,000-ep" is the larger cohort.

Mean success on all 2,000 episodes:

| Policy | Steps | Success | vs baseline | vs 560-ep |
|---|---:|---:|---:|---:|
| Baseline, step 20000 | 0 | 76.7% | | |
| 1,000-ep, matched updates | 12,804 | 73.5% (sd 0.43) | −3.3 pp | −3.7 pp |
| 560-ep teacher | 12,804 | 77.2% | +0.5 pp | |
| **1,000-ep, matched exposure** | **22,835** | **79.7% (sd 0.48)** | **+3.0 pp** | **+2.6 pp** |

Per suite at step 22,835 (mean of 3 seeds, 500 episodes):

| Suite | Baseline | 560-ep @ 12804 | **1,000-ep @ 22835** |
|---|---:|---:|---:|
| libero_spatial | 81.9 | 87.1 | **87.3** |
| libero_object | 89.7 | 88.1 | **94.0** |
| libero_goal | 75.3 | 78.7 | **80.8** |
| libero_10 | 59.9 | 54.9 | 56.8 |

Held-out resets only (trials 40–49, 400 episodes, step 22,835): **79.4%**,
+3.6 pp over the baseline's 75.8% on those same resets. Spatial 87.7 vs
80.3, Object 94.7 vs 88.7, Goal 82.0 vs 76.3, LIBERO-10 53.3 vs 58.0.

Reading the table:

- Matching the step count and ignoring the extra data makes the 1,000-episode
  run worse (73.5%). The data has to be seen about as many times as the
  560-episode teacher saw its data.
- The extra 11 resets per task are what move Object from 88.1% to 94.0% and
  Goal from 78.7% to 80.8%. Spatial was already near its plateau at 560
  episodes.
- LIBERO-10 does not follow the other three. Both RECAP teachers sit below
  the step-20000 policy there (56.8% and 54.9% vs 59.9%). A gain on the
  2,000-episode average can hide that.

The 560-episode sweep on seed 195 alone
(`results/full_libero_recap140/longer_training/summary.json`), against a
1,539/2,000 baseline:

| Steps | Successes / 2000 | Paired p vs baseline |
|---:|---:|---:|
| 4,268 | 1,468 (73.4%) | 0.003 (worse) |
| 8,536 | 1,497 (74.9%) | 0.080 |
| 12,804 | 1,540 (77.0%) | 1.0 (tied) |

Seed 195 is noisy. The 3-seed numbers above are the ones to cite.

`summary.json` also stores, for every suite and seed, how many resets the
new policy gained and lost against each control, and the paired exact
binomial p-value on those discordant resets.

---

## Continuing the experiment

The held-out trials and the LIBERO-10 regression are the open parts.

- **More resets.** `inventory.py` for the 1,000-episode run is written to
  add trials until each task has 25 training resets. To go past that, extend
  the trial list in `collect.py` (`range(16, 27)` today) and the selection
  in `inventory.py`, then rerun features and labels. Labels are per task, so
  a new cohort needs a new advantage directory. Do not reuse `advantages/small`
  after the episode list changes.
- **An earlier initialization.** Swap `global_step_20000` for another step in
  `Pi05_few_shot_libero_16_steering_zv`, or for a step in
  `Pi05_few_shot_libero` if you want no steering modules in the file. Features
  must be recomputed, because stage 2 reads the vision tower out of whatever
  checkpoint `resolved.yaml` points at. Labels depend on those features.
- **LIBERO-10 only.** The suite is mixed into one manifest (`suite: all`).
  Training a LIBERO-10-only slice means a new manifest and a new
  `expected_episode_count` / `expected_frame_count`. Evaluate it with the
  `libero_10` template, horizon 512.
- **Cosmos in the loop.** `results/full_libero_recap1000_cosmos_hil/` is a
  separate collector. It rolls out the same step-20000 policy on the same
  1,000-episode manifest, but Cosmos-Policy takes over when its value drops
  0.15 below the student's peak for 2 consecutive chunks, rewinds to that
  peak, and retries failures. That data is not what the 79.7% teacher was
  trained on. Training on it is a new run: new features, new labels, new
  output directory.

When you compare any new checkpoint, keep seed, reset order, horizon,
environment count, and GPU placement equal to the template you copy, and
report both `full2000` and `uncollected400`.

---

## Pitfalls

- **Two READMEs.** [README.md](README.md) is LIBERO-10 with Cosmos-HIL
  rollouts and a Cosmos Z/V cache. This file is four suites, self-rollouts,
  and a learned return critic. The manifests are not interchangeable.
- **Collection success is not the baseline.** The baseline is the
  stage-5 evaluation of step 20000 (76.7% over 2,000 episodes). The fraction
  of successful training episodes (769/1,000) uses different resets and is
  not a policy score.
- **Gripper convention.** Files store Cosmos signed gripper actions in
  `[-1, 1]`. The loader converts them. Leave
  `action_representation: cosmos_signed_minus1_plus1` in the data config.
- **Action horizon 16.** Set it explicitly. The default `pi05_libero` horizon
  in upstream RLinf is 10.
- **NFS.** The recorded training read HDF5 from node-local disk
  (`/data21/...`). Copy `source/` and `advantages/` locally if the data
  directory is on NFS.
- **Checkpoint completeness.** A `full_weights.pt` without
  `dcp_checkpoint/.metadata` will not resume. `run.py` ignores those
  directories.
- **One Ray job per host.** See [Setup](#0-setup).
