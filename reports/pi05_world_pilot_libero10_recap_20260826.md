# PI0.5 World Pilot + RECAP on LIBERO-10

Date: 2026-08-26

## Summary

This experiment adds RECAP as a prompt-level classifier-free guidance (CFG)
condition to the PI0.5 World Pilot policy and evaluates it on all ten LIBERO-10
tasks. The RECAP label is based on frame-level advantage, not the final rollout
success alone:

- all frames from successful trajectories are positive;
- failed trajectories are labeled per task using the highest 40% of advantages
  from failed training trajectories;
- the advantage uses a five-step lookahead, matching the PI0.5 action chunk;
- positive samples use the suffix `Advantage: positive`; there is no negative
  suffix.

The best model remains future-latent + action steering without RECAP (E3), at
91.0%. Adding the current RECAP CFG to E3 gives 74.4%. RECAP alone gives 61.6%,
below the 68.6% baseline. Under this setup, the CFG condition is implemented
and evaluated correctly, but it does not improve policy quality.

## Method

### Cache the Cosmos future condition

This experiment uses the StarVLA v3 joint cache. For every source frame, one
frozen Cosmos-Policy call jointly produces the future visual latent, predicted
action chunk, and scalar value. The cache generator does not decode the future
images because policy training consumes the latent directly.

Required local assets are:

- the `nvidia--LIBERO-Cosmos-Policy` dataset root containing `all_episodes/`;
- the Cosmos-Policy LIBERO Predict2 checkpoint, including
  `libero_dataset_statistics.json` and `libero_t5_embeddings.pkl`;
- the base Cosmos Predict2 tokenizer checkpoint;
- a StarVLA checkout with its `cosmos-policy` environment.

Set the paths and first run a dataset/checkpoint dry run:

```bash
export STARVLA_ROOT=/path/to/starVLA_pi05
export COSMOS_DATASET=/path/to/nvidia--LIBERO-Cosmos-Policy
export COSMOS_POLICY_CHECKPOINT=/path/to/models--nvidia--Cosmos-Policy-LIBERO-Predict2-2B
export COSMOS_CACHE=/path/to/libero_10_cosmos_future_latent_value_cache
export COSMOS_PYTHON="$STARVLA_ROOT/cosmos-policy/.venv/bin/python"

"$COSMOS_PYTHON" \
  "$STARVLA_ROOT/examples/simBenchmarks/LIBERO/train_files/openpi/cache_cosmos_future_visuals.py" \
  --dataset "$COSMOS_DATASET" \
  --checkpoint "$COSMOS_POLICY_CHECKPOINT" \
  --cosmos-repo "$STARVLA_ROOT/cosmos-policy" \
  --output-dir "$COSMOS_CACHE" \
  --suite libero_10 \
  --num-joint-steps 5 \
  --dry-run
```

Generate the complete cache in parallel. `GPU_IDS` may be changed to any set of
free GPUs, and `NUM_GPUS` must equal the number of listed devices.

```bash
cd "$STARVLA_ROOT"
NUM_GPUS=8 \
GPU_IDS=0,1,2,3,4,5,6,7 \
DATASET="$COSMOS_DATASET" \
OUTPUT_DIR="$COSMOS_CACHE" \
CHECKPOINT="$COSMOS_POLICY_CHECKPOINT" \
COSMOS_PYTHON="$COSMOS_PYTHON" \
NUM_JOINT_STEPS=5 \
bash examples/simBenchmarks/LIBERO/train_files/openpi/run_cache_cosmos_libero10.sh
```

The launcher deterministically shards episodes across GPUs. Each episode is
written to a resumable `.partial.hdf5` file and atomically renamed after every
frame is complete. Rerunning the same command validates and skips complete
episodes while continuing partial episodes. Do not use `--overwrite` unless the
cache is intentionally being regenerated.

Each final episode cache uses schema `starvla.cosmos-libero-visual-value.v3`
and contains:

| Field | Shape | Type | Use |
|---|---|---|---|
| `future_visual_latent` | `[T,16,2,28,28]` | float16 | future-latent steering |
| `predicted_action` | `[T,16,7]` | float32 | action steering |
| `value` | `[T]` | float32 | offline RECAP advantage only |
| `sample_seed` | `[T]` | int64 | deterministic provenance |
| `completed` | `[T]` | bool | resume/completeness check |

Point RLinf at this cache with
`RLINF_COSMOS_POLICY_CACHE_DIR="$COSMOS_CACHE"`. The RLinf-native
`cache_cosmos_rollouts.py` stores future latent and value but not the predicted
action chunk; it is sufficient for RECAP-only preprocessing, but not for the
E2/E3/E4 action-steering comparison.

After caching, generate and validate the frame-aligned RECAP sidecars:

```bash
export RLINF_PYTHON_BIN=/path/to/RLinf/.venv/bin/python

"$RLINF_PYTHON_BIN" toolkits/cosmos_recap/compute_recap_advantages.py \
  --source-dir "$COSMOS_DATASET/all_episodes" \
  --cache-dir "$COSMOS_CACHE" \
  --output-dir datasets/derived/cosmos_recap/advantages \
  --tag recap_n5_q40_fail300 \
  --suite libero_10 \
  --lookahead 5 \
  --gamma 1.0 \
  --failure-reward -300 \
  --positive-fraction 0.4 \
  --label-rule starvla \
  --threshold-tie-policy exact \
  --validation-fraction 0.2 \
  --seed 42
```

This command validates the source/cache identity, schema, frame counts,
completion mask, shapes, and finite values before writing the advantage
sidecars and calibration manifest.

### Data and advantage labels

The source is the NVIDIA LIBERO Cosmos-Policy rollout dataset: 500 episodes,
137,752 frames, 376 successful episodes, and 124 failed episodes. A stable
seed-42 split produces 424 calibration-training episodes and 76 validation
episodes.

For a trajectory of length `T`, rewards are `-1` at each nonterminal frame. The
terminal reward is `0` for success and `-300` for failure. Returns use
`gamma = 1`. Cosmos values are calibrated to normalized returns in `[-1, 0]`
with per-task isotonic regression. The five-step TD advantage is

```text
A_t = normalized(sum_{k=0}^{n-1} gamma^k r_{t+k})
      + gamma^n V(t+n) - V(t),  n = 5
```

with a zero bootstrap after the terminal frame. For each task, the threshold is
fitted only from failed training trajectories. Deterministic tie-breaking marks
exactly the highest 40% of that fitting population positive. Successful
trajectories are always positive. The generated artifact is
`recap_n5_q40_fail300` with `label_rule=starvla` and
`threshold_tie_policy=exact`.

| Task | Advantage threshold | Source |
|---:|---:|---|
| 0 | -0.006135 | failed training trajectories |
| 1 | -0.001902 | failed training trajectories |
| 2 | -0.006135 | failed training trajectories |
| 3 | -0.006135 | failed training trajectories |
| 4 | -0.006135 | failed training trajectories |
| 5 | -0.006135 | failed training trajectories |
| 6 | -0.006135 | failed training trajectories |
| 7 | -0.001506 | failed training trajectories |
| 8 | -0.006135 | failed training trajectories |
| 9 | -0.006135 | failed training trajectories |

The repeated values are expected: isotonic calibration creates tied advantage
levels. Exact deterministic ranking prevents these ties from changing the
requested 40% training-label rate.

### RECAP conditioning

During training, a positive frame uses the task prompt plus
`Advantage: positive`. A positive sample drops back to the base task prompt with
probability 0.1 to train the unconditional branch. Negative frames always use
the base prompt.

At inference, both branches predict the flow velocity at every denoising step:

```text
v_cfg = (1 - s) * v_base + s * v_positive,  s = 1.5
```

RECAP is independent of World Pilot steering. It can be enabled with future
latent and action steering (E4), or by itself (`recap_only`). Cosmos value is
used only to produce offline advantage labels and is never passed to the policy.

## Experiment design

All models start from the PI0.5 LIBERO few-shot checkpoint at global step 6000.
Training uses four A100 GPUs, per-device batch size 32, global batch size 128,
learning rate `1e-5`, action chunk 5, and three epochs.

| Arm | Training data | Future latent | Cosmos action | RECAP CFG | Steps | Warmup |
|---|---|---:|---:|---:|---:|---:|
| E0 baseline | 376 successful episodes | no | no | no | 2,376 | 238 |
| E1 latent | 376 successful episodes | yes | no | no | 2,376 | 238 |
| E2 action | 376 successful episodes | no | yes | no | 2,376 | 238 |
| E3 full | 376 successful episodes | yes | yes | no | 2,376 | 238 |
| E4 full + RECAP | all 500 episodes | yes | yes | yes | 3,228 | 323 |
| RECAP-only | all 500 episodes | no | no | yes | 3,228 | 323 |

E1-E4 consume paired Cosmos future information during policy training. At
evaluation, E1-E4 generate the corresponding future latent/action condition
online. RECAP-only disables online Cosmos inference completely.

## Evaluation protocol

Evaluation uses seed 195 and exactly 500 trajectories: 50 ordered, fixed reset
states for each of the ten LIBERO-10 tasks. The primary metric is
`success_once`. Evaluation uses six rollout/environment workers on GPUs 0-5 and
executes five actions per policy query. Every result below passed the balanced
trajectory-count validator.

## Results

| Arm | Successes | Success rate | Delta vs. baseline |
|---|---:|---:|---:|
| E0 baseline | 343/500 | 68.6% | -- |
| E1 latent | 320/500 | 64.0% | -4.6 pp |
| E2 action | 370/500 | 74.0% | +5.4 pp |
| E3 full | 455/500 | **91.0%** | **+22.4 pp** |
| E4 full + RECAP | 372/500 | 74.4% | +5.8 pp |
| RECAP-only | 308/500 | 61.6% | -7.0 pp |

### Per-task success rate

| Task | E0 | E1 | E2 | E3 | E4 | RECAP-only |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 68% | 80% | 92% | 96% | 90% | 64% |
| 1 | 84% | 80% | 96% | 98% | 94% | 86% |
| 2 | 76% | 56% | 92% | 100% | 80% | 62% |
| 3 | 90% | 82% | 74% | 90% | 70% | 70% |
| 4 | 68% | 52% | 74% | 88% | 76% | 64% |
| 5 | 54% | 60% | 86% | 88% | 92% | 62% |
| 6 | 72% | 58% | 62% | 92% | 68% | 54% |
| 7 | 78% | 88% | 64% | 90% | 72% | 76% |
| 8 | 34% | 24% | 50% | 80% | 36% | 24% |
| 9 | 62% | 60% | 50% | 88% | 66% | 54% |

## Interpretation

Future latent and action steering are strongly complementary: E3 improves by
22.4 points over baseline and by 17.0 points over action steering alone. The
current RECAP condition does not preserve that gain. E4 is 16.6 points below
E3, while RECAP-only is 7.0 points below baseline.

These comparisons have one important confound: E0-E3 train only on successful
episodes, while E4 and RECAP-only include failed episodes. Therefore, E4 versus
E3 measures the combined effect of adding failed data and RECAP CFG, not CFG in
isolation. A clean follow-up should train an all-episode model without RECAP and
compare it directly with E4 using the same number of updates.

The result supports keeping E3 as the current best policy. RECAP should remain
experimental until guidance scale, positive fraction, unconditional dropout,
and the all-episode control are tested.

## Reproduction

Main files:

- `toolkits/cosmos_recap/compute_recap_advantages.py`
- `examples/sft/config/pi05_libero10_recap_*.yaml`
- `examples/sft/train_pi05_libero10_recap_matrix.py`
- `evaluations/libero/pi05_libero10_recap/*.yaml`
- `evaluations/eval_pi05_libero10_world_pilot.py`

The shell launchers source a machine-local `env.sh` from the repository root.
Create it before running the matrix; it is intentionally not committed because
the asset paths are host-specific. At minimum, define:

```bash
export REPO_PATH=/path/to/RLinf
export RLINF_PYTHON_BIN="$REPO_PATH/.venv/bin/python"
export PI05_FEWSHOT_CHECKPOINT_DIR=/path/to/pi05_few_shot_libero/global_step_6000
export OPENPI_DATA_HOME=/path/to/openpi/assets
export RLINF_COSMOS_POLICY_DATASET_ROOT="$COSMOS_DATASET/all_episodes"
export RLINF_COSMOS_POLICY_CACHE_DIR="$COSMOS_CACHE"
export RLINF_COSMOS_ADVANTAGE_DIR="$REPO_PATH/datasets/derived/cosmos_recap/advantages"
export COSMOS_POLICY_DIR=/path/to/Cosmos-Policy-LIBERO-Predict2-2B/snapshot
export COSMOS_BASE_MODEL_DIR=/path/to/Cosmos-Predict2-2B-Video2World/snapshot
export COSMOS_PYTHON="$STARVLA_ROOT/cosmos-policy/.venv/bin/python"
export RLINF_WORLD_PILOT_TRAIN_ACCELERATORS=0-3
```

Start or connect to a Ray cluster created by the same RLinf environment. If the
cluster does not use Ray's default address, also export its explicit address,
for example `RAY_ADDRESS=10.0.0.1:6380`. The driver and cluster Ray versions
must match.

Run E0-E4 training and evaluation with:

```bash
bash examples/sft/run_pi05_libero10_recap_matrix.sh
bash evaluations/run_pi05_libero10_recap_matrix.sh
```

Train RECAP-only with the same entrypoint:

```bash
"$RLINF_PYTHON_BIN" examples/sft/train_pi05_libero10_recap_matrix.py \
  --config-name pi05_libero10_recap_only
```

Evaluate its final checkpoint with the same 500-trajectory seed-195 protocol:

```bash
export RECAP_ONLY_CKPT=/path/to/recap_only/global_step_3228/actor/model_state_dict/full_weights.pt
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export RLINF_WORLD_PILOT_EVAL_ENV_ACCELERATORS=0-5
export RLINF_WORLD_PILOT_EVAL_ROLLOUT_ACCELERATORS=0-5

"$RLINF_PYTHON_BIN" evaluations/eval_pi05_libero10_world_pilot.py \
  --config-name pi05_libero10_recap/recap_only \
  runner.eval_seed=195 \
  runner.ckpt_path="$RECAP_ONLY_CKPT" \
  rollout.model.model_path="$PI05_FEWSHOT_CHECKPOINT_DIR" \
  rollout.model.openpi_data.norm_stats_path="$PI05_FEWSHOT_CHECKPOINT_DIR/physical-intelligence/libero/norm_stats.json"
```

Results are stored under
`results/pi05_libero10_recap_matrix_q40_bs32_ep3_from6000_v1_eval_full500/`.
