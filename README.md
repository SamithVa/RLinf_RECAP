# RECAP for π0.5 on LIBERO-10 with Cosmos-Policy

This page is the LIBERO-10 Cosmos-HIL recipe. The four-suite experiment
(LIBERO-Spatial, LIBERO-Object, LIBERO-Goal, and LIBERO-10 together) is
[FULL_LIBERO_RECAP.md](FULL_LIBERO_RECAP.md). A clone runs that experiment
with `bash examples/sft/full_libero_recap/pipeline.sh` after the step-20000
checkpoint is in place. `results/` and `logs/` are gitignored, so those
paths are not the entry point.

This branch (`RECAP`) reproduces our best π0.5 RECAP teacher on LIBERO-10:
**82.9% success** (mean of 3 evaluation seeds, 500 episodes each), up from
**65.7%** for the student it was trained from. Cosmos is not needed at test
time.

The recipe has four stages, each with a script in this repo. The data from
stages 1–3 is [released on ModelScope](#released-data-skip-stages-12), so you can
start at training.

```
 student π0.5 (65.7%)
   │  1. self-rollout with automatic HIL: Cosmos-Policy takes over when its
   │     value estimate drops            → 500 episodes, 187 with interventions
   ▼
 rollout HDF5s
   │  2. cache Z and V: Cosmos-Policy predicts a future visual latent (Z) and
   │     a progress value (V) for every frame
   ▼
 Cosmos cache
   │  3. RECAP advantages: A(t) = V(t+16) − V(t); top 30% per task and all
   │     intervention frames are labelled positive
   ▼
 advantage labels (+ train/validation split)
   │  4. RECAP SFT: π0.5 conditioned on Z, V and an "Advantage: positive"
   │     prompt, with classifier-free dropout of all three
   ▼
 RECAP teacher  → evaluated with Z/V off and the positive prompt (82.9%)
```

All numbers and commands below come from the run recorded in
`datasets/derived/cycle2_step80_self_hil_recap_20261011/` and
`results/cycle2_step80_self_hil_recap_trainsplit_6ep_20261011/`.

---

## Released data: skip stages 1–2

The 500 rollouts, the Cosmos Z/V cache, the RECAP labels and the splits from
this run are on ModelScope (international site) as
[`samithva/cycle_2_rollouts`](https://www.modelscope.ai/datasets/samithva/cycle_2_rollouts),
about 12.3 GB.

| Path in the dataset | Contents | Stage |
|---|---|---|
| `rollouts/episodes/*.hdf5` | 500 self-rollout + Cosmos-HIL episodes | 1 |
| `rollouts/videos/*.mp4` | one video per episode | 1 |
| `rollouts/collection/` | `plan.json`, `summary.json`, `intervention_frame_stats.json`, collector snapshot and launch scripts | 1 |
| `cosmos_cache/libero_10/*.cosmos-visual-value.hdf5` | per-frame Z (future visual latent) and V (value) | 2 |
| `advantages/` | label manifest, calibration file, per-episode label sidecars (`recap_n16_raw_top30_iv_exact_all`) | 3 |
| `splits/` | `train.json` (401), `validation.json` (99), `validation_success.json` (98) | 3 |
| `source_manifest.json`, `cache_validation.json` | episode and cache statistics | – |

Download it and link it to the paths the configs expect:

```bash
pip install modelscope
export MODELSCOPE_ENDPOINT=https://www.modelscope.ai
modelscope download samithva/cycle_2_rollouts --repo-type dataset --local-dir datasets/ms/cycle_2_rollouts
M=$PWD/datasets/ms/cycle_2_rollouts
D=datasets/derived/cycle2_step80_self_hil_recap_20261011
mkdir -p $D
ln -s $M/rollouts/episodes $D/source
for x in cosmos_cache advantages splits; do ln -s $M/$x $D/$x; done
```

From Python, `from modelscope import snapshot_download;
snapshot_download('samithva/cycle_2_rollouts', repo_type='dataset', local_dir=...)`
does the same, with the same `MODELSCOPE_ENDPOINT`.

Then go straight to [Stage 4](#stage-4--train-the-recap-teacher). The loaders
match episodes by file name and size (the dataset fingerprint is
`c86cca33…`), so the absolute paths stored inside the HDF5 attributes don't
matter. To try other labelling settings, rerun [Stage 3](#stage-3--recap-advantages-and-labels)
on `source/` and `cosmos_cache/`.

---

## Results

LIBERO-10, 500 episodes (50 per task), fast 4-GPU eval
(`evaluations/libero/cycle2_step80_self_hil_recap_teacher_eval_4gpu_fast.yaml`),
eval seeds 42 / 43 / 44.

| Policy | Conditioning at test time | seed 42 | seed 43 | seed 44 | **mean** |
|---|---|---|---|---|---|
| Student `coeva_cycle2_acopd_80` | plain prompt | 64.4 | 65.8 | 67.0 | **65.7** |
| RECAP teacher, step 8975 | Z/V off, prompt + `"\nAdvantage: positive"` (CFG 1.0) | 82.8 | 81.6 | 84.2 | **82.9** |
| RECAP teacher, step 8975 | Z/V on (online Cosmos), RECAP CFG 1.5 | 81.4 | 81.8 | 79.8 | 81.0 |
| RECAP teacher, step 8975 | Z/V off, RECAP CFG 1.5 | 82.0 | 79.2 | 78.8 | 80.0 |
| RECAP teacher, step 8975 | Z/V off, plain prompt (no RECAP) | 81.8 | 76.2 | 77.4 | 78.5 |

Takeaways:

- **Z and V are not needed at test time.** The best setting turns them off and
  keeps only the positive-advantage prompt, so deployment needs no Cosmos.
- **Most of the gain is in the weights.** Even the plain prompt reaches 78.5%.
  The positive prompt adds about 4 points.
- **The held-out start states improve as much as the seen ones.** The 99
  validation start states were never trained on. With Z/V on, step 8975 scores
  82.8% held-out vs 81.0% seen on seed 42, 86.9 vs 80.5% on seed 43, and
  85.9 vs 78.3% on seed 44.

The full epoch sweep is in [Training](#stage-4--train-the-recap-teacher).

---

## 0. Setup

### Hardware

We used one node with 8 × A800 80 GB, about 1 TB RAM and 128 CPU cores.

| Stage | GPUs | Wall time |
|---|---|---|
| 1. Rollout collection | 8 | ~50 min |
| 2. Cosmos Z/V cache | 8 | ~2.5 h |
| 3. Advantage labels | CPU | minutes |
| 4. RECAP training, 8975 steps | 8 | ~5 h (6.1 h for the 6-epoch run) |
| 5. One 500-episode eval | 4 | ~53 min |

Run **only one RLinf/Ray job per server**. Two jobs on the same host share one
Ray instance, and when the first one exits it kills the other.

### Code

```bash
git clone https://github.com/thusigs-eilab/RLinf_opd.git
cd RLinf_opd && git checkout RECAP
```

The pieces used below:

| Stage | Code |
|---|---|
| 1 | `toolkits/cosmos_recap/collect_cosmos_takeover_rollouts.py` |
| 2 | `toolkits/cosmos_recap/cache_cosmos_rollouts.py` |
| 3 | `toolkits/cosmos_recap/compute_recap_advantages.py`, `rlinf/data/cosmos_recap/advantages.py` |
| 4 | `examples/sft/train_pi05_libero10_recap_matrix.py`, `examples/sft/config/cycle2_step80_self_hil_recap*.yaml` |
| 4 (val loss) | `toolkits/cosmos_recap/compute_world_pilot_val_loss.py` |
| 5 | `evaluations/eval_pi05_libero10_world_pilot.py`, `evaluations/libero/cycle2_step80_self_hil_recap_teacher_eval*.yaml` |

The collector on this branch (commit `09041a69`) is the exact version used. Its
SHA-256 `636851e6…` matches the snapshot saved with the rollouts
(`collector_snapshot.py`). Later branches rewrote the takeover and rewind
options, so collect from this branch.

### Two Python environments

1. **Main env** (`.venv`, Python 3.11): RLinf, OpenPI π0.5, LIBERO, LeRobot.
   Install with `requirements/install.sh`, or with `logs/setup/install_runtime.sh`
   if you use the pinned runtime. OpenPI's Transformers replacement
   (`openpi/models_pytorch/transformers_replace`) must be copied into
   `site-packages/transformers`.
2. **Cosmos env** (`.tools/cosmos-policy/.venv`, Python 3.10): a checkout of
   [NVlabs/cosmos-policy](https://github.com/NVlabs/cosmos-policy) (we used
   `18a2acc`) with its own virtualenv. RLinf drives it as a subprocess through
   `COSMOS_PYTHON`. It needs `transformer_engine` and Triton, and Triton needs
   the Python 3.10 headers at runtime. On hosts without `python3.10-dev`, point
   `C_INCLUDE_PATH` at a copy of the headers.

### Checkpoints

| Path under `checkpoints/` | Source |
|---|---|
| `coeva_cycle2_acopd_80/` (student) | HF `THU-SIGS-EILAB/coeva_cycle2_acopd_80` @ `cd6a89afb5` (`full_weights.pt`, `physical-intelligence/libero/norm_stats.json`) |
| `Cosmos-Policy-LIBERO-Predict2-2B/` | HF `nvidia/Cosmos-Policy-LIBERO-Predict2-2B` @ `cb689ec0e3` |
| `Cosmos-Predict2-2B-Video2World/tokenizer/tokenizer.pth` | the tokenizer from HF `nvidia/Cosmos-Predict2-2B-Video2World` |

In mainland China, set `HF_ENDPOINT=https://hf-mirror.com` before downloading.

### Environment file

Every stage sources this file (ours is `logs/setup/cosmos_env.sh`):

```bash
export REPO_PATH=/path/to/RLinf_opd
source "$REPO_PATH/.venv/bin/activate"
export PYTHONPATH="$REPO_PATH:${PYTHONPATH:-}"
export LIBERO_CONFIG_PATH="$REPO_PATH/.assets/libero_config"
export ROBOT_PLATFORM=LIBERO LIBERO_TYPE=standard
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false HYDRA_FULL_ERROR=1
export COSMOS_PYTHON="$REPO_PATH/.tools/cosmos-policy/.venv/bin/python"
export COSMOS_POLICY_DIR="$REPO_PATH/checkpoints/Cosmos-Policy-LIBERO-Predict2-2B"
export COSMOS_BASE_MODEL_DIR="$REPO_PATH/checkpoints/Cosmos-Predict2-2B-Video2World"
```

Sanity check: `"$COSMOS_PYTHON" -c 'import cosmos_policy, torch, transformer_engine.pytorch; assert torch.cuda.is_available()'`.

### Student baseline config

The collector takes its env and model settings from the `resolved_config` of a
student eval result. Produce it by evaluating the student once, with plain
prompt and no Z/V/RECAP, on 8 GPUs:

```bash
python evaluations/eval_pi05_libero10_world_pilot.py --config-name coeva_cycle2_acopd_80_student_eval
```

That writes `results/coeva_cycle2_acopd_80_libero10/seed_42_8gpu/eval_result.json`,
which is the `--base-config` for stage 1. It scores 62.2% (seed 42). Our
original run is `results/coeva_cycle2_acopd_80_libero10/seed_42_8gpu_20261010/`.

---

## Stage 1 — Self-rollout with automatic HIL

The student acts. Before every 16-step action chunk, frozen Cosmos-Policy is
queried once per environment and returns a **value** (task progress in [0, 1])
and its own action chunk. This automates the human interventions of π\*0.6
RECAP:

- **Takeover.** If the value drops `--drop-delta 0.15` below the best value of
  the current student segment for `--confirm 2` consecutive chunks, Cosmos takes
  over. `--handback never` keeps it in control until the episode ends.
- **Rewind on takeover.** `--rewind-on-takeover peak` first restores the
  simulator to the student's highest-value checkpoint, then lets Cosmos act from
  there. The student frames after the peak are dropped from the trajectory.
- **Failure retries.** `--failure-rewind-chunks 0 2 4 8 12 16 32`: if an
  episode still fails, Cosmos retries from successively earlier checkpoints
  relative to the student's value peak. Each task/trial still writes exactly one
  final episode.

Rewinding gives the controller extra attempts, so the collection success rate
(99.4%) is not a policy evaluation. It's only how the training data was made.

The run used 8 workers, one per GPU, with 4 envs each. Worker `g` runs trials
`g, g+8, …` of all 10 tasks (`datasets/derived/cycle2_step80_hil_cosmos_progressive_20261010/seed_42/run_worker.sh`):

```bash
source cosmos_env.sh && cd "$REPO_PATH"
OUT=$REPO_PATH/datasets/derived/cycle2_step80_hil_cosmos_progressive_20261010/seed_42
for gpu in 0 1 2 3 4 5 6 7; do
  trials=(); for ((t=gpu; t<50; t+=8)); do trials+=("$t"); done
  mkdir -p "$OUT/gpu_$gpu"
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 setsid \
  python toolkits/cosmos_recap/collect_cosmos_takeover_rollouts.py \
    --base-config "$REPO_PATH/results/coeva_cycle2_acopd_80_libero10/seed_42_8gpu/eval_result.json" \
    --student-path "$REPO_PATH/checkpoints/coeva_cycle2_acopd_80" \
    --cosmos-policy-dir "$COSMOS_POLICY_DIR" --cosmos-base-model-dir "$COSMOS_BASE_MODEL_DIR" \
    --cosmos-python "$COSMOS_PYTHON" \
    --task-ids 0 1 2 3 4 5 6 7 8 9 --trials "${trials[@]}" \
    --mode takeover --handback never --drop-delta 0.15 --confirm 2 \
    --rewind-on-takeover peak --failure-rewind-chunks 0 2 4 8 12 16 32 \
    --num-envs 4 --max-steps 512 --seed 42 --videos 500 \
    --source-label cycle2_step80_hil_cosmos_progressive \
    --output-dir "$OUT/gpu_$gpu" > "$OUT/gpu_$gpu/collection.log" 2>&1 &
done
wait
```

Each episode is an HDF5 under `gpu_*/episodes/`, in the materialized Cosmos
rollout format: `primary_images_jpeg`, `wrist_images_jpeg`, `proprio` (9-d),
`actions` (7-d, Cosmos signed gripper), plus per-frame `intervention`,
`online_value` and `query_index`. The file attributes record takeover and
rewind events.

What our run produced (`summary.json`, `intervention_frame_stats.json`):

| | |
|---|---|
| Episodes | 500 (50 per task) |
| Student-only episodes | 313 |
| Episodes with a Cosmos takeover | 187 |
| Intervention frames | 30,952 of 144,082 |
| Rewinds | 776 (170,688 student steps discarded) |
| Final success | 497 / 500 |

Gather all 500 episodes into one source directory (symlinks are fine):

```bash
D=$REPO_PATH/datasets/derived/cycle2_step80_self_hil_recap_20261011
mkdir -p $D/source $D/logs
ln -s $OUT/gpu_*/episodes/*.hdf5 $D/source/
ls $D/source | wc -l   # 500
```

---

## Stage 2 — Cache Z and V with Cosmos-Policy

For every frame of every episode, Cosmos-Policy (5 denoising steps, joint
generation) predicts:

- **Z**: the future visual latent, `future_visual_latent` of shape
  `[16 channels, 2 latent frames, 28, 28]` in float16.
- **V**: the progress value, stored as `raw_value` and as normalized
  `value = clip((raw_value + 1) / 2, 0, 1)`.

Cosmos's own action is discarded. Run 8 shards, one per GPU (our
`run_cache_worker.sh`):

```bash
for gpu in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 setsid \
  python toolkits/cosmos_recap/cache_cosmos_rollouts.py \
    --dataset $D/source --output-dir $D/cosmos_cache \
    --policy-dir "$COSMOS_POLICY_DIR" --base-model-dir "$COSMOS_BASE_MODEL_DIR" \
    --cosmos-python "$COSMOS_PYTHON" \
    --suite libero_10 --num-shards 8 --shard-index $gpu --gpu-rank 0 \
    --batch-size 4 --seed 42 --num-denoising-steps 5 --direct-subprocess \
    > $D/logs/cache_gpu_$gpu.log 2>&1 &
done
wait
```

Our run raised the Cosmos subprocess startup and request timeouts to 600 s.
`$D/cache_worker.py` wraps `cache_cosmos_rollouts.py` to set
`config["cosmos_value"]["startup_timeout_seconds"] = config["cosmos_value"]["request_timeout_seconds"] = 600`.
Do the same if Cosmos startup is slow on your machine.

Output: one `*.cosmos-visual-value.hdf5` per episode in
`$D/cosmos_cache/libero_10/`, plus a manifest per shard. Validate before going
on. Ours reported `status: passed`, 500 episodes, 144,082 frames, dataset
fingerprint `c86cca33…`, written to `cache_validation.json`.

---

## Stage 3 — RECAP advantages and labels

```bash
python toolkits/cosmos_recap/compute_recap_advantages.py \
  --source-dir $D/source --cache-dir $D/cosmos_cache --output-dir $D/advantages \
  --tag recap_n16_raw_top30_iv_exact_all --suite libero_10 \
  --lookahead 16 --target-scheme evo_task_relative --failure-coef 1.0 \
  --value-source raw --positive-fraction 0.3 --label-rule top_fraction \
  --threshold-tie-policy exact --threshold-population all --intervention-positive \
  --validation-fraction 0.2 --seed 42 \
  --manifest $D/advantages/manifest_recap_n16_raw_top30_iv_exact_all.json
```

What these flags do:

| Flag | Meaning |
|---|---|
| `--value-source raw --lookahead 16` | `A(t) = V(t+16) − V(t)` on the uncalibrated Cosmos progress value. If `t+16` runs past the end of the episode, V is bootstrapped with 1.0 for a success and 0.0 for a failure, so stalling before a timeout scores below steady progress. |
| `--label-rule top_fraction --positive-fraction 0.3` | Per task, the top 30% of frames by advantage are positive. Every frame is labelled by its advantage alone. |
| `--threshold-population all --threshold-tie-policy exact` | Fit each task's threshold over all frames (as in Evo-RL), and select exactly 30% even when there are ties. |
| `--intervention-positive` | Force Cosmos intervention frames positive, since π\*0.6 treats expert corrections as positive. |
| `--validation-fraction 0.2 --seed 42` | Per-episode train/validation split: 401 / 99 episodes. |
| `--target-scheme evo_task_relative --failure-coef 1.0` | Only used with calibrated values; recorded for completeness. |

Our manifest reports `status: passed`, 401 train / 99 validation episodes, and
advantages in [−1.0, 0.72] (mean 0.050). Labels go to per-episode sidecars under
`$D/advantages/recap_n16_raw_top30_iv_exact_all/libero_10/`.

**Split manifests.** Training uses only the train split, so the 99 validation
start states stay unseen. A success-only validation list (98 episodes) is used
for validation loss. Write all three from the advantage manifest:

```python
import json
D = "datasets/derived/cycle2_step80_self_hil_recap_20261011"
tag = "recap_n16_raw_top30_iv_exact_all"
m = json.load(open(f"{D}/advantages/manifest_{tag}.json"))
def write(name, keep, note):
    eps = [e for e in m["episodes"] if keep(e)]
    json.dump({"note": note, "advantage_tag": tag,
               "dataset_fingerprint": m["dataset_fingerprint"],
               "episodes": len(eps), "frames": sum(e["frames"] for e in eps),
               "cosmos_policy": [{"path": e["episode"], "task_id": e["task_id"],
                                  "success": e["success"]} for e in eps]},
              open(f"{D}/splits/{name}.json", "w"), indent=1)
write("train", lambda e: e["split"] == "train",
      "Train split of the RECAP advantage labels (validation_fraction 0.2, seed 42).")
write("validation", lambda e: e["split"] == "validation",
      "Held-out validation split (all outcomes).")
write("validation_success", lambda e: e["split"] == "validation" and e["success"],
      "Held-out validation split, successful episodes only (for validation loss).")
```

Expected: train 401 episodes / 114,883 frames, validation 99 / 29,199,
validation_success 98 / 28,687.

---

## Stage 4 — Train the RECAP teacher

**Model.** π0.5 (`pi05_libero`, Gemma-2B VLM plus 300M action expert),
initialized from the student, with all weights trained
(`train_expert_only: false`). The World-Pilot modules are added on top:

- **Z: latent steering.** The future visual latent enters the VLM prefix
  through a cross-attention residual, initialized to zero.
- **V: value steering.** The value is embedded into the prefix.
- **RECAP CFG.** Positive frames are trained with the prompt suffix
  `"\nAdvantage: positive"`. Negative frames, and 10% of positives
  (`recap_unconditional_prob: 0.1`), are trained on the plain task prompt. That
  plain-prompt branch is the unconditional side of classifier-free guidance at
  test time.
- **Condition dropout.** Z and V are dropped jointly with probability 0.3, so
  the policy also works with Z/V off. This is what makes the Cosmos-free test
  setting in-distribution.

Action horizon 16, 10 flow steps. The loader converts Cosmos signed-gripper
actions to OpenPI targets (`action_representation: cosmos_signed_minus1_plus1`)
and uses the student's norm stats.

**Optimization.** Global batch 64 (8 GPUs × micro batch 8), lr 2.5e-5 with
204 warmup steps, then constant. One epoch of the 401-episode train split is
1,795 steps.

**Configs.** Each one inherits from the one before:

```
pi05_libero10_recap_matched_base          # model, FSDP, World-Pilot loader
└─ pi05_coeva_libero10_recap_source_matched_base   # Z+V steering, RECAP CFG, dropout
   └─ cycle2_step80_self_hil_recap        # this dataset, all 500 episodes, 5340 steps
      └─ cycle2_step80_self_hil_recap_trainsplit_6ep   # train split only, 6 epochs (10770 steps), save every epoch
         └─ cycle2_step80_self_hil_recap_trainsplit_10ep  # resume to 10 epochs (17950 steps)
```

**Run** (our `results/cycle2_step80_self_hil_recap_trainsplit_6ep_20261011/run_training.sh`):

```bash
source cosmos_env.sh && cd "$REPO_PATH"
export OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 RLINF_RECAP_TRAIN_ACCELERATORS=0-7
python examples/sft/train_pi05_libero10_recap_matrix.py \
  --config-name cycle2_step80_self_hil_recap_trainsplit_6ep \
  data.world_pilot.dataset_dir=$LOCAL/source \
  data.world_pilot.paired_cache_dir=$LOCAL/cosmos_cache \
  data.world_pilot.advantage_dir=$LOCAL/advantages
```

`$LOCAL` is a copy of `$D` on node-local disk. With 8 data workers, reading the
HDF5 cache over NFS sometimes failed with `EIO`, so copy `source/`,
`cosmos_cache/` and `advantages/` locally first. To go beyond 6 epochs, run the
same command with `--config-name cycle2_step80_self_hil_recap_trainsplit_10ep`.
It resumes from `global_step_10770`, and the LR is constant after warmup, so this
is equivalent to one uninterrupted run.

Checkpoints land in
`results/.../cycle2_step80_self_hil_recap_trainsplit_teacher/seed_42/pi05_coeva_libero10_cycle2_step80_self_hil_recap_trainsplit_teacher_seed_42/checkpoints/global_step_<N>/actor/model_state_dict/full_weights.pt`.

**Epoch sweep** (seed 42, Z/V on, fast 4-GPU eval; `results/.../sweep/epoch_*/summary.json`):

| Epoch | 1 | 2 | 3 | 4 | **5** | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Step | 1795 | 3590 | 5385 | 7180 | **8975** | 10770 | 12565 | 14360 | 16155 | 17950 |
| Success % | 66.2 | 72.8 | 73.6 | 79.4 | **81.4** | 75.2 | 69.2 | 83.6 | 80.2 | 81.2 |

Single-seed success is noisy, and epochs 6 and 7 dip. We chose epoch 5 (step
8975) because it held up across 3 seeds. Validation loss on the 98 held-out
successful episodes comes from
`toolkits/cosmos_recap/compute_world_pilot_val_loss.py --manifest $D/splits/validation_success.json --frame-stride 4`.
It isn't a reliable proxy for success here.

For reference, the first teacher trained on all 500 episodes for 5340 steps
(`cycle2_step80_self_hil_recap`) reached 74.4% / 75.8% (seed 42, Z/V on). The
held-out split with more epochs is what got us to 81–84%.

---

## Stage 5 — Evaluate

**Export** a checkpoint as a model directory. The weights come from training,
and the norm stats are the student's:

```bash
CK=results/.../checkpoints/global_step_8975/actor/model_state_dict/full_weights.pt
E=checkpoints/cycle2_step80_self_hil_recap_trainsplit_step8975
mkdir -p $E && ln -s $REPO_PATH/$CK $E/full_weights.pt
ln -s $REPO_PATH/checkpoints/coeva_cycle2_acopd_80/physical-intelligence $E/physical-intelligence
```

**Evaluate** on 500 episodes. The `_4gpu_fast` config uses 128 envs, a
2-stage pipeline and GPUs 4–7:

```bash
python evaluations/eval_pi05_libero10_world_pilot.py \
  --config-name cycle2_step80_self_hil_recap_teacher_eval_4gpu_fast \
  experiment.arm=step8975 experiment.output_root=$REPO_PATH/results/my_eval \
  runner.eval_seed=42 runner.ckpt_path=$REPO_PATH/$E/full_weights.pt \
  rollout.model.model_path=$REPO_PATH/$E \
  rollout.model.openpi_data.norm_stats_path=$REPO_PATH/$E/physical-intelligence/libero/norm_stats.json \
  env.eval.video_cfg.save_video=false \
  cluster.component_placement.env=4-7 cluster.component_placement.rollout=4-7 \
  "${CONDITIONING[@]}"
```

Pick the test-time conditioning with `CONDITIONING`:

| Setting | `CONDITIONING` |
|---|---|
| Z/V on, CFG 1.5 (default; queries Cosmos online) | *(empty)* |
| **Z/V off, positive prompt (best, no Cosmos)** | `rollout.model.openpi.world_pilot.use_latent_steering=false rollout.model.openpi.world_pilot.use_value_steering=false rollout.online_world_pilot.enabled=false rollout.model.openpi.world_pilot.recap_guidance_scale=1.0` |
| Z/V off, CFG 1.5 | the same with `recap_guidance_scale` left at 1.5 |
| Z/V off, plain prompt | the first three overrides plus `rollout.model.openpi.world_pilot.use_recap_cfg=false` |

Turning steering off leaves the π0.5 prefix exactly as in the 30% of training
batches that dropped Z/V, so it is in-distribution.

For a four-suite experiment using Cosmos-Policy rollout data, set
`data.world_pilot.suite=all` when training on a mixed-suite selection manifest.
Evaluate each suite separately by setting both `experiment.suite` and
`env.eval.task_suite_name` to one of `libero_spatial`, `libero_object`,
`libero_goal`, or `libero_10`. When comparing checkpoints within a suite,
keep the seed, reset order, episode horizon, environment count, pipeline
stages, and GPU placement fixed.

Results go to `$output_root/eval_result.json` (`metrics.success_once` and
per-task `task_XX/success_once`). For seen vs held-out success, join the
`task_id=…, trial_id=…, success=…` lines of the eval log with
`$D/splits/{train,validation}.json` (trial = episode id mod 1000), as our
`run_sweep.sh` does. Repeat with `runner.eval_seed=43` and `44` for the 3-seed
means.

---

## Directory layout of our run

```
datasets/derived/
├── cycle2_step80_hil_cosmos_progressive_20261010/seed_42/   # stage 1
│   ├── run_collection.sh, run_worker.sh, plan.json, collector_snapshot.py
│   ├── gpu_{0..7}/episodes/*.hdf5, gpu_*/videos/
│   └── summary.json, intervention_frame_stats.json
└── cycle2_step80_self_hil_recap_20261011/                   # stages 2-4
    ├── run_pipeline.sh            # cache → verify → labels → (5340-step) training → export
    ├── source/                    # 500 symlinks to the stage-1 episodes
    ├── source_manifest.json       # episode/intervention statistics
    ├── cosmos_cache/libero_10/*.cosmos-visual-value.hdf5    # Z and V
    ├── advantages/manifest_recap_n16_raw_top30_iv_exact_all.json
    ├── advantages/recap_n16_raw_top30_iv_exact_all/libero_10/*   # label sidecars
    └── splits/{train,validation,validation_success}.json
results/cycle2_step80_self_hil_recap_trainsplit_6ep_20261011/  # training, sweep, Z/V ablation
checkpoints/cycle2_step80_self_hil_recap_trainsplit_step8975/  # exported teacher (82.9%)
```

## Pitfalls

- **One Ray job per server.** A second RLinf job on the same host attaches to
  the first one's Ray instance, and whichever exits first kills the other.
  Don't run `ray stop` as cleanup on a shared account: it kills every Ray job
  of that user on the host.
- **NFS and HDF5.** Copy the cache to local disk for training (see Stage 4).
- **Rewinds.** The collector's state restoration produces training data. Never
  report collection success as policy performance.
- **Gripper conventions.** Cosmos uses a signed gripper in [−1, 1], and
  π0.5/OpenPI uses its own normalization. The loader converts between them, so
  keep `action_representation: cosmos_signed_minus1_plus1` for this data.
- **Action horizon 16.** These π0.5 checkpoints use a 16-step horizon and chunk.
  Upstream RLinf's `pi05_libero` defaults to 10, so set `action_horizon: 16`
  when loading them elsewhere.
