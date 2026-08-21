# π0.5 × World Pilot：完整 LIBERO-10 执行计划

日期：2026-08-21  
实验代号：`pi05_world_pilot_libero10_v1`  
起始 checkpoint：`model/Pi05_few_shot_libero/global_step_6000`  
状态：已完成计划和代码/配置准备，尚未启动 cache、训练或评测

## 1. 实验目标

在与 task 7 实验相同的 native `model_type: openpi` 路径上，将训练数据扩展为完整 LIBERO-10 LeRobot v3 数据，验证冻结 Cosmos World Pilot 的两种配对条件是否改善 π0.5：

- E0：baseline SFT，不读取 WAM；
- E1：Latent Steering；
- E2：Action Steering；
- E3：Latent + Action Steering；
- E4：复用 E3 checkpoint，评测时 jointly shuffle 配对的 future latent/action；
- E5：复用 E3 checkpoint，评测时将 future latent/action 置零。

E4/E5 不训练。所有训练臂从同一 6000-step checkpoint 开始，使用相同数据、seed、batch、epoch 和优化器；只有 WAM 条件开关不同。value、RECAP、Best-of-N、gating、辅助损失和 WAM 反传全部禁用。

## 2. 数据和身份合同

数据根目录：`/private/data/datasets/LIBERO_LeRobot_v3/libero_10`。

已核验的完整数据统计：

| 项目 | 固定值 |
|---|---:|
| LIBERO 任务 | 10（task id/index 0–9） |
| episode | 379 |
| frame | 101,469 |
| 数据帧率 | 20 Hz |
| gripper target | OpenPI `[0,1]`，语义沿用 few-shot（`1=open, 0=closed`） |

训练不再选择单一语言任务，而是保留每个 episode 的 task description。Cosmos 查询、Pi0.5 prompt 和 cache 属性均从同一 episode 文本获得。cache 目录固定为：

```text
datasets/derived/world_pilot/paired_cache_v1/libero_10_all
```

生成命令：

```bash
python toolkits/cosmos_recap/cache_world_pilot_pairs.py --all-tasks \
  --dataset-dir /private/data/datasets/LIBERO_LeRobot_v3/libero_10 \
  --cache-dir datasets/derived/world_pilot/paired_cache_v1/libero_10_all \
  --num-gpus 7
```

`--num-gpus 7` 会启动 7 个独立 Cosmos worker，每个 worker 绑定一张 GPU，按 episode 做帧数均衡分片；不同 worker 只写不同 episode 的 HDF5 文件，不共享写句柄。也可以通过 `--gpu-ids 0,1,2,...` 指定设备，或设置 `RLINF_WORLD_PILOT_CACHE_GPUS` / `RLINF_WORLD_PILOT_CACHE_GPU_IDS`。`--batch-size` 是每张 GPU 的 batch size。

每个 frame 只运行一次冻结 Cosmos，成对保存 `future_visual_latent` 和 `anticipated_action_raw`。cache 不保存、不传输、不消费 value。若 cache 中断，使用现有 partial-file/resume 机制继续，完成后通过 `completed`、episode 长度、task index、schema 和 worker 分片信息审计。

## 3. 训练步数和资源口径

当前 `global_batch_size=28`、`drop_last=true`，因此：

```text
101,469 // 28 = 3,623 optimizer steps / epoch
3,623 × 5 = 18,115 optimizer steps
```

正式主实验固定为 **5 epochs / 18,115 steps**。2050 step 只覆盖约 0.57 个 LIBERO-10 epoch，不用于本实验。checkpoint 在每个完整 epoch 保存：

```text
global_step_3623
global_step_7246
global_step_10869
global_step_14492
global_step_18115
```

启动前可先用 `--smoke` 跑 1 个 epoch（3,623 step）做连通性检查；smoke 结果不进入正式表。正式训练命令：

```bash
RLINF_WORLD_PILOT_ARMS=e0,e1,e2,e3 \\
RLINF_WORLD_PILOT_TRAIN_SEEDS=42 \\
bash examples/sft/run_pi05_libero10_world_pilot_matrix.sh
```

初始执行仍建议先只跑 seed 42；确认四个训练臂均能完成 18,115 step 后，再扩展训练 seed。E4/E5 始终不启动训练脚本。

## 4. 模型和 WAM 接入

- 模型保持 `actor.model.model_type: openpi`，不使用 `cfg_model`。
- E1–E3 训练时读取完整 paired cache；E0 不读取 cache、不启动 Cosmos。
- future latent 在 PaliGemma block 0 前做一次 residual cross-attention；action prior 压缩为一个 1024 维条件 token，插在实际 π0.5 action-expert 序列之前（当前项目 action chunk/horizon=10）中。
- 当前项目合同为 `H_wam=16`、`H_pi05=10`、执行前 5 步；连续动作线性插值，gripper nearest/zero-order hold，并统一到 few-shot 的 OpenPI `[0,1]` 约定。
- WAM gradient 始终关闭；loss 只有 π0.5 原生 flow-matching SFT loss。
- condition dropout：E1/E2/E3 训练按配置使用 0.3；E5 是评测干预，不是重新训练的 no-dropout 模型。

## 5. 评测矩阵

评测使用 clean `libero_10`，`task_id_filter=[0,1,2,3,4,5,6,7,8,9]`，每个任务 50 个有序 reset states，共 500 条轨迹。环境 seed 固定 0，评测/WAM seeds 固定 `195,196,197,198`。

```bash
bash evaluations/run_pi05_libero10_world_pilot_matrix.sh
```

也可以使用总控脚本按“cache（可选）→ cache audit → E0–E3 训练 → E0–E5 评测”顺序执行：

```bash
bash examples/sft/run_pi05_libero10_world_pilot_experiment.sh --generate-cache
```

首次只做 smoke 连通性检查时可加 `--smoke`；正式实验不要使用该选项。

checkpoint 映射：

| arm | checkpoint |
|---|---|
| E0 | full LIBERO-10 baseline 的 `global_step_18115` |
| E1 | latent steering 的 `global_step_18115` |
| E2 | action steering 的 `global_step_18115` |
| E3 | full 的 `global_step_18115` |
| E4 | E3 checkpoint + online `joint_shuffle` |
| E5 | E3 checkpoint + online `zero` |

共 24 个评测运行（6 arms × 4 seeds），每个运行 500 条轨迹。E4 的 shuffle 必须整体扰乱 `(latent, action)` pair；E5 同时置零两种条件，不能换成另一套训练 checkpoint。

## 6. 结果记录和门禁

每个运行保存 `eval_result.json`，至少记录 success、每任务 success、评测 seed、checkpoint、WAM query samples/latency、intervention mode 和 resolved config。汇总时报告：

- 10-task 平均 success；
- 每任务 success；
- E1/E2/E3 相对 E0 的差值；
- E4/E5 与 E3 的差异；
- WAM latency、GPU memory 和 query count。

正式训练前门禁：

1. `cache_world_pilot_pairs.py --all-tasks --dry-run` 必须得到 379 episodes/101,469 frames；
2. cache audit 必须通过所有 episode 的 schema、shape、completed 和 task identity 检查；
3. 四个训练配置的 step 合同必须为 3,623/epoch、18,115 total；
4. 训练矩阵脚本不得接受 E4/E5；
5. 评测脚本必须拒绝单 task filter 或非 500 trajectories。

只有在这些门禁通过后，才开始完整 Cosmos cache 生成和正式训练。
