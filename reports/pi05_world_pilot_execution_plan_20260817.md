# RLinf π0.5 × World Pilot 具体落实执行计划

日期：2026-08-17；2026-08-19 按完整 LIBERO task 数据修订  
实验代号：`pi05_world_pilot_v1`  
基础 checkpoint：`model/Pi05_few_shot_libero/global_step_6000`  
首个机制验证任务：LIBERO-10 task 7  
状态：E0–E3 训练已完成；E4/E5 不训练，改为复用 E3 checkpoint 的评测控制，当前准备启动 E0–E5 四种子评测

## 1. 结论先行：必须按当前代码修正的假设

原始方案的机制目标可以保留，但首版实现必须以 RLinf 中实际运行的 Pi0.5/Cosmos 合同为准。

| 原方案假设 | 当前项目实际情况 | v1 落地决策 |
|---|---|---|
| benchmark `task_id=7` 可直接作为 LeRobot `task_index` | 两套编号不同；目标任务在 benchmark 中是 7，在本机 LeRobot v3 中是 9 | 训练数据按规范化任务文本选择，并断言 dataset task index 为 9；环境评测仍使用 task id 7 |
| Pi0.5 action horizon 为 50 | `pi05_libero` 显式配置为 10；评测只执行前 5 步 | WAM `16×7` 对齐到 Pi0.5 `10×7`；不在本轮改成 50 |
| VLM prefix 含 image/text/state | 当前 `pi05_libero` 使用 `discrete_state_input=false`，prefix 中只有 image/text | Latent Steering 只更新 image/text prefix；不额外增加 state token |
| Cosmos latent 含时间轴 | 实际张量为 `[B,16,2,28,28]`，第三维是 wrist/primary 两个视角，不是两个时刻 | 添加 future type、view 和 2D position embedding；v1 不伪造 temporal embedding |
| 可直接使用现有 Cosmos cache | 现有 cache 只存 latent/value/seed，没有保存同一 WAM forward 的 anticipated action | 创建 World Pilot v1 成对 cache，latent/action 必须原子写入 |
| Cosmos action 已在 Pi0.5 动作空间 | 当前 Cosmos adapter 保留 `unnormalize_actions=false` 的原生 7-D normalized action，gripper 是 Cosmos 的 signed `-1/+1` 合同 | cache 保留 `anticipated_action_raw`；loader 只做 horizon 对齐并将 gripper 转成 OpenPI 的 `1=open, 0=closed`，model 再使用 6000-step checkpoint 的 OpenPI norm stats |
| Action-prior token 可直接与 VLM prefix 一起缓存 | 当前 prefix cache 只缓存 PaliGemma；Action Expert 受每个 flow timestep 的 AdaRMS 条件影响 | v1 每个 denoising step 重算 1 个 prior token，不修改异构 KV cache |
| 已可直接跑 LIBERO-Plus | 代码有 Plus 路由，但当前 `.venv` 未安装 `liberoplus`，资产和扰动分类尚未验收 | 先完成 task 7 clean pilot；Plus 作为单独数据/环境门禁 |

因此，v1 的精确目标是：

> 在 RLinf 原生 `model_type: openpi` 路径上，从同一次冻结 Cosmos forward 中获得 `[future visual latent, anticipated action]`，分别通过 VLM block-0 前 residual cross-attention 和 Action Expert 单 token 条件接入 Pi0.5，仅使用原生 flow-matching loss。

## 2. 实验边界

### 2.1 v1 必须实现

- E0 baseline、E1 Latent Steering、E2 Action Steering、E3 LS+AS 为训练臂；E4/E5 为评测控制臂。
- E1–E5 每个 frame/decision 只采样一个 Cosmos pair，denoising steps 固定为 5；E0 不启动 WAM。
- E1–E3 训练时使用 WAM 离线 paired cache，评测时 WAM 在线运行；E4/E5 直接加载 E3 checkpoint，在评测时干预 pair；E0 不读取 cache、不启动 Cosmos。
- WAM 权重不进入 RLinf actor，不反传梯度。
- 两条 steering 路径独立开关，Full 使用联合 condition dropout。
- 同一训练数据、sampler、batch size、epoch 数、基础 checkpoint 和评测 reset manifest；由 epoch 数推导各 arm 的 effective optimizer steps。
- 记录 pair 身份、latent/action 统计、注入强度、action delta、延迟和显存。

### 2.2 v1 明确禁用

- 不向 Pi0.5 提供 Cosmos value。
- 不使用 RECAP/advantage/reward prompt。
- 不做 Best-of-N、value gating 或 candidate ranking。
- 不将 WAM action 作为 flow 初值。
- 不使用 action imitation、latent reconstruction、contrastive 或 auxiliary loss。
- 不更换 `model_type`，不使用 `cfg_model`。
- 不在首轮尝试多层 latent injection、per-step action tokens 或 decoded future image。
- 不在同一结果表中混用 horizon-10 和 horizon-50 checkpoint。

Cosmos 发布模型的固定生成序列内部仍含 value latent slot，这无法在不改 WAM 架构的情况下移除。v1 的“禁用 value”定义为：不解码、不缓存、不传输、不输入 Pi0.5，也不用于任何训练/评测决策。

## 3. 分阶段实验路线

### 3.1 Pilot：task 7 机制验证

Pilot 改为使用本机原始 LeRobot v3 LIBERO 数据，不再使用旧 Cosmos-policy rollout：

- 任务：`LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket`。
- 初始权重：`global_step_6000`。
- 数据根目录：`/private/data/datasets/LIBERO_LeRobot_v3/libero_10`。
- 环境 benchmark task id：7；该数据集内部 task index：9。
- 选择主键：规范化文本 `put both the alphabet soup and the cream cheese box in the basket`；不能用 `task_index=7` 过滤。
- 使用该任务全部 43 个 episode、11,494 frames，不再划出 5 条 validation episode。
- 数据帧率：20 Hz，来自 `meta/info.json`，同时用于 action-prior 时间对齐。
- 训练：使用 seed 42 跑 E0–E3，每臂 5 epochs；当前 batch 合同下预计 410 optimizer steps/epoch、总计 2,050 steps。E4/E5 不训练。
- 评测：环境 seed 固定 0，50 个有序 reset states，policy/WAM seeds `195,196,197,198`。
- 性质：工程和机制结果，不用于声称完整 World Pilot 复现。

锁定的全部 episode IDs 为：

```text
7, 9, 25, 29, 30, 41, 63, 74, 82, 83, 96, 98, 124, 135, 148,
160, 161, 163, 171, 174, 188, 195, 196, 205, 208, 221, 222, 223,
237, 246, 250, 256, 265, 266, 275, 281, 286, 289, 293, 297, 318,
331, 373
```


在生成 cache 或修改模型前，先运行一次冻结的起点 checkpoint 预检：

- checkpoint：`model/Pi05_few_shot_libero/global_step_6000`；
- 配置合同：复用 `evaluations/libero/pi05_fewshot_eval/common.yaml` 的
  `pi05_openpi` action adapter、固定有序 reset states 和 5-step execution，
  再用 task-7 filter 限制为 50 条轨迹；
- 环境 seed 固定 0，policy seed 固定 195；
- 对照产物：历史结果为 28/50（56%），修正链路复测为 26/50（52%）；
- 若复测低于 20/50，或 reset-state/action adapter/图像方向与归档 manifest
  不一致，停止 World Pilot 实施，先修复评测回归。

这项预检只验证起点和评测合同，不纳入 E0–E5 的训练后主表。

Pilot 通过后，才将 E0–E3 扩展到三个训练 seed，建议 `42,43,44`；E4/E5 继续作为评测控制，仅复用对应 E3 checkpoint。

### 3.2 后续可选：clean LIBERO-10 扩展

- 这不是当前 task-7 主实验的一部分；只有 task-7 结果和 cache 合同通过后才启动。
- 数据仍来自 `/private/data/datasets/LIBERO_LeRobot_v3/libero_10`，但按各任务文本分别生成 manifest。
- 为所选 clean training episodes 完整生成 World Pilot paired cache。
- E0–E4 × 3 training seeds。
- 每个 checkpoint 在 LIBERO-10 的 10 个任务、固定 reset manifest 上评测。
- 每个 matched arm 使用相同 epoch 数，checkpoint 固定使用最后一个 epoch，不根据 Plus 结果选择。

旧 LeRobot Cosmos cache 主要覆盖 moka task，不能作为该扩展的输入；扩展实验必须重新生成按任务文本索引的完整 paired cache。

### 3.3 Formal-OOD：LIBERO-Plus

此阶段必须先完成：

1. 安装 RLinf 维护的 `LIBERO-plus` fork 及全部 assets。
2. 审计实际 BDDL suffix 与 Camera/Robot/Language/Light/Background/Noise/Layout 七类的映射。当前 RLinf 代码识别 `_light/_language/_table/_add/_tb/_sample/_level`，不能在未校验前直接改名成论文七类。
3. 生成固定 OOD manifest，显式记录 task、trial/reset state、BDDL path、perturbation category。
4. 修改评测结果，保存每条轨迹的 manifest key，而不只保存聚合 success。

Formal-OOD 只评测 clean 训练得到的 checkpoint，不在 Plus 上训练或调参。

## 4. WAM 成对输出和新 cache 合同

### 4.1 在线返回合同

为 `CosmosValueAdapter` 增加不解码 value 的 World Pilot 路由，建议 API 为：

```python
predict_world_pilot(
    primary_image,
    wrist_image,
    proprio,
    task_description,
    seed,
) -> CosmosWorldPilotPrediction
```

返回：

```text
future_visual_latent       float32 [16, 2, 28, 28]
anticipated_action_raw     float32 [16, 7]   # native Cosmos normalized action
seed                       int64
latent_indices             fixed semantic-index audit data
```

`future_visual_latent` 和 `anticipated_action_raw` 必须从同一个 `generated_latent` 解析，不允许连续调用两次 Cosmos 后再组合。

### 4.2 cache schema

新建 schema：`rlinf.cosmos-world-pilot-libero.v1`。不在现有 Cosmos/RECAP cache 上原地增列，避免过往实验误读新格式。

每个 episode 至少保存：

```text
future_visual_latent       float16 [T,16,2,28,28]
anticipated_action_raw     float32 [T,16,7]
sample_seed                int64   [T]
frame_index                int32   [T]
completed                  bool    [T]
```

HDF5 attributes 至少保存：

```text
schema_version
source_fingerprint
source_episode
task_id / task_description
benchmark_task_id = 7
dataset_task_index = 9
camera_view_order = [wrist, primary]
cosmos_action_horizon = 16
cosmos_action_dim = 7
cosmos_action_representation = minmax_normalized_minus1_plus1
cosmos_action_frequency_hz
cosmos_denoising_steps = 5
cosmos_checkpoint_sha256
cosmos_statistics_sha256
tokenizer_sha256
```

同一 batch 的 latent、action 和 seed 写完并 `flush` 后，才将 `completed=true`。继续复用现有 partial-file + atomic rename 方式。

### 4.3 LeRobot task 7 paired cache 的处理

不复用旧 Cosmos-policy rollout cache；它的 episode cohort 与本次 LeRobot 数据不同，且没有同一次 forward 产生的 anticipated action。

使用现有 `cache_cosmos_lerobot.py` 的 `PackedLeRobotV3FrameReader`、状态转换和 episode fingerprint，扩展为 World Pilot paired schema：

1. 只读取上节锁定的 43 个 LeRobot episode。
2. 每个 frame 用原始 LeRobot RGB、当前 8-D state 和任务文本调用一次 Cosmos。
3. 从同一个 `generated_latent` 同时解析 future latent 和 `anticipated_action_raw`；不把数据集 expert action 当作 WAM prior。
4. latent/action/seed 必须在同一 partial file 中原子提交；缺任何一项都不能标记 `completed=true`。
5. cache 审计必须断言 episode 数为 43、frame 数为 11,494、dataset task index 为 9，并记录完整 episode ID 清单。

### 4.4 图像和因果合同

- 离线 cache 使用 `PackedLeRobotV3FrameReader` 读取 LeRobot 原始 RGB；Cosmos 看到未经 OpenPI policy 变换的输入。
- 同一原始 frame 送给 Pi0.5 时，走 few-shot 已验证的 OpenPI 图像预处理和单次 width-axis flip；World Pilot dataset 不再额外手工 flip。
- 在线评测从 OpenPI observation 撤销该 horizontal flip，再送 Cosmos。
- latent 不做空间 flip。
- WAM 只接收当前 RGB、当前 9-D Cosmos proprio 和当前任务指令。
- cache 生成工具不读取 future image、expert future action、success/value/return；LeRobot expert action 只作为 Pi0.5 的 SFT target。

## 5. Action trajectory 转换与对齐

### 5.1 动作空间

Cosmos adapter 当前保留 `unnormalize_actions=false` 的原生 7-D normalized action。数据加载时执行：

1. 前 6 维保持 Cosmos/Pi0.5 共享的 LIBERO delta-pose 数值语义，不再经过未经实现的 physical-action 反归一。
2. Cosmos gripper convention 是 `-1=open,+1=closed`；在时间对齐前保留 signed command，采用 zero-order hold/nearest。
3. 对齐后转成 Pi0.5 的 `1=open,0=closed`。Cosmos 的连续 signed 输出按 `value < 0 -> open` 阈值转换，并拒绝超出 normalized signed 范围的异常值，避免把 OpenPI 的 `1` 错映射成 closed。
4. cache loader 和在线 model adapter 使用与 `global_step_6000` 完全相同的 OpenPI norm_stats，得到 action-prior encoder 输入；gripper 不做线性插值。

训练 target action 和 WAM prior 必须分别转换；WAM prior 不能覆盖 target action。

### 5.2 时间对齐

v1 的两个 horizon 为：

```text
H_wam = 16
H_pi05 = 10
H_execute = 5
```

不将 16 步压缩到同样的终点时间。根据真实频率在 Pi0.5 目标时刻取样：

```text
t_pi[i] = i / pi05_action_frequency_hz, i=0..9
t_w[j]  = j / cosmos_action_frequency_hz, j=0..15
```

- 连续 6-D delta pose：线性插值。
- gripper：nearest/zero-order hold。
- 目标时刻超过 Cosmos horizon 时才保持末值；当前 10-vs-16 同频设置下不会发生。
- 对 LeRobot v3，元数据已声明 20 FPS。

## 6. 模型实现

### 6.1 类结构和模型工厂

新增：

```python
class OpenPi0ForWorldPilotActionPrediction(OpenPi0ForRLActionPrediction):
    ...
```

模型配置位于：

```yaml
actor.model.model_type: openpi
actor.model.openpi.world_pilot:
  enabled: true
  use_latent_steering: false
  use_action_steering: false
```

模型工厂行为：

- `world_pilot.enabled=true` 时实例化新子类。
- `world_pilot` 与 `cosmos_recap` 同时 enabled 直接报错。
- E0 使用原生 `OpenPi0ForRLActionPrediction`，`world_pilot.enabled=false`，不启动 WAM、不读取 paired cache、不创建 WAM conditioning module。
- E1–E4 使用 `OpenPi0ForWorldPilotActionPrediction` 子类；两条 pathway 的输入、输出和优化器之外，数据 manifest、augmentation、sampler、seed 和 epoch 完全相同。
- World Pilot 子类的两开关关闭路径只做数值等价单测，不把它作为正式 baseline。
- 训练从 6000-step 基础 checkpoint 初始化时，允许缺少新 module keys。
- 评测加载训练后 checkpoint 时，根据 arm 强制检查所有应有的 `world_pilot_*` keys，禁止随机 adapter 进入正式评测。

### 6.2 Dynamics Encoder

实际输入：

```text
Z_w: [B,16,2,28,28]
view order: [wrist, primary]
```

为精确得到 64 个 token，v1 不继续使用现有 `7×7 patch -> 32 tokens` projector，而使用每个 view 32 个 learned queries 的共享 resampler：

```text
[B,16,2,28,28]
→ [B*2,784,16]
→ LayerNorm(16) + Linear(16,512)
→ 2D position embedding + view embedding + future-type embedding
→ one-layer 8-head learned-query resampler (32 queries/view, width 512)
→ [B,64,512]
→ Linear(512,2048) + GELU + Linear(2048,2048)
→ LayerNorm
→ D_w [B,64,2048]
```

- 两个 view 共享 encoder 权重。
- view embedding 独立。
- `future-type embedding` 必须有。
- 因为当前 latent 不含时间轴，v1 不添加虚假 temporal index。
- Cosmos latent 在 module 进口立即 `detach()`。

### 6.3 Latent Steering

对 `embed_prefix()` 的输出执行：

```text
H0 = [OpenPI image embeddings; language embeddings]
R  = CrossAttn(LN(H0), LN(D_w))
H0_bar = H0 + tanh(alpha_ls) * R
```

实现约束：

- Cross-attention 宽度 2048，8 heads，1 层。
- `alpha_ls` 是可学标量，初始化为 0；attention output projection 使用标准初始化，不再同时置零，避免首步梯度双重阻断。
- 仅更新 `prefix_pad_mask=true` 的 query token，padding 位置 residual 强制为 0。
- 训练和评测均在第一个 PaliGemma/Gemma block 之前注入。
- 评测时先注入，再构建 PaliGemma prefix KV cache。
- 不向 prefix 追加 future tokens，因此不改变原有 prefix/action position IDs。

### 6.4 Action Encoder

输入是已经做完物理空间和时间对齐的：

```text
A_w_pi05: [B,10,7]
```

结构：

```text
detach
→ Linear(7,256)
→ learned temporal position embedding [10,256]
→ prepend learned CLS
→ 2-layer TransformerEncoder(width=256, heads=4, pre-norm)
→ CLS
→ MLP(256,1024)
→ LayerNorm + action-prior type embedding
→ s_w [B,1,1024]
```

- 不对 `s_w` 加 flow noise。
- 不对 `s_w` 计算 loss。
- 不将 `s_w` 送入 `action_out_proj`。
- 最终 velocity 仍只取后 10 个 noisy-action hidden states。

### 6.5 Action Expert 序列、mask 和 position ID

v1 的 suffix 由 10 个 token 变为 11 个：

```text
[S_prior; A_0; ...; A_9]
```

`mask_ar` 设为：

```text
S_prior: 1
A_0:     1
A_1..9:  0
```

与原 prefix 的全 0 mask 组合后，`make_att_2d_masks()` 得到：

| Query \ Key | PaliGemma prefix | prior | noisy actions |
|---|---:|---:|---:|
| PaliGemma prefix | 是 | 否 | 否 |
| prior | 是 | 是 | 否 |
| noisy actions | 是 | 是 | 是 |

当前 Pi0.5 flow 路径没有 FAST token，v1 不实现无效的 FAST mask 分支。

为保持原 action rotary position IDs：

- `A_0..A_9` 继续使用原来的 `prefix_len + 0..9`。
- prior 使用与 `A_0` 相同的 rotary position ID，依靠独立 type embedding 区分。
- 这是当前 OpenPI 共享 rotary 接口下的明确实现选择；若要让 prior 完全跳过 rotary，需要修改 `PaliGemmaWithExpertModel` 内部 q/k 路径，不纳入 v1。

评测时 prior 不加入 PaliGemma prefix cache；它与 10 个 action tokens 在每个 denoising timestep 一起经过 Action Expert。这保证 mask 正确，也避免在 AdaRMS 时间条件下复用错误的 prior KV。

## 7. Condition dropout

配置：

```yaml
condition_dropout_prob: 0.3
condition_dropout_mode: joint
```

行为：

- E1：mask 只控制 LS residual。
- E2：mask 只控制 AS prior。
- E3/E4：latent 和 action 使用同一个 per-sample Bernoulli mask。
- LS drop：将 cross-attention residual 乘 0。不对 `MultiheadAttention` 传入 all-masked keys，避免 NaN。
- AS drop：使用 learned null-prior token，保持 11-token suffix 长度不变。
- E5：与 E3 相同，但 dropout 为 0，放在主实验之后。
- eval：dropout 完全关闭。

每个 training step 记录 `condition_keep_fraction`，E3/E4 还要断言 LS/AS 使用的 mask 完全相同。

## 8. 数据增强策略

当前 OpenPI PyTorch 在 `train=True` 时对主视角执行随机 95% crop 和 ±5° rotation，并对图像执行 brightness/contrast/saturation 增强。离线 Cosmos cache 对应的是未经这些随机变换的 frame。

v1 固定：

```yaml
actor.model.openpi.image_augmentation_mode: none
```

- E0–E5 全部使用同一模式。
- 保留 OpenPI 固定 resize/pad 和现有输入归一。
- 不修改 `.venv` 中的 OpenPI 文件；在 RLinf 侧的共同 OpenPI 预处理入口增加明确开关，原生 E0 和 World Pilot 子类共用。
- 当两条 pathway 已证明有效后，再将 `color_only` 作为消融；首轮不与模型结构同时改变。

由于增强合同发生了变化，E0 必须从 `global_step_6000` 重新训练，不能直接拿上一轮
90.5% 的 task-specific baseline 代替。上一轮结果只作为工程参考；本轮所有增益都相对
同数据、同无随机几何增强、同 5 epochs（预计 2,050 steps）的新 E0 计算。

## 9. 训练实现

### 9.1 DataLoader 输出

数据选择和公平性合同：

- 使用 `task_description` 选择目标任务，并断言解析结果为 dataset `task_index=9`；禁止只传 `task_ids=[7]`。
- 所有 arm 使用同一份 43-episode/11,494-frame manifest、相同 sampler seed、相同 batch size 和相同 epoch 数。
- E0 使用 `include_cosmos=false`，不读取 paired cache、不执行 WAM；E1–E5 使用同一 manifest 的 paired latent/action。
- 加载 paired 字段不能过滤、重排或改变 base sample index；E0 与 E1–E5 的 target action 和 prompt 顺序必须一致。

新 dataset 返回：

```text
OpenPI observation
target actions              [B,10,7]
world_pilot_future_latent   [B,16,2,28,28]
world_pilot_action_prior    [B,10,7]  # OpenPI semantic gripper [0,1]; model applies norm_stats
world_pilot_pair_id
world_pilot_keep/shuffle metadata
prompt
```

- E0 不将两个 prior tensor 传入 model。
- E1 只传 latent。
- E2 只传 action prior。
- E3–E5 传两者。
- 数据变换后再恢复 prior 字段，避免 OpenPI `Observation.from_dict()` 吞掉额外字段。

### 9.2 E4/E5 评测控制（不训练）

本轮不再为 E4/E5 训练独立 checkpoint。两者均复用 E3 `full` 的
`global_step_2050` checkpoint，只在在线评测时干预同一次 Cosmos forward 返回的
paired 条件：

- E4 `joint_shuffle_eval`：在每个 WAM batch 内对 `(future_latent,
  anticipated_action)` 做同一个循环置换，保留 latent/action 的内部配对，但打破
  pair 与当前 observation 的对应关系。batch size 为 1 时置换退化为恒等映射，评测
  记录会保留该事实。
- E5 `zero_condition_eval`：将 future latent 和已转换为 OpenPI `[0,1]` gripper
  合同的 action prior 同时置零，再传入 E3 模型。

这两个控制不改变训练参数量、训练步数或 checkpoint 选择；它们分别回答“错误配对的
WAM 信息是否仍然有效”和“将 WAM 条件移除后性能是否回落”。

### 9.3 loss 和参数更新

只优化当前 Pi0.5 flow-matching MSE，并继续限制到前 10 步、7 个环境动作维度。

参数分组：

| 参数组 | Pilot LR |
|---|---:|
| Pi0.5 base/VLM | `1.0e-5` |
| Pi0.5 action expert/head | `2.5e-5` |
| Dynamics encoder + LS cross-attention | `5.0e-5` |
| Action-prior encoder + null/type token | `5.0e-5` |

其余配置继承已验证 task 7 baseline：

```text
full fine-tuning
7 GPUs
micro batch = 1/rank
global batch = 28
runner.max_epochs = 5
runner.max_steps = 2,050  # guard; abort if runtime steps/epoch is not 410
optim.total_training_steps = 2,050
500-step warmup
AdamW betas = (0.9,0.95)
clip grad = 1.0
weight decay = 1e-10
final checkpoint = epoch 5 (expected global_step = 2,050)
```

不为 E1–E3 增加或减少 epoch；E0–E3 使用同一 5 epochs。训练 worker 记录每个 optimizer group 的 LR 和参数量，并在第一步确认新 module 有非零梯度、WAM input 无梯度。E4/E5 不进入训练 worker。

## 10. 在线评测实现

### 10.1 每次决策

1. 从 LIBERO env 获取 OpenPI 方向的 RGB 和 8-D state。
2. 撤销水平 flip，将 state 转为 Cosmos 9-D proprio。
3. 运行一次 5-step Cosmos，返回一个 paired latent/action。
4. 按相同动作空间和时间转换得到 `10×7` prior。
5. 根据 E0–E5 arm 将需要的条件传入 Pi0.5；E4/E5 在此处执行评测控制。
6. Pi0.5 用 10 个 flow denoising steps 生成 10 步 action，输出/执行前 5 步。

E0 不启动 Cosmos subprocess，但它的 Pi0.5 随机数、reset state 和输入图像合同必须与其他臂一致。

### 10.2 稳定随机种子

现有 online Cosmos seed 基于 `worker_rank/slot/query_index`，会受 placement 和 batch 路由影响。World Pilot v1 需改为：

```text
seed = hash(base_seed, task_id, trial_id, decision_index)
```

因此 LIBERO observation 需额外提供可被 policy 忽略的元数据：

```text
task_ids
trial_ids
episode_steps / decision_index
```

这使同一轨迹身份的 WAM seed 不依赖 GPU 数量或 worker 排布。

### 10.3 评测记录

每条轨迹保存：

```text
model arm / train seed / eval seed
task_id / trial_id / perturbation id / BDDL path
success_once / episode length
WAM pair seeds per decision
raw and aligned action-prior summary
latent mean/std/norm
LS residual ratio
AS token norm
WAM latency
Pi0.5 prefix-prefill latency
Pi0.5 denoising latency
peak CUDA memory
```

`action_with_prior - action_without_prior` 不对每次决策都重算。默认在每条轨迹的第一个 decision 上使用同一 flow noise 额外运行一次 no-prior forward，记录 `action_delta_l2`，避免将整个评测成本翻倍。

## 11. 实验配置矩阵

| Arm | LS | AS | Pair | Dropout | WAM runtime |
|---|---:|---:|---|---:|---:|
| E0 `baseline` | 否 | 否 | 无 | 无 | 否 |
| E1 `latent_steering` | 是 | 否 | 真实 | 0.3 | 是 |
| E2 `action_steering` | 否 | 是 | 真实 | 0.3 | 是 |
| E3 `full` | 是 | 是 | 真实 | 0.3 joint | 是 |
| E4 `joint_shuffle_eval` | 是 | 是 | 在线同 batch 循环置换的错误 pair | 继承 E3 | 是，复用 E3 ckpt |
| E5 `zero_condition_eval` | 是 | 是 | 在线 latent/action 同时置零 | 继承 E3 | 是，复用 E3 ckpt |

E0–E3 是训练矩阵；E0–E5 是评测矩阵。E4/E5 不产生新的训练 checkpoint。

### 11.1 Pilot seed 协议

- training seed：42。
- policy/WAM inference seeds：195、196、197、198。
- environment seed：0。
- 每个 arm/seed：50 条同样的 ordered task-7 reset states。

### 11.2 Formal seed 协议

- training seeds：42、43、44。
- 每个 checkpoint 使用一份固定 per-trajectory policy/WAM seed manifest，而不再对每个 training seed 额外扩增 4 个 inference seed。
- 若需要估计 inference stochasticity，只对 E0/E3 增加第二份 seed manifest，不混入主表。

这样正式 CI 主要覆盖三个 training seeds 和固定轨迹集，避免将同一 reset state 的多次随机采样误当成独立场景。

## 12. 代码变更清单

### 12.1 新增文件

```text
rlinf/models/embodiment/openpi/world_pilot_conditioning.py
rlinf/models/embodiment/openpi/world_pilot_action_model.py
rlinf/data/cosmos_recap/world_pilot_cache.py
rlinf/data/cosmos_recap/world_pilot_training.py
rlinf/data/cosmos_recap/online.py
rlinf/workers/sft/fsdp_world_pilot_worker.py
rlinf/workers/rollout/hf/openpi_world_pilot_worker.py
rlinf/runners/world_pilot_eval_runner.py
toolkits/cosmos_recap/cache_world_pilot_pairs.py
toolkits/cosmos_recap/audit_world_pilot_cache.py
toolkits/cosmos_recap/monitor_world_pilot_cache_and_train.sh
toolkits/cosmos_recap/continue_world_pilot_matrix_after_e0.sh
examples/sft/train_pi05_libero_world_pilot.py
evaluations/eval_pi05_libero_world_pilot.py
```

配置和脚本：

```text
examples/sft/config/pi05_libero_task7_world_pilot_base.yaml
examples/sft/config/pi05_libero_task7_world_pilot_e0.yaml
examples/sft/config/pi05_libero_task7_world_pilot_e1.yaml
examples/sft/config/pi05_libero_task7_world_pilot_e2.yaml
examples/sft/config/pi05_libero_task7_world_pilot_e3.yaml
examples/sft/config/pi05_libero_task7_world_pilot_e4.yaml
examples/sft/config/pi05_libero_task7_world_pilot_e5.yaml
examples/sft/run_pi05_libero_task7_world_pilot_matrix.sh
evaluations/libero/pi05_task7_world_pilot/common.yaml
evaluations/libero/pi05_task7_world_pilot_e0.yaml ... e5.yaml
evaluations/run_pi05_libero_task7_world_pilot_matrix.sh
```

### 12.2 修改文件

```text
rlinf/models/embodiment/openpi/__init__.py
  - 解析 world_pilot config
  - 选择原生 OpenPI 子类
  - 基础 checkpoint 的可选 missing-key 规则

rlinf/data/cosmos_recap/cosmos_value.py
  - 新增 paired latent/action 预测类型
  - 不在 World Pilot 路由解码 value

rlinf/data/cosmos_recap/cosmos_value_server.py
rlinf/data/cosmos_recap/cosmos_subprocess.py
  - 新增 predict_world_pilot_pair RPC

rlinf/data/cosmos_recap/lerobot_training.py
  - 按 task_description 选择 LeRobot episode
  - 加载 paired latent/action，并保持与 E0 相同的 frame index

toolkits/cosmos_recap/cache_cosmos_lerobot.py
  - 复用视频/state reader，生成 43 episode 的 World Pilot paired cache

rlinf/envs/libero/libero_env.py
  - observation 附加 task/trial/decision identity
  - 评测结果附加实际 BDDL/perturbation identity
```

不修改 `rlinf/models/embodiment/openpi_cfg/`，也不在现有 Cosmos/RECAP model 类中继续叠加 World Pilot 逻辑。

### 12.3 新增测试

当前已落地的合同测试为：

```text
tests/unit_tests/test_world_pilot_config_contract.py
```

该测试覆盖 task-id/task-index 映射、E0–E5 arm 字段路由、signed/binary gripper 对齐和
E0/E1/E2/E3/E4/E5 配置合同；cache/online/eval 的更细分测试保留为后续扩展项。

## 13. 实施门禁

### Gate 0：未改模型的 few-shot 评测基准

- 使用原 few-shot evaluator 的 action adapter、图像方向、固定有序 reset state
  和 5-step execution；只增加 task-7 filter，不引入 World Pilot model/worker。
- 加载 `global_step_6000` 及其同目录 norm stats，严格检查 checkpoint keys。
- 保存并核对 50 个 reset-state IDs、第一决策 action 摘要和最终成功明细。
- 结果应与已归档的 26/50 修正链路复测和 28/50 历史结果处于同一能力区间；
  低于 20/50 直接阻断后续 Gate A，而不是用新 E0 掩盖评测回归。

### Gate A：WAM pair 和 cache

- 同一次 Cosmos forward 返回 latent/action，shape 分别为 `[16,2,28,28]` 和 `[16,7]`。
- 相同 input+seed 连续两次输出在给定 tolerance 内一致。
- cache 中不存在 value dataset。
- partial write 不会将不完整 pair 标记为 completed。
- task 7 的 43 个 LeRobot episode、11,494 frames 全部通过 dataset fingerprint、shape、finite、seed、task index=9 和 completion 审计。

### Gate B：动作合同

- Cosmos native normalized action -> Pi0.5 binary gripper -> Pi0.5 norm_stats 的转换有可解释的单元测试；本轮不宣称执行了 physical-action 反归一。
- 16->10 在同频测试中不会将未来第 15 步错误压缩到 Pi0.5 第 9 步。
- continuous dimensions 与 gripper 使用不同插值规则。
- target action 和 action prior 在 dataloader 中互不覆盖。

### Gate C：模型结构

- Dynamics encoder 输出 `[B,64,2048]`。
- Action encoder 输出 `[B,1,1024]`。
- prior/action attention truth table 与第 6.5 节完全一致。
- 插入 prior 前后 10 个 action position IDs 完全相同。
- 输出仍为 10 个 action hidden states，prior 不经过 output projection。
- latent/action input 无梯度，新 module 和 Pi0.5 权重有梯度。
- LS `alpha=0`、AS 关闭时，在固定 noise/time 下与新 E0 路径数值一致。

### Gate D：训练 smoke

1. 单 batch forward/backward，loss/grad finite。
2. 32 个 frame 的小数据过拟合，E0/E3 loss 均显著下降。
3. 每个 arm 运行 100 steps，不保存正式 checkpoint。
4. 核对 optimizer groups、dropout keep fraction、LS residual norm 和 AS token norm。
5. 确认 E0 不要求 cache/WAM runtime，E1–E4 严格要求所需字段。
6. 核对 `num_steps_per_epoch=410`；若与固定 43-episode 数据、7 rank、global batch 28 的预期不符，停止正式训练并重新生成 resolved config。

### Gate E：评测 smoke

- 每个 arm 跑 5 条 task-7 轨迹。
- E1–E4 每个 decision 只有一次 Cosmos pair query。
- E4 在每个 batch 中无 fixed point，并保持 latent/action pair。
- 输出 JSON 记录实际 model/checkpoint keys、pair query 数和无 value 合同。
- 评测结束后 Cosmos subprocess 退出，GPU 显存释放。

只有 Gate A–E 全部通过，才启动 Pilot 5-epoch 主矩阵。

## 14. 结果统计和成功判据

每个轨迹的配对 key：

```text
(suite, task_id, trial_id, perturbation_id, eval_seed)
```

主表报告：

- 每个 training seed 的 ID/OOD success。
- 3-seed mean/std。
- E1/E2/E3/E4 相对 E0 的 paired delta。
- E3 相对 `max(E1,E2)` 的互补差值。
- E3 相对 E4 的 pair-information 差值。
- 按 task/perturbation 分层的 hierarchical paired bootstrap 95% CI：先重采样 training seed，再在 seed 内重采样配对轨迹。

成功判据：

1. E3-E0 平均为正，目标 `>= 2 pp`，且 Formal 的 95% CI 不跨 0。
2. E1-E0 和 E2-E0 的 3-seed 平均均为正。
3. E3 `>= max(E1,E2)`。
4. E4 明显低于 E3，并更接近 E0。

Pilot 只有一个 training seed，即使四个 inference seed 都完成，也不声称“显著复现”；它的目的是确认方向、排除崩溃和决定是否值得扩展三个 training seeds。

## 15. 性能和资源预算

基于已有 task-7 记录：

- Cosmos 约 `0.565 s/sample`。
- 一个 5-epoch task-7 arm 预计约 2.4–3.0 小时（7×L20）；新 cross-attention 会增加一定时间和显存，smoke 后重新校准。

粗略预算：

| 项目 | 规模 | 预估 |
|---|---:|---:|
| task-7 paired cache | 11,494 frames / 43 episodes | 约 1.8 Cosmos GPU-hours；7 GPU 理论约 20–35 分钟加 I/O |
| full LIBERO-10 paired cache | 101,469 frames | 约 15.9 Cosmos GPU-hours；7 GPU 理论约 2.3–3.5 小时 |
| full LIBERO-10 latent storage | 101,469 frames | 约 5.1 GB latent，action/元数据额外小于 0.2 GB |
| Pilot E0–E3 | 4 arms × 1 seed | 以实际训练日志为准 |
| Pilot E4/E5 eval | 2 controls × 4 eval seeds | 复用 E3 checkpoint，不产生训练 GPU-hour |
| Formal E0–E3 | 4 arms × 3 seeds | 以各任务固定 epoch 数重新核算，不沿用旧 2,000-step 预算 |

LIBERO-Plus 评测的轨迹数在安装并生成固定 manifest 后单独核算。不允许用“随机抽到哪个 BDDL 就评哪个”的方式开始高成本正式评测。

## 16. 顺序化执行清单

### Phase 0：不训练的合同审计

- [ ] 复现未续训 `global_step_6000` 的 task-7 few-shot 非零基准，通过 Gate 0。
- [ ] 确认 LeRobot task-7（dataset task index=9）的 20 Hz metadata、episode 清单和 dataset fingerprint。
- [ ] 实测一个 Cosmos action 在 raw Cosmos normalized/OpenPI semantic/Pi0.5-normalized 三个空间的数值。
- [ ] 实现 paired RPC 和 cache schema。
- [ ] 重放 10 个 LeRobot frame，审计 WAM paired latent/action 的确定性和动作空间转换。
- [ ] 通过 Gate A/B。

### Phase 1：模型和 worker

- [ ] 实现 dynamics encoder/LS/action encoder。
- [ ] 实现非对称 suffix mask 和不变的 action positions。
- [ ] 实现 SFT/online eval 两条前向。
- [x] 实现 joint dropout；E4 pair permutation 已移至在线评测控制。
- [ ] 实现严格 checkpoint-key 审计。
- [ ] 通过 Gate C。

### Phase 2：小规模运行

- [ ] 单 batch GPU forward/backward。
- [ ] 32-frame overfit。
- [x] E0–E3 正式训练已完成；E4/E5 不训练。
- [ ] E0–E5 每臂 50 条 eval trajectories × seeds 195–198。
- [ ] 通过 Gate D/E。

### Phase 3：task-7 Pilot

- [ ] 完整生成/审计 43-episode、11,494-frame paired cache。
- [x] 顺序训练 E0–E3，seed 42，5 epochs（2,050 steps）。
- [ ] 启动 E0–E5 评测，seeds 195–198，每 seed 50 trajectories；E4/E5 复用 E3 checkpoint。
- [ ] 输出配对成功率、路径诊断和延迟报告。
- [ ] 根据 E0–E5 结果决定是否启动 Formal 训练。

### Phase 4：Formal-ID

- [ ] 完整生成 clean LIBERO-10 paired cache。
- [ ] 生成固定 clean evaluation manifest。
- [ ] E0–E3 × seeds 42/43/44；E4/E5 复用各自 E3 checkpoint 做评测控制。
- [ ] 完成 clean ID 配对评测与 hierarchical bootstrap。

### Phase 5：Formal-OOD

- [ ] 安装/验收 LIBERO-Plus 和 assets。
- [ ] 完成七类扰动映射审计。
- [ ] 生成固定 Plus manifest。
- [ ] 对 Formal-ID checkpoint 做 zero-shot Plus 评测。
- [ ] 报告七类、Total、ID/OOD drop 和配对 CI。

## 17. 产物目录约定

```text
datasets/derived/world_pilot/paired_cache_v1/
datasets/derived/world_pilot/manifests/

results/pi05_world_pilot_task7_v1/
  e0_baseline/train_seed_42/
  e1_latent/train_seed_42/
  e2_action/train_seed_42/
  e3_full/train_seed_42/
  e4_joint_shuffle/train_seed_42/

reports/pi05_world_pilot_task7_v1_<date>/
  implementation_audit.json
  cache_audit.json
  smoke_report.md
  experiment_report.md
  paired_trajectory_results.parquet
  aggregate_results.json
```

每个正式 run 的 manifest 必须保存：resolved Hydra config、git commit/diff 状态、source/cache/split/norm-stat hashes、Pi0.5/Cosmos checkpoint hashes、Python/Torch/CUDA 版本、GPU 布局和完整 seed manifest。

## 18. 本轮已落地的入口和配置

本轮先落地实验入口，不启动训练。新增内容包括：

```text
examples/sft/train_pi05_libero_world_pilot.py
examples/sft/config/pi05_libero_task7_world_pilot_base.yaml
examples/sft/config/pi05_libero_task7_world_pilot_e0.yaml ... e5.yaml
examples/sft/run_pi05_libero_task7_world_pilot_matrix.sh
evaluations/eval_pi05_libero_world_pilot.py
evaluations/libero/pi05_task7_world_pilot/common.yaml
evaluations/libero/pi05_task7_world_pilot_e0.yaml ... e5.yaml
evaluations/run_pi05_libero_task7_world_pilot_matrix.sh
toolkits/cosmos_recap/cache_world_pilot_pairs.py
toolkits/cosmos_recap/audit_world_pilot_cache.py
tests/unit_tests/test_world_pilot_config_contract.py
```

这些入口具有以下硬校验：

- 训练按任务文本选择 LeRobot episode，并断言 dataset task index=9；不会用 `task_ids=[7]` 选择训练数据。
- 配置固定 43 个 episode、11,494 帧、5 epochs、2,050 optimizer steps；E0 不读取 WAM，E1–E5 必须读取 paired latent/action cache。
- 评测固定 benchmark task id=7、50 个有序 reset states、环境 seed=0，并支持 policy/WAM seeds 195/196/197/198。
- 入口在 `validate_cfg` 初始化 Ray 前检查 World Pilot worker/runner 是否存在；缺少实现时立即报错，绝不回退旧 Cosmos/RECAP。

## 19. 运行时实现进度（2026-08-19）

已参考旧 `pi05_task7_cosmos_recap_openpi_io_v2` 报告中的 OpenPI 继承、gripper、图像方向和 IPC 生命周期实现以下新路径：

```text
rlinf/models/embodiment/openpi/world_pilot_conditioning.py
rlinf/models/embodiment/openpi/world_pilot_action_model.py
rlinf/data/cosmos_recap/world_pilot_cache.py
rlinf/data/cosmos_recap/world_pilot_training.py
rlinf/workers/sft/fsdp_world_pilot_worker.py
rlinf/workers/rollout/hf/openpi_world_pilot_worker.py
rlinf/runners/world_pilot_eval_runner.py
```

其中 paired WAM IPC 使用独立的 `predict_world_pilot_batch` 命令，只传输
`future_visual_latents`、`actions` 和 seeds，不解码/缓存/传输 Cosmos value；训练
数据仍按任务文本选择 43 个 LeRobot episode。E4 的 latent/action pair permutation
在数据集层面使用同一置换索引，保留 latent 与 action 的内部配对关系。

已完成的本地验证：

- 新增 Python 文件全部通过 `py_compile`；
- 新增/修改文件通过 Ruff check/format；
- World Pilot encoder 形状 smoke：latent `[B,16,2,28,28] -> [B,64,2048]`，action prior `[B,16,7] -> [B,1,1024]`；
- 真实 LeRobot task-7 数据读取：43 episodes、11,494 frames，dataset task index=9；
- cache dry-run identity audit 通过；
- task-7 World Pilot config/field-routing/gripper contract tests：6 passed。

Gate C 已通过，正式 Pilot 训练已启动。当前运行状态为：

1. native checkpoint 加载与新增 `world_pilot_*` optional keys 审计：通过；
2. E3 单 batch GPU flow-matching forward：通过，`actions=[1,10,32]`，loss 有限（本轮 smoke 使用 `no_grad`，反传由正式 SFT 再验证）；
3. 真实 Cosmos 子进程 1 帧 paired smoke：通过，返回 latent `[1,16,2,28,28]`、action `[1,16,7]`，IPC 响应不含 value；
4. 完整 43-episode paired cache 已生成（43/43 final、0 partial），HDF5 audit 已通过；E0 baseline 已启动并占用 7 GPUs，E1–E5 由 continuation supervisor 在 E0 checkpoint 完成后顺序接续，避免 arm 间抢占 Ray/GPU。

gripper 合同已锁定为 Pi0.5 few-shot 的 `[0,1]` 原始值（真实 LeRobot 数据已校验为
`{0,1}`）。Cosmos 的 `-1=open,+1=closed` 在 cache/model adapter 中转换为
OpenPI 的 `1=open,0=closed`，再使用同一 action norm_stats 标准化；gripper 不做线性插值。

## 20. 训练停止与当前评测安排（2026-08-20）

- E0 baseline、E1 latent、E2 action、E3 full 的 seed-42 `global_step_2050`
  checkpoint 已生成并通过路径预检。
- E4 原计划训练在约 `482/2050` steps 时停止，未生成可用 checkpoint；该部分结果
  不进入比较表。E5 未启动训练。
- E4/E5 评测均加载 E3 的 `full` checkpoint：E4 使用在线 paired shuffle，E5
  使用在线 zero latent/action prior。两者不改变模型训练状态。
- 评测入口为
  `evaluations/run_pi05_libero_task7_world_pilot_matrix.sh`，默认覆盖
  `e0,e1,e2,e3,e4,e5` 和 policy/WAM seeds `195,196,197,198`。评测输出目录为
  `results/pi05_world_pilot_task7_v1_eval/`，其中 JSON 的
  `world_pilot.intervention_mode` 字段记录 E4/E5 的实际控制模式。
- 已完成 9 项 World Pilot contract tests、Hydra E0–E5 配置解析、shell 语法检查及
  六臂单 seed dry-run；六个评测命令均解析到存在的 checkpoint。

完整 24 次评测结果已记录在
`reports/pi05_world_pilot_task7_results_20260821.md`，对应 JSON 位于
`results/pi05_world_pilot_task7_v1_eval/`。
