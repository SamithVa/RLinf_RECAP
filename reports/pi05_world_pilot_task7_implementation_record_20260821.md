# π0.5 × World Pilot Task 7 实现记录

本文记录 task 7 实验中已经落地并验证过的实现。它以当前代码为准，补充和修正
`pi05_world_pilot_execution_plan_20260817.md` 中仍属于设计阶段的内容。

## 1. 实验范围

实验使用 π0.5 few-shot checkpoint，在 LIBERO-10 的单个任务上训练和评测：

```text
benchmark task_id: 7
task_name: LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket
training dataset task_index: 9
```

这里的两个 ID 必须区分：LIBERO benchmark 的环境任务 ID 是 7，LeRobot 数据集中的
任务索引是 9。训练数据按照归一化后的任务文本选择，不能直接用 benchmark
`task_id=7` 读取 LeRobot 数据。

使用的基础 checkpoint 是：

```text
model/Pi05_few_shot_libero/global_step_6000
```

训练数据包含该任务的全部 43 个 episode，共 11,494 帧。E0–E3 使用相同数据、
seed、训练轮数和 checkpoint 选择规则；E4/E5 是评测控制组，不单独训练。

## 2. 实验矩阵和最终结果

| Arm | 训练内容 | 评测条件 | 平均 success_once |
|---|---|---|---:|
| E0 baseline | 原生 π0.5 SFT，不读取 WAM | 无 WAM | 69.0% |
| E1 latent steering | 训练 future latent 分支 | 在线 future latent | 82.5% |
| E2 action steering | 训练 action prior 分支 | 在线 anticipated action | 85.5% |
| E3 full | 同时训练两个分支 | 在线 paired latent/action | 91.0% |
| E4 joint shuffle | 不训练，复用 E3 checkpoint | 联合打乱 latent/action 样本 | 86.0% |
| E5 zero condition | 不训练，复用 E3 checkpoint | 同时置零 latent/action | 85.0% |

评测使用环境 seed `0`、50 个有序 reset states，以及 policy/WAM seeds
`195,196,197,198`。完整逐 seed 结果见
`reports/pi05_world_pilot_task7_results_20260821.md`。

E3 比 E0 高 22.0 个百分点，并比两个单分支中较高者再高 5.5 个百分点。E4/E5
仍明显高于 E0，因此控制组表明模型具有较强鲁棒性，不能仅凭本轮结果断言它在
推理时必须依赖精确配对的 WAM 信息。

## 3. 总体数据流

每个观测只调用一次冻结的 Cosmos WAM，并同时得到一对输出：

```text
(observation, language, state)
              │
              ▼
Frozen Cosmos WAM
              │
              ├── future_visual_latent: [B, 16, 2, 28, 28]
              └── anticipated_action_raw: [B, 16, 7]
```

`future_visual_latent` 与 `anticipated_action_raw` 必须来自同一次 WAM forward，
不能分别采样。task 7 中 latent 的第二维 `2` 表示 wrist/primary 两个视角，
不是时间维度；latent 的通道数为 16，空间分辨率为 28×28。

训练时缓存上述 paired 输出，推理时由 rollout worker 在线生成同样的 paired 输出。
Cosmos value 在本实验中完全禁用：不解码、不缓存、不通过 IPC 传输、不进入模型。

## 4. 动作合同和对齐

Pi0.5/OpenPI 的 action 是 7 维，horizon 为 10；Cosmos 输出 horizon 为 16。
两者频率均为 20 Hz，训练和评测各执行 Pi0.5 输出的前 5 个动作。

动作维度为 6 个连续位姿维度加 1 个 gripper 维度。对齐过程如下：

1. 连续维度使用真实物理时间位置进行线性插值，从 16 步对齐到 10 步。
2. gripper 使用 nearest/zero-order hold，不能线性插值。
3. Cosmos 的 gripper 语义为 `-1=open, +1=closed`。
4. OpenPI 的语义为 `[0,1]`，其中 `1=open, 0=closed`。
5. 因此转换必须显式执行 `raw < 0 -> 1`、`raw >= 0 -> 0`，再进行 OpenPI
   action normalization。

`world_pilot_conditioning.py` 中的 `align_world_pilot_actions` 和
`normalize_world_pilot_action_prior` 是唯一的模型侧动作转换入口。模型不会把
未经转换的 signed Cosmos action 当作 OpenPI action 使用。

## 5. 模型继承和工厂接入

模型类型仍然是原生：

```yaml
model_type: openpi
```

不能用 `cfg_model` 伪造新的 `model_type`。实现方式是继承原生 OpenPI/Pi0.5：

```text
WorldPilotOpenPi0Config(OpenPi0Config)
OpenPi0ForWorldPilotActionPrediction(OpenPi0ForRLActionPrediction)
```

模型工厂根据嵌套的 `world_pilot` 配置选择原生模型、Cosmos-RECAP 模型或
World Pilot 模型。加载原生 checkpoint 时，只允许新增的
`world_pilot_*` 参数缺失；其他 unexpected/missing keys 都应直接报错。

实际代码位置：

```text
rlinf/models/embodiment/openpi/__init__.py
rlinf/models/embodiment/openpi/world_pilot_action_model.py
rlinf/models/embodiment/openpi/world_pilot_conditioning.py
```

## 6. Latent Steering 的实际实现

### 6.1 Dynamics Encoder

实际 task 7 代码将 `[B,16,2,28,28]` 编码为 `[B,64,2048]`：

```text
[B, C=16, V=2, H=28, W=28]
  → 每个 view 分开处理
  → adaptive_avg_pool2d((4, 8))  # 每个 view 32 个 token
  → LayerNorm(16)
  → Linear(16, 512) + GELU
  → Linear(512, 2048) + LayerNorm
  → 加 view embedding、空间位置 embedding、future type embedding
  → 拼接两个 view，得到 64 个 future tokens
```

这不是原执行计划中曾提出的 learned-query resampler。对 task 7，应以自适应
平均池化版本为准。

### 6.2 注入位置

future tokens 不追加到 VLM prefix，也不改变 prefix 长度。它们通过一次
residual cross-attention 注入原生 Pi0.5 的 PaliGemma prefix，位置在进入第一个
PaliGemma Transformer block 之前：

```text
H0 = native_pi05.embed_prefix(observation, prompt, state)
D  = dynamics_encoder(future_visual_latent)
R  = cross_attention(LN(H0), LN(D))
H0' = H0 + tanh(residual_scale) * output_projection(R)
```

cross-attention 使用宽度 2048、8 个 head。`residual_scale` 零初始化，使新增
分支在训练初期接近原生 π0.5。future latent 输入在 adapter 前 detach，WAM 不接收
梯度。

## 7. Action Steering 的实际实现

### 7.1 Action prior encoder

对齐并归一化后的 `[B,10,7]` action prior 被压缩为一个 `[B,1,1024]` token：

```text
[B, 10, 7]
  → Linear(7, 256)
  → 加长度为 10 的 temporal position embedding
  → 2 层 pre-norm TransformerEncoder，width=256，4 heads
  → 对 10 个 hidden states 做 mean pooling
  → LayerNorm + Linear(256, 1024)
  → [B, 1, 1024]
```

这里没有 CLS token；原执行计划中的 CLS pooling 不是最终 task 7 实现。

### 7.2 Action Expert 序列和 mask

启用 AS 后，Action Expert 的 suffix 从原生的 10 个 noisy action tokens 变为：

```text
[action_prior_token, noisy_action_0, ..., noisy_action_9]
```

prior token：

- 使用独立的 action type embedding；
- 不加入 flow noise；
- 不参与 action loss；
- 不用于初始化 flow trajectory；
- 每次 flow denoising 都重新嵌入；
- 最终只读取后面的 10 个 action hidden states。

attention mask 保持条件 prefix 语义：prior 可以读取 VLM prefix 和自身，
noisy action 可以读取 VLM prefix、prior 和动作序列；prior 不能读取 noisy
actions。为了保持原生 Pi0.5 的 action rotary position，代码将整个 suffix 的
position IDs 向前移动一个位置，使原来的 `action_0 ... action_9` 仍使用原生
位置，prior 占据紧邻其前的位置。

## 8. Condition Dropout

实际配置为 `dropout=0.3`，但 E1/E2/E3 的模式不同：

| Arm | `use_latent` | `use_action` | `condition_dropout_mode` |
|---|---:|---:|---|
| E1 | true | false | `latent` |
| E2 | false | true | `action` |
| E3 | true | true | `joint` |

`joint` 模式对每个样本采样一个 mask，同时保留或丢弃 latent 与 action pair。
latent 被丢弃时关闭 cross-attention 的 key；action 被丢弃时不删除 token，而是
使用 learned null action-prior token，保证 suffix 长度不变。

## 9. 训练数据、worker 和 loss

`WorldPilotLeRobotTrainingDataset` 读取原生图像、state、prompt 和 action，同时
从 paired HDF5 cache 读取 latent/action。由于 OpenPI 的 observation transform
会丢弃未知字段，`PreserveWorldPilotFieldsDataset` 在 transform 后重新挂载
`world_pilot_future_latent` 和 `world_pilot_action_prior`。

DataLoader 输出：

```text
(observation, actions, extras)
extras = {
    "world_pilot_future_latent": ...,
    "world_pilot_action_prior": ...,
}
```

FSDP worker 将 extras 放到 device 后调用原生 SFT forward。loss 完全是 Pi0.5
原有 flow-matching MSE，不增加 value、candidate ranking、latent reconstruction、
action imitation 或 prior matching loss。task 7 使用 full Pi0.5 fine-tuning，
不是只训练 action expert。

实际 task 7 训练配置：5 epochs、2,050 optimizer steps、global batch 28、micro
batch 1、7 GPUs；基础学习率 `1e-5`，action head `2.5e-5`，新增
`world_pilot_*` 参数 `5e-5`，warmup 500，gradient clip 1.0。

## 10. 在线评测

rollout worker 仅对 E1–E5 启动 Cosmos WAM。每次决策：

1. 从环境取得 OpenPI 方向的 wrist/primary 图像。
2. 在送入 Cosmos 前反转水平图像方向，使 Cosmos 与训练 cache 使用同一视角。
3. 将 state 转成 Cosmos proprio 格式。
4. 调用 `predict_world_pilot_batch`，取得 paired latent/action。
5. 转换 signed gripper，附加到 OpenPI observation。
6. Pi0.5 生成 horizon=10 的动作，只执行前 5 步。

E4 使用一个 batch 内的同一循环置换同时打乱 latent 和 action，保留二者内部
配对但破坏与当前 observation 的对应关系。E5 将两者同时置零。两种干预均在
rollout 侧完成，不修改模型参数。

## 11. 复现入口

训练矩阵：

```bash
export RLINF_WORLD_PILOT_TRAIN_SEEDS=42
export RLINF_WORLD_PILOT_ARMS=e0,e1,e2,e3
bash examples/sft/run_pi05_libero_task7_world_pilot_matrix.sh
```

评测矩阵：

```bash
export RLINF_WORLD_PILOT_TRAIN_SEED=42
export RLINF_WORLD_PILOT_EVAL_SEEDS=195,196,197,198
bash evaluations/run_pi05_libero_task7_world_pilot_matrix.sh
```

E4/E5 不应加入训练矩阵；评测脚本会复用 E3 checkpoint。

## 12. 关键门禁

在启动正式训练前必须确认：

1. task text 选择到 43 个 episode，dataset task index 为 9。
2. paired cache 的 schema、frame 连续性、shape 和 finite 检查通过。
3. latent `[B,16,2,28,28]` 编码到 `[B,64,2048]`。
4. action `[B,16,7]` 对齐到 `[B,10,7]`，gripper 保持 `[0,1]` 语义。
5. E0 不读取 WAM；E1/E2/E3 只读取各自启用的分支。
6. 原生 action hidden 仍为 10 个，prior token 不进入 loss。
7. checkpoint 审计只允许 `world_pilot_*` 新参数缺失。
8. Cosmos IPC 响应不含 value，WAM 参数无梯度。

## 13. 代码索引

```text
rlinf/models/embodiment/openpi/world_pilot_action_model.py
rlinf/models/embodiment/openpi/world_pilot_conditioning.py
rlinf/data/cosmos_recap/world_pilot_training.py
rlinf/data/cosmos_recap/world_pilot_cache.py
rlinf/workers/sft/fsdp_world_pilot_worker.py
rlinf/workers/rollout/hf/openpi_world_pilot_worker.py
rlinf/runners/world_pilot_eval_runner.py
examples/sft/config/pi05_libero_task7_world_pilot_base.yaml
examples/sft/config/pi05_libero_task7_world_pilot_e0.yaml ... e5.yaml
evaluations/libero/pi05_task7_world_pilot/
```

