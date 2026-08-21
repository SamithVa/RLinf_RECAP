# 将 World Pilot 的 Latent Steering 和 Action Steering 接入 π0.5

本指南面向希望在自己的训练框架中迁移 World Pilot 的工程师。它抽象自一个已经
完成的 π0.5 单任务实验，只保留可迁移的接口、张量合同和实现顺序；不依赖某台
机器的目录、checkpoint、Ray 集群或实验结果。

## 1. 先确定迁移边界

只实现两条 conditioning pathway：

```text
Latent Steering:  future visual latent → VLM residual cross-attention
Action Steering: anticipated action → one action-prior token
```

第一版应明确禁用 value、Best-of-N、候选动作排序、value gating、advantage
conditioning、WAM 联合训练、future latent 重建损失和 action imitation loss。
训练目标继续使用 π0.5 原生 flow-matching loss。

## 2. 不要创建新的 model_type

保留原生模型类型，例如：

```yaml
model_type: openpi
```

在原生 Pi0.5 配置上增加嵌套配置：

```yaml
world_pilot:
  enabled: true
  use_latent_steering: true
  use_action_steering: true
  condition_dropout_prob: 0.3
  condition_dropout_mode: joint
```

推荐继承原生 OpenPI 配置和 action-prediction model，而不是复制一份 Pi0.5：

```python
class WorldPilotOpenPi0Config(OpenPi0Config):
    world_pilot: WorldPilotConfig


class OpenPi0ForWorldPilotActionPrediction(OpenPi0ForRLActionPrediction):
    ...
```

这样可以复用原生的图像、文本、state embedding，flow schedule、normalization、
action projection 和 sampling cache，只在两个明确的接口处插入 World Pilot 条件。

## 3. 先固定跨模型数据合同

每个观测只运行一次冻结 WAM，并同时得到：

```text
future_visual_latent
anticipated_action
```

两者必须来自同一次 forward。建议将它们作为一条 paired record 保存，并附带
`sample_id`、frame index、camera order、WAM denoising steps、horizon、频率和
action representation。训练和推理必须使用同一合同。

WAM 输入必须严格因果，只能使用当前时刻可获得的图像、语言和 state。禁止使用
未来真实图像、expert future action、成功标签、return 或 value。

### 3.1 Latent 合同示例

实际迁移版本使用：

```text
[B, C=16, V=2, H=28, W=28]
```

其中 `V=2` 是固定的 wrist/primary view 顺序，不是时间维度。你的 WAM 若使用
不同 shape，应在 adapter 中显式处理，不要让 Pi0.5 主干猜测维度含义。

### 3.2 Action 合同示例

Pi0.5 action 为 7 维、horizon=10；WAM 可输出不同 horizon。对齐时：

- 连续位姿维度按真实物理时间线性插值；
- gripper 使用 nearest 或 zero-order hold；
- discrete/mode 维度使用 nearest；
- 尾部超出 WAM horizon 时保持最后命令。

不要直接把 WAM action 当成 π0.5 最终 action。先转换 embodiment、坐标系、频率
和归一化语义。

## 4. 统一 gripper 语义

这是最容易让 steering 看起来失效的接口之一。示例合同如下：

| 来源 | open | closed |
|---|---:|---:|
| Cosmos signed action | -1 | +1 |
| Pi0.5/OpenPI raw action | 1 | 0 |

转换应为：

```python
openpi_gripper = (cosmos_gripper < 0).astype(float)
```

转换后再使用 Pi0.5 的 action normalization statistics。gripper 不参与连续线性
插值；训练 cache、在线 WAM、模型 adapter 和环境 action adapter 必须使用同一语义。

## 5. Latent Steering：接入 VLM 前端

### 5.1 Dynamics encoder

将每个 view 的 latent 变为固定数量 token。实际验证过的轻量实现是：

```text
latent [B,16,2,28,28]
  → 每个 view 分开排列
  → adaptive_avg_pool2d((4,8))
  → 32 tokens/view
  → LayerNorm(16)
  → Linear(16,512) + GELU
  → Linear(512,2048) + LayerNorm
  → view embedding + spatial position embedding + type embedding
  → 64 future tokens, width=2048
```

不要把 learned-query resampler 或视觉 token 拼接到 VLM prefix 当成默认实现；
这份指南采用的是上面已经验证过的固定池化版本。

### 5.2 Residual cross-attention

先沿用原生 Pi0.5 产生 prefix：

```python
h = native_model.embed_prefix(observation, prompt, state)
```

然后在进入第一个 PaliGemma Transformer block 之前执行一次：

```python
future = dynamics_encoder(latent)
delta = cross_attention(layer_norm(h), layer_norm(future))
h = h + torch.tanh(residual_scale) * output_projection(delta)
```

推荐设置：prefix width=2048、8 个 attention heads、一次 cross-attention、
`residual_scale` 零初始化。不要增加 prefix 长度；future token 只作为
cross-attention 的 key/value。对 padding 的 prefix position 使用原生 mask。

WAM latent 在 adapter 前 detach。这样训练只更新 dynamics encoder、cross-attention
和 Pi0.5，不会更新 WAM。

## 6. Action Steering：接入 Action Expert

### 6.1 Action prior encoder

先把 WAM trajectory 对齐并归一化到 Pi0.5 action 语义，再压缩为一个 token：

```text
[B,10,7]
  → Linear(7,256)
  → temporal position embedding
  → 2-layer pre-norm TransformerEncoder, width=256, heads=4
  → mean pooling over the 10 steps
  → LayerNorm + Linear(256,1024)
  → [B,1,1024]
```

这里使用 mean pooling，不使用 CLS token。单 token 是条件摘要，不是 10 个额外的
逐步 action token，也不是 flow trajectory 初始化。

### 6.2 插入位置

原生 Pi0.5 Action Expert 输入是 10 个 noisy action tokens。启用 AS 后改为：

```text
[prior_token, noisy_action_0, ..., noisy_action_9]
```

prior token 需要独立的 type embedding，不加 flow noise，不参加 action loss。模型
输出时只取后面的 10 个 action hidden states，因此原生 action output shape 不变。

### 6.3 Attention mask 和位置 ID

至少保证以下可见性关系：

| Query | 可读取的 Key |
|---|---|
| prior | VLM prefix、prior 自身 |
| action_0 | VLM prefix、prior、action_0 |
| action_i | VLM prefix、prior、原生 action mask |

prior 不应读取当前 flow step 的 noisy actions。若暂时无法实现非对称 mask，必须
将该差异记录为实验限制。

新增 prior token 后，不要让原来的 action positions 整体后移。一个可行实现是把
整个 suffix 的 position IDs 向前移一位，让 `action_0 ... action_9` 保持原生位置，
prior 占用紧邻其前的位置。

## 7. Condition dropout

保留序列长度，使用 learned null condition：

- latent drop：关闭 cross-attention 的 key；
- action drop：使用 learned null prior token；
- joint drop：使用同一个 per-sample mask 同时处理 latent 和 action。

推荐起始值为 `0.3`。单分支实验可以分别使用 `latent` 和 `action` dropout；双分支
实验使用 `joint`。dropout 只在训练阶段启用，评测时不随机丢弃条件。

## 8. 训练接线

让 dataset 返回原生 observation/actions 外的两个显式字段：

```text
world_pilot_future_latent
world_pilot_action_prior
```

如果原生 observation transform 会丢弃未知字段，使用一个 wrapper 在 transform 后
重新挂载这两个字段。worker 将字段搬到 device，调用原生 SFT forward；不要在 worker
中复制 flow-matching loss。

模型 forward 的逻辑应是：

```text
prepare native observation
→ sample native flow noise/time
→ embed_prefix (+ optional latent steering)
→ embed_suffix (+ optional action prior)
→ native Pi0.5 transformer
→ keep only native action hidden states
→ native action output projection
→ native flow-matching MSE
```

推荐先 full fine-tune Pi0.5。若使用 LoRA，所有对照组必须采用完全相同的 LoRA
范围、rank 和学习率设置。新增 adapter 可以使用较高学习率，但不要通过额外 loss
改变实验问题。

## 9. 最小实验矩阵

| Arm | Latent Steering | Action Steering | 用途 |
|---|---:|---:|---|
| E0 | 否 | 否 | 原生 Pi0.5 SFT baseline |
| E1 | 是 | 否 | 测试 latent 分支 |
| E2 | 否 | 是 | 测试 action 分支 |
| E3 | 是 | 是 | 测试双路径互补 |

四组必须使用同一个初始化 checkpoint、同一数据、同一训练步数、同一增强、同一
checkpoint 选择规则和同一评测协议。错误条件的 shuffle/zero 应作为评测控制，
不额外训练一套模型：

- `joint_shuffle`：联合置换 paired latent/action，破坏 observation 对应关系；
- `zero`：同时置零 latent/action，保留 E3 的模型参数。

## 10. 在线推理生命周期

每次决策只调用一次 WAM：

```text
observation
  → 与训练一致的图像方向/预处理
  → WAM paired forward
  → action convention conversion
  → Pi0.5 prefix cache（latent 只编码一次）
  → 每个 flow denoising step 重新嵌入 action prior
  → 输出原生 Pi0.5 action horizon
  → 按环境执行前若干步
```

不要把 action prior 放进只建立一次的 prefix cache；它需要随 suffix 在每个 flow
step 参与计算。不要在推理时把 WAM trajectory 直接替换 Pi0.5 的 flow trajectory。

## 11. 数据增强和图像方向

离线 cache 的 latent 与 Pi0.5 图像 token 必须对应同一几何视图。首版应关闭随机
crop/rotation，使用固定 resize；如果在线使用随机几何增强，则 WAM 和 Pi0.5 必须
接收完全相同的变换。

如果 WAM 和 Pi0.5 的水平图像方向约定相反，在 WAM 边界做一次显式 horizontal flip，
并在训练 cache 和在线推理中保持一致。不要只翻转其中一个 view，也不要在模型内部
隐式修正。

## 12. 必做检查

在完整训练前先用一个 batch 验证：

1. latent shape 和 view 顺序正确；
2. latent encoder 输出 `[B,64,2048]`；
3. action encoder 输出 `[B,1,1024]`；
4. action 对齐后的 gripper 值仍符合 Pi0.5 语义；
5. 原生 action 输出仍为 `[B,10,7]`；
6. prior token 不进入 loss；
7. WAM 参数没有 gradient；
8. 关闭 steering 时路径和原生 baseline 一致；
9. paired cache 没有未来观测、expert future action 或 value 字段；
10. 各分支的 checkpoint 加载只允许新增 World Pilot 参数缺失。

## 13. 常见错误

| 错误 | 后果 | 修正 |
|---|---|---|
| 用 `cfg_model` 替代 `model_type: openpi` | 绕开原生 OpenPI 工厂和 checkpoint contract | 继承原生 OpenPI，并增加 nested config |
| 把 `V=2` 当作 latent 时间维 | view/token 语义错误 | 固定 view 顺序并分别池化 |
| gripper 直接传入 signed Cosmos 值 | 开合方向反转 | 先转换到 Pi0.5 `[0,1]` 语义 |
| gripper 做线性插值 | 产生不存在的中间命令 | nearest/zero-order hold |
| 使用 CLS pooling或逐步 prior tokens | 偏离已验证的 action steering 接口 | 2-layer Transformer + mean pooling + one token |
| 将 prior 作为 flow 初始化 | 无法区分 action steering 与 trajectory initialization | prior 只作为条件 token |
| 把 prior 放进 prefix cache | 后续 flow step 条件处理错误 | 每个 denoising step 重新嵌入 suffix prior |
| 新增 token 后整体后移 action positions | 改变原生 rotary position | 保留 action_0..action_9 的原生位置 |
| shuffle 时分别打乱 latent 和 action | 同时破坏 pair 内部关系 | 使用同一 permutation 联合打乱 |
| 训练和推理图像方向不同 | latent 与 VLM token 空间错位 | 在 WAM 边界统一方向和增强 |

## 14. 交付标准

当 E1、E2、E3 在相同训练和评测协议下完成，并且 E3 不低于两个单分支，同时
错误条件控制低于 E3 时，可以认为两条接入路径已经连通。若错误条件仍然接近
E3，应进一步检查 residual scale、condition dropout、prior normalization、
图像方向和 paired cache 对齐；不要立即把收益归因于 WAM 的精确信息利用。
