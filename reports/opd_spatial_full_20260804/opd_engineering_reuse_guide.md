# RLinf OPD 训练、评估与跨模型/环境复用工程指南

本文记录本次 OPD 实验在 RLinf 中的完整工程实现，目标是让维护者能够：

1. 在相同的 OpenVLA-OFT × LIBERO 设置上复现实验；
2. 将 OPD 迁移到新的 embodied 环境；
3. 将 OPD 迁移到新的离散动作 VLA，或判断一个连续动作模型是否具备迁移条件；
4. 理解 7 GPU 优化、检查点、批量评估和故障恢复的边界。

本文是工程实现说明，不替代[实验结果报告](experiment_report.md)。公共使用教程见
[中文 OPD 文档](../../docs/source-zh/rst_source/examples/embodied/opd.rst)，终端
Metric Table 的逐字段解释见[指标参考](../../docs/source-zh/rst_source/reference/metrics.rst)。

## 1. 实现快照与适用范围

### 1.1 本实验的软件和硬件

| 项目 | 本实验取值 |
|---|---|
| RLinf 分支 | `agent/opd-implementation` |
| OPD 基础实现 | `f469f9a5 feat(embodiment): add OpenVLA-OFT OPD training` |
| 7 GPU 优化实现 | `fbf25c49 feat: optimize seven-GPU OPD training` |
| Python 环境 | `./.venv_opd`，Python 3.11.14 |
| PyTorch / CUDA | PyTorch 2.6.0+cu124 / CUDA 12.4 |
| FlashAttention | 2.7.1.post1，本实验中单独安装 |
| Ray | 2.56.1 |
| Transformers | 4.40.1 |
| LIBERO / robosuite | 0.1.0 / 1.4.1 |
| MuJoCo | 3.9.0 |
| GPU | 7 × NVIDIA L20，单卡 46,068 MiB，驱动 570.172.08 |
| CPU / 主存 | 128 逻辑 CPU，503.6 GiB 主存 |
| EGL | NVIDIA EGL；本机辅助环境位于 `/private/nvidia-egl/570.172.08/env.sh` |

不要复制 `.venv_opd` 到其他机器。应在目标机器上按模型和环境重新创建虚拟环境，
再把上表作为版本排查基准。

### 1.2 当前已经支持和验证的组合

| 维度 | 当前训练实现 | 本实验实际验证 |
|---|---|---|
| Actor 模型 | `openvla`、`openvla_oft` | `openvla_oft` |
| Teacher | 与 actor 共享 replay/log-prob 接口的冻结模型 | 同架构 OpenVLA-OFT teacher |
| Actor 后端 | FSDP | 7-rank FSDP |
| Rollout 后端 | Hugging Face | Hugging Face |
| OPD 信号 | token-level log probability | 8 × 7 个 action token/chunk |
| 环境 | 理论上可接任意 RLinf embodied env；需满足 mask 契约 | LIBERO-Spatial |
| 执行模式 | rollout 后 teacher 打分的同步 runner | 单机、阶段共置 |
| 训练 pipeline | 不支持 | 关闭 |
| Critic / reward model | OPD 不需要 | 均关闭 |

当前的“跨环境”成本通常较低，因为 OPD 数学不读取环境 reward；“跨模型”成本取决于
新模型能否对**自己已经采样的同一动作**重新计算逐 token 或逐动作 log probability。
扩散策略等无法给出可比 likelihood 的模型不能只靠改 YAML 接入。

## 2. 最短复现路径

### 2.1 安装环境

在干净环境中使用 RLinf 的安装入口：

```bash
bash requirements/install.sh embodied \
  --model openvla-oft \
  --env libero \
  --venv .venv_opd
```

本实验的 FlashAttention 是单独安装的。安装后至少验证以下导入和版本：

```bash
.venv_opd/bin/python - <<'PY'
import flash_attn
import ray
import torch
import transformers

print("torch", torch.__version__, "cuda", torch.version.cuda)
print("ray", ray.__version__)
print("transformers", transformers.__version__)
print("flash_attn", flash_attn.__version__)
PY
```

如果安装器报告某个包的 `RECORD file is invalid`，说明现有虚拟环境的包元数据已损坏，
不是 OPD 代码错误。优先新建干净 venv；必须保留环境时，只修复报错的包，再继续安装，
不要反复覆盖整个环境。

### 2.2 模型目录

默认目录结构为：

```text
./model/
├── RLinf-OpenVLAOFT-LIBERO-130-Base-Lora/  # student/baseline
└── RLinf-OpenVLAOFT-LIBERO-130/            # frozen teacher
```

下载命令：

```bash
mkdir -p ./model
hf download RLinf/RLinf-OpenVLAOFT-LIBERO-130-Base-Lora \
  --local-dir ./model/RLinf-OpenVLAOFT-LIBERO-130-Base-Lora
hf download RLinf/RLinf-OpenVLAOFT-LIBERO-130 \
  --local-dir ./model/RLinf-OpenVLAOFT-LIBERO-130
```

模型位于其他目录时，设置父目录：

```bash
export RLINF_OPD_MODEL_DIR=/absolute/path/to/model
```

Student 和 teacher 的动作定义、离散 token vocabulary、action chunk 形状及
`unnorm_key` 必须一致。本实验使用 `libero_130_no_noops_trajall`。

### 2.3 三步工程冒烟测试

一个新移植至少应运行 3 个短 step：第一步验证 rollout/teacher/backward，第二和第三步
验证更新后权重同步以及模型重复销毁、重建和主存回收。

```bash
RLINF_EXTRA_OVERRIDES='env.train.rollout_epoch=1 env.train.max_episode_steps=8 env.train.max_steps_per_rollout_epoch=8 actor.micro_batch_size=8 actor.global_batch_size=56 actor.opd_teacher_micro_batch_size=8' \
STEPS=3 SAVE_INTER=-1 \
bash examples/embodiment/run_opd_7gpu.sh
```

只跑 fresh step 1 不会覆盖“更新后 actor → rollout 同步”路径，因为新运行会跳过冗余的
初始权重同步。因此，1 step 可以检查显存和基本反向传播，但不能作为完整生命周期验收。

### 2.4 正式训练与 TensorBoard

本实验的实际启动参数是 200 step、每 10 step 保存：

```bash
STEPS=200 SAVE_INTER=10 \
bash examples/embodiment/run_opd_7gpu.sh
```

另开终端实时查看：

```bash
source .venv_opd/bin/activate
tensorboard --logdir ./logs --host 0.0.0.0 --port 6006
```

优先观察：

- `env/success_once`：训练环境在线成功率；
- `train/actor/opd_reverse_kl`：应整体下降并趋于稳定；
- `train/actor/grad_norm`：排查梯度爆炸或完全消失；
- `time/step`、`time/generate_rollouts`、`time/cal_adv_and_returns`、
  `time/actor_training`、`time/sync_weights`：定位吞吐瓶颈。

## 3. OPD 数学与代码语义

### 3.1 同一 on-policy 动作的三次打分

对 student 在状态 `s` 上实际采样的动作 token `a`，保存 rollout 时 student 的
log probability：

```text
q_old = log π_student_old(a | s)
```

rollout 结束后，冻结 teacher 不重新生成动作，只 replay 同一份 `a`：

```text
q_teacher = log π_teacher(a | s)
```

OPD dense reward/advantage 为：

```text
A_OPD = q_teacher - q_old
```

Actor 训练时再次 replay 同一动作，得到当前参数下的 `q_theta`，优化：

```text
L_OPD = mean_masked(-q_theta * stop_gradient(A_OPD))
```

因此：

- `A_OPD > 0` 表示 teacher 比 rollout student 更偏好该 token，更新会提高该 token
  的概率；
- `A_OPD < 0` 表示 teacher 相对不偏好该 token，更新会降低其概率；
- 环境 reward 不参与 `A_OPD`，但环境 termination/success 决定哪些 token 被 mask；
- `advantages` 必须保持原始尺度，不能做 batch normalization。

实现位置：

- [`compute_opd_advantages`](../../rlinf/algorithms/advantages.py)：计算
  `teacher_logprobs - prev_logprobs`，转为 float32，并恢复 action-chunk 形状；
- [`compute_opd_actor_loss`](../../rlinf/algorithms/losses.py)：detach dense reward，
  应用 token mask 并计算 policy loss；
- [`registry.py`](../../rlinf/algorithms/registry.py)：OPD 绕过通用 embodied advantage
  预处理，避免 token 维被压平或广播；
- [`utils.py`](../../rlinf/algorithms/utils.py)：要求 OPD advantage 与当前 log-prob
  形状完全一致。

Worker 返回的 `actor/opd_reward` 是 `q_teacher - q_old` 的 masked mean；
`actor/opd_reverse_kl` 是它的相反数。写入 TensorBoard 后对应 tag 会增加 `train/`
前缀。两者应满足近似 `train/actor/opd_reverse_kl = -train/actor/opd_reward`。
`train/actor/policy_loss` 的绝对值和正负号本身不是成功率，不能据此单独选模型。

### 3.2 Tensor 形状契约

定义：

- `B`：一次模型调用的环境 batch；
- `C`：`num_action_chunks`；
- `D`：每个 chunk 的动作 token 数，本实验等于 action dimension 7；
- `T = max_steps_per_rollout_epoch / C`：一个 rollout epoch 的 chunk-step 数。

模型 rollout 输出允许暂时把 token 展平为 `[B, C*D]`，但 actor 训练前的语义形状必须为
`[N, C, D]`，其中 `N` 是 time 和 trajectory batch 展平后的样本数。

关键约束：

| 数据 | 语义形状 | 生产者 | 消费者 |
|---|---|---|---|
| `actions` | `[B, C, action_dim]` | student rollout | 环境 |
| `prev_logprobs` | `[B, C*D]` 或等价布局 | student rollout | advantage、训练 |
| `forward_inputs.action_tokens` | `[B, C, D]` | student rollout | teacher/current student replay |
| `teacher_logprobs` | 与 `prev_logprobs` 完全一致 | frozen teacher | advantage |
| `advantages` | `[N, C, D]` | OPD advantage | OPD loss |
| `loss_mask` | `[N, C]`，随后扩展 token 维 | 环境 dones | OPD loss |
| `q_theta/logprobs` | `[N, C, D]` | current student replay | OPD loss |

如果 rollout 附带一个 bootstrap time step，OPD 在生成 advantage 和训练 batch 时将其裁掉。
任何 teacher/student token 数、chunk 数或 batch 顺序不一致都会主动触发 assertion，不能用
reshape 强行掩盖。

### 3.3 Mask 和 episode 约束

当前 actor 只在训练环境同时满足以下条件时，从 `dones` 构造 `loss_mask` 和
`loss_mask_sum`：

```yaml
env:
  train:
    auto_reset: false
    ignore_terminations: false
```

OPD loss 又强制要求这两个 mask 存在。因此新环境在不修改 actor 的情况下，应使用上述
设置，并输出正确的 chunk 内 `dones`。若希望训练时 auto-reset，必须先扩展轨迹数据结构，
使每个 episode 的有效 token mask 能跨 reset 保留下来。

当传入 `max_episode_steps` 时，loss 会使用
`loss_mask_sum / max_episode_steps` 和 `masked_mean_ratio` 做 embodied episode 长度缩放；
移植时应保留这一行为，除非有明确的 loss 归一化实验依据。

## 4. 模型接口：OPD 可移植性的核心

### 4.1 Rollout 接口

本实验模型实现位于
[`openvla_oft_action_model.py`](../../rlinf/models/embodiment/openvla_oft/rlinf/openvla_oft_action_model.py)。
`predict_action_batch()` 必须返回：

```python
actions, result = model.predict_action_batch(env_obs=obs, **sampling_params)

result = {
    "prev_logprobs": ...,  # 对实际采样动作的 log probability
    "prev_values": ...,    # 无 critic 时可为零张量，但当前 rollout 结构需要该键
    "forward_inputs": {
        # 能精确重放此次模型输入的张量，例如：
        "input_ids": ...,
        "attention_mask": ...,
        "pixel_values": ...,
        "action_tokens": ...,  # 必须是刚才实际采样的 token
    },
}
```

`forward_inputs` 会经过 Ray channel、time/batch 重排、CPU/GPU 搬运和 micro-batch 切分。
其中应只保存可安全拼接和切分的数据；不要保存依赖原进程生命周期的 cache、generator、
文件句柄或自定义 CUDA 对象。

### 4.2 Replay/scoring 接口

同一模型还必须支持：

```python
output = model(
    forward_inputs=forward_inputs,
    compute_logprobs=True,
    compute_entropy=False,
    compute_values=False,
    use_cache=False,
    temperature=temperature,
    top_k=top_k,
)
logprobs = output["logprobs"]
```

这个调用会分别用于 frozen teacher 和当前 student。必须满足：

1. 对 `action_tokens` 计算条件 log probability，而不是重新采样；
2. 输出 token 顺序和 shape 与 rollout 的 `prev_logprobs` 完全一致；
3. teacher 与 student 使用同一个动作 support、token ID 定义和 logits mask；
4. sampling distribution 的变换一致。当前 OpenVLA-OFT replay 使用相同的
   `temperature` 和 `top_k`；当前模型路径没有在动作分布中使用 `top_p`，若新模型使用，
   teacher/current replay 也必须应用相同变换；
5. teacher 处于 `eval()`、`requires_grad_(False)` 和 `torch.no_grad()` 下；
6. 返回给 loss 前的 log-prob 为 float32，以避免 BF16 差分放大误差。

### 4.3 Teacher 配置构造

[`build_expert_model_config`](../../rlinf/algorithms/expert.py) 会深拷贝 actor/model 配置，
再用 `rollout.expert_model` 的字段覆盖。对同架构 teacher，只需覆盖：

```yaml
rollout:
  expert_model:
    model_path: /path/to/teacher
    precision: bf16
    unnorm_key: your_dataset_stats_key
```

如果 teacher 与 student 架构不同，仅覆盖路径通常不够。需要同时完成：

- teacher 自己的 `model_type` 和完整模型配置；
- 将 student `forward_inputs` 转成 teacher 输入的 adapter；
- 将 teacher 输出映射到 student 的动作/token support；
- 修改 standalone eval 的模型切换逻辑，因为当前 driver 只更换 `model_path`，默认 teacher
  使用与 student 相同的 rollout model 配置。

不能比较处于不同物理动作坐标、不同归一化统计或不同离散 bins 上的 log probability。

## 5. 一个完整训练 step 的分布式数据流

```mermaid
flowchart LR
    A[Actor 当前权重] -->|dense CPU bucket sync| R[Rollout student]
    R -->|on-policy actions + prev_logprobs + forward_inputs| E[环境交互]
    E --> B[Actor rollout batch]
    R -. rollout 期间 .-> P[Teacher 逐 rank 预加载到 CPU]
    B --> T[Teacher replay 同一 action tokens]
    P --> T
    T --> V[A = teacher - old student]
    V --> U[Current student replay + FSDP update]
    U --> C[Checkpoint / 下一 step]
    E -. 与 teacher/actor 重叠 .-> N[下一 step 环境 bootstrap]
```

实际顺序由
[`EmbodiedRunner`](../../rlinf/runners/embodied_runner.py) 驱动：

1. fresh step 0 在 actor 和 rollout 起始路径相同时可跳过初始同步；resume 永远不会跳过；
2. 从第二个 step 开始，actor rank 0 聚合 full CPU state dict，通过 dense bucket 同步到
   rollout；
3. rollout 模型先移到 GPU，随后 student 与环境交互；
4. rollout 运行期间，7 个 actor rank 按并发窗口把 teacher 加载到 CPU；
5. actor 接收完整 trajectory；rollout 完成后销毁 rollout 模型；
6. 环境可提前 reset/bootstrap 下一 step；
7. 每个 actor rank 将整份 teacher 移到对应 GPU，再按 micro-batch 对保存动作打分；
8. teacher 引用、CUDA cache 和未使用的 glibc pages 被释放；
9. actor FSDP 参数和 optimizer 从 CPU 恢复到 GPU，计算当前 log-prob 并更新；
10. 清空 rollout batch；到达保存间隔时写 DCP 训练状态和 full weights。

### 5.1 阶段化资源生命周期

| 阶段 | GPU 上主要对象 | CPU 主存主要对象 | 并行/重叠 |
|---|---|---|---|
| 权重同步 | actor FSDP、rollout 重建副本 | rank 0 full state、CPU bucket | 7 rank 通信 |
| Rollout | 7 份 rollout student | actor offload；teacher 逐 rank 加载 | 56 env + 7 rollout；CPU teacher preload 重叠 |
| Teacher scoring | 7 份 teacher | rollout 已销毁；actor offload | 7 rank teacher micro-batch |
| Actor update | 7-rank FSDP actor | teacher 已销毁 | 所有 GPU 训练；env bootstrap 可重叠 |
| Checkpoint | FSDP actor | DCP shards + rank 0 full weights | 保存时存在额外主存/磁盘峰值 |

这不是“同时常驻三套模型”，而是让三套模型轮流占满同一组 GPU。对本实验的 48 GB L20，
它比固定划分 5 张 actor、2 张 rollout 更快，因为 teacher scoring 和 actor update 都能使用
全部 7 卡；代价是更高的 CPU 主存和每 step 的重建/权重同步时间。

### 5.2 主存回收为何是实现的一部分

大模型 `from_pretrained()`、full state dict 和 bucket receive 会产生大量短生命周期 CPU
tensor。Python 引用释放后，glibc 可能仍保留这些 pages，长任务会被 Ray/cgroup 当作真实
RSS。为此：

- [`trim_host_memory()`](../../rlinf/utils/utils.py) 在 Linux 上执行 GC 和
  `malloc_trim(0)`；
- rollout、teacher、full state dict 和旧 trajectory 的生命周期结束处都显式 trim；
- launcher 设置 `MALLOC_ARENA_MAX=2` 和 `MALLOC_TRIM_THRESHOLD_=131072`；
- `opd_teacher_load_concurrency=1` 避免 7 rank 同时出现模型 shard 加载峰值。

本机三步生命周期压力测试在第三次同步时约使用 341 GiB；优化配置建议至少准备 400 GiB，
本实验实际独占约 500 GiB。更大内存本身不会加速矩阵计算，但能允许 rollout 销毁/重建、
teacher 预加载和更大环境并行度，而不触发 host OOM。

## 6. 代码地图

| 层次 | 文件 | 职责 |
|---|---|---|
| Advantage | [`rlinf/algorithms/advantages.py`](../../rlinf/algorithms/advantages.py) | 注册 `adv_type=opd`，计算 dense log-ratio reward |
| Loss | [`rlinf/algorithms/losses.py`](../../rlinf/algorithms/losses.py) | 注册 `loss_type=opd`，mask、detach、聚合 loss |
| Dispatch | [`rlinf/algorithms/registry.py`](../../rlinf/algorithms/registry.py) | 保留 OPD token shape |
| Loss preprocessing | [`rlinf/algorithms/utils.py`](../../rlinf/algorithms/utils.py) | 将 current/old log-prob 整理为 `[N,C,D]` |
| Teacher config | [`rlinf/algorithms/expert.py`](../../rlinf/algorithms/expert.py) | actor 配置加 teacher override |
| Config guard | [`rlinf/config.py`](../../rlinf/config.py) | 后端、模型、offload、batch 和 routing 的启动前校验 |
| Model adapter | [`openvla_oft_action_model.py`](../../rlinf/models/embodiment/openvla_oft/rlinf/openvla_oft_action_model.py) | 动作采样、保存 token、replay log-prob |
| Actor worker | [`fsdp_actor_worker.py`](../../rlinf/workers/actor/fsdp_actor_worker.py) | teacher preload/scoring、advantage、FSDP update、权重同步 |
| Rollout worker | [`huggingface_worker.py`](../../rlinf/workers/rollout/hf/huggingface_worker.py) | rollout、模型释放/重建、eval 热切换和 RNG reset |
| Runner | [`embodied_runner.py`](../../rlinf/runners/embodied_runner.py) | phase 顺序、env bootstrap overlap、checkpoint |
| Host cleanup | [`rlinf/utils/utils.py`](../../rlinf/utils/utils.py) | CUDA 清理和 glibc 主存 trim |
| LIBERO lifecycle | [`lifecycle.py`](../../rlinf/envs/libero/lifecycle.py) | 同任务 reset 时是否复用模拟器 |
| LIBERO fixed eval | [`libero_env.py`](../../rlinf/envs/libero/libero_env.py)、[`utils.py`](../../rlinf/envs/libero/utils.py) | 固定 trial 分发、唯一 trial 去重、成功统计 |
| EGL mapping | [`egl.py`](../../rlinf/envs/libero/egl.py)、[`venv.py`](../../rlinf/envs/libero/venv.py) | 子进程创建 context 前映射物理 EGL device |
| 7 GPU 配置 | [`libero_spatial_opd_openvlaoft_7gpu.yaml`](../../examples/embodiment/config/libero_spatial_opd_openvlaoft_7gpu.yaml) | 本实验训练参数和生命周期配置 |
| 训练 launcher | [`run_opd_7gpu.sh`](../../examples/embodiment/run_opd_7gpu.sh) | venv、NCCL、allocator、Ray 和 Hydra 启动 |
| Eval 配置 | [`libero_spatial_opd_openvlaoft_eval.yaml`](../../evaluations/libero/libero_spatial_opd_openvlaoft_eval.yaml) | 500 fixed-trial 并行评估 |
| Eval launcher | [`run_opd_eval_sweep.sh`](../../evaluations/run_opd_eval_sweep.sh) | baseline/checkpoint/teacher discovery、EGL、Ray、恢复标记 |
| Eval driver | [`eval_opd_sweep.py`](../../evaluations/eval_opd_sweep.py) | 保留 env workers，热切换模型并重置 RNG |
| Eval summary | [`summarize_opd_eval.py`](../../evaluations/summarize_opd_eval.py) | 生成 `summary.csv` 和 `summary.json` |
| Unit tests | [`test_opd.py`](../../tests/unit_tests/test_opd.py) 等 | 数学、配置、生命周期、EGL 和 eval sweep |
| E2E | [`libero_spatial_opd_openvlaoft.yaml`](../../tests/e2e_tests/embodied/libero_spatial_opd_openvlaoft.yaml) | 2 GPU 短轨迹基础 OPD 路径 |

## 7. 配置契约和 batch 计算

### 7.1 OPD 核心字段

```yaml
algorithm:
  adv_type: opd
  loss_type: opd
  reward_type: action_level
  logprob_type: token_level
  entropy_type: token_level
  loss_agg_func: token-mean
  normalize_advantages: false

actor:
  training_backend: fsdp
  model:
    model_type: openvla_oft
    num_action_chunks: 8
    action_dim: 7
    unnorm_key: libero_130_no_noops_trajall

env:
  train:
    auto_reset: false
    ignore_terminations: false

rollout:
  generation_backend: huggingface
  model:
    model_path: /path/to/student
  expert_model:
    model_path: /path/to/teacher
    unnorm_key: libero_130_no_noops_trajall

reward:
  use_reward_model: false

critic:
  use_critic_model: false
```

其中 `adv_type`、`loss_type`、`logprob_type` 和 `normalize_advantages` 是 validator
强制的 OPD 契约；`reward_type`、`entropy_type` 和 `loss_agg_func` 是本实验已经验证的取值。

`rollout.expert_model` 只是 teacher 配置所在位置。OPD 训练时 teacher 不在 rollout worker
中生成动作，而是在 actor worker 中于 rollout 结束后加载并打分。

### 7.2 Batch 整除公式

设：

- `R = env.train.total_num_envs`；
- `E = env.train.rollout_epoch`；
- `H = env.train.max_steps_per_rollout_epoch`；
- `C = actor.model.num_action_chunks`；
- `G = actor.global_batch_size`；
- `W = actor world size`；
- `M = actor.micro_batch_size`。

必须满足：

```text
H % C = 0
S = R * E * (H / C)
S % G = 0
G % W = 0
(G / W) % M = 0
```

本实验：

```text
R=56, E=9, H=240, C=8
S=56*9*30=15,120 action-chunk samples/step
G=5,040 -> 3 global batches/step
W=7 -> 720 samples/rank/global batch
M=40 -> 18 micro-batches/rank/global batch
```

RLinf 还会校验 env/rollout/actor routing：`R` 必须能被 env worker 数与 pipeline stage
组合整除，每个 stage 的 batch 必须能被 rollout world size 整除，env sender 到 actor 的
split 也必须完整。不要等 Ray worker 启动后再试错，先让 `validate_cfg()` 通过。

### 7.3 本实验实际超参数

| 类别 | 取值 |
|---|---|
| Student / teacher | `RLinf-OpenVLAOFT-LIBERO-130-Base-Lora` / `RLinf-OpenVLAOFT-LIBERO-130` |
| Precision / attention | BF16 / FlashAttention 2 |
| Action layout | `num_action_chunks=8`，`action_dim=7` |
| Prompt / normalization | `max_prompt_length=128`，`unnorm_key=libero_130_no_noops_trajall` |
| Sampling | `do_sample=true`，train/eval temperature 1.6，`top_k=-1`，`top_p=1.0` |
| Environment | 56 env，9 rollout epochs，240 steps，group size 8，standard LIBERO |
| Actor batch | micro 40，global 5,040，3 global batches/runner step，18 micro-batches/rank/global batch |
| Optimizer | AdamW，LR `2e-6`，betas `(0.9, 0.999)`，eps `1e-8`，weight decay 0.01 |
| Gradient | clip norm 1.0，FSDP full shard，gradient checkpointing |
| OPD update | `update_epoch` 默认 1，raw token advantage，不做 advantage normalization |
| Runner | 目标 200 step，训练内 validation 关闭，视频关闭，实际每 10 step 保存 |
| Seeds | actor 1234；LIBERO 基础 seed 0；独立评估切换模型后 RNG base seed 0 |

共享配置模板里仍保留 `gamma`、`gae_lambda`、PPO clip、value loss、`kl_beta` 和
`entropy_bonus` 等字段，但当前 `compute_opd_advantages()` / `compute_opd_actor_loss()` 不读取
这些 PPO/GAE 超参数。环境 `reward_coef` 影响环境 reward/在线指标，不进入
`A_OPD = q_teacher - q_old`。移植时不要把修改这些闲置字段误认为改变了 OPD loss。

### 7.4 当前 7 GPU 生命周期参数

```yaml
cluster:
  component_placement:
    actor: 0-6
    env: 0-6
    rollout: 0-6

actor:
  enable_offload: true
  rollout_state_dict_full_cpu: true
  opd_teacher_preload_during_rollout: true
  opd_teacher_device_resident: false
  opd_teacher_release_after_scoring: true
  opd_teacher_micro_batch_size: 40
  opd_teacher_load_concurrency: 1

rollout:
  enable_offload: true
  release_model_after_generate: true

weight_syncer:
  type: bucket
  bucket:
    bucket_size: 536870912
    bucket_dtype: bf16
    bucket_device: cpu
```

这些字段存在以下绑定关系：

- actor/rollout 共置时，`rollout.enable_offload` 必须为 true；
- rollout 被完全释放后，下一 step 没有旧权重可应用 patch，因此必须使用 dense bucket sync；
- `rollout_state_dict_full_cpu=true` 要求 bucket sync 且 `bucket_device=cpu`；
- rollout 期间预加载 teacher 要求 actor offload、teacher 不常驻 device、打分后释放；
- `skip_initial_weight_sync=true` 只允许 fresh actor/rollout 使用同一 `model_path`；resume
  仍会同步；
- `runner.use_training_pipeline=true` 当前只支持 GAE，不能用于 OPD。

配置中的 `fsdp_config.enable_gradient_accumulation=false` 不表示只有一个 micro-batch。
本实验仍有 18 个 micro-batch/rank；该字段关闭 FSDP `no_sync` 式累积，使每个 micro-batch
都同步 shard，避免每 rank 保留完整未分片梯度而超出 48 GB 显存。

## 8. 启动、保存和断点续训

### 8.1 Launcher 行为

[`run_opd_7gpu.sh`](../../examples/embodiment/run_opd_7gpu.sh) 会：

- 激活仓库内 `.venv_opd`；
- 默认读取 `./model`；
- 默认把 actor/env/rollout 放到 GPU 0–6，也允许分别覆盖；
- 设置 EGL、NCCL、PyTorch allocator、BLAS 线程和 glibc allocator；
- 若 Ray 未运行，则创建临时 Ray 目录并启动 4 GiB object store；
- 仅清理由本次 launcher 自己启动的 Ray。

常用覆盖：

```bash
export RLINF_OPD_ACTOR_ACCELERATORS=0-6
export RLINF_OPD_ENV_ACCELERATORS=0-6
export RLINF_OPD_ROLLOUT_ACCELERATORS=0-6
export RLINF_OPD_RAY_OBJECT_STORE_BYTES=4294967296
export RLINF_OPD_RAY_PORT=6379
```

Hydra 覆盖通过 `RLINF_EXTRA_OVERRIDES` 传递。值是空格分隔的 `key=value`，不要放入含
未转义空格的路径。

### 8.2 检查点内容

保存目录为：

```text
<runner.logger.log_path>/
└── <runner.logger.experiment_name>/
    └── checkpoints/
        └── global_step_N/
            └── actor/
                ├── dcp_checkpoint/                # model + optimizer + LR scheduler
                └── model_state_dict/
                    └── full_weights.pt            # 推理/独立评估用完整权重
```

本实验 step 80 的 DCP 有 7 个约 6.4 GB shard，`full_weights.pt` 约 15.1 GB。

- **继续训练**必须把 `runner.resume_dir` 指向 `global_step_N` 目录，使用 DCP 恢复 model、
  optimizer 和 LR scheduler；
- **独立评估**只需要 `actor/model_state_dict/full_weights.pt`；
- `runner.ckpt_path` 是评估/权重加载字段，不等价于完整训练 resume；
- 保存完整权重会带来 rank 0 主存和磁盘峰值，不能只按模型常驻显存估算资源。

### 8.3 续训命令

例如从 step 80 继续到总 step 200：

```bash
STEPS=200 SAVE_INTER=10 \
RLINF_EXTRA_OVERRIDES='runner.resume_dir=/absolute/path/to/checkpoints/global_step_80' \
bash examples/embodiment/run_opd_7gpu.sh
```

`max_steps=200` 表示总 global step 上限，不是“再跑 200 step”。续训会创建新的 timestamp
日志根目录，但 global step 从 checkpoint 名称中的 80 恢复。启动前确认
`dcp_checkpoint/.metadata`、所有 shard 和目录权限完整。

## 9. 独立评估与 checkpoint sweep

### 9.1 为什么不用训练在线成功率选模型

训练在线 `env/success_once` 使用训练时的状态抽样、episode 处理和 reward scaling；本实验的
独立评估则对每个模型运行完全相同的 500 个固定 `(task_id, trial_id)`。两者不能直接比较。

Standalone sweep 的目标顺序是：

```text
baseline -> global_step_10 -> ... -> global_step_N -> teacher
```

baseline 是 student 模型目录的原始权重；checkpoint 是在同一 student 实例上 strict load
`full_weights.pt`；teacher 切换到 teacher 模型目录并重建模型。

### 9.2 本实验的固定 500-trial 方案

评估配置：

```yaml
env:
  eval:
    total_num_envs: 126
    max_episode_steps: 240
    max_steps_per_rollout_epoch: 960
    auto_reset: true
    ignore_terminations: true
    use_fixed_reset_state_ids: true
    use_ordered_reset_state_ids: true
```

7 个 env worker 每个管理 18 个并行环境。每个槽位最多连续完成 4 条 240-step episode，
得到 504 个容量；LIBERO bookkeeping 只统计 500 个唯一 `(task_id, trial_id)`，耗尽后的 4 个
槽位或重复完成不会进入聚合指标。

[`libero_env.py`](../../rlinf/envs/libero/libero_env.py) 和
[`utils.py`](../../rlinf/envs/libero/utils.py) 实现：

- 先按 trial 再按 task 交错排序，避免前一批环境只覆盖少数 task；
- 将 reset IDs round-robin 分给 worker；
- 用 `(task_id, trial_id)` 集合去重；
- `success_once` 记录 episode 中是否至少成功一次；
- 即使 `ignore_terminations=true`，首次成功仍被记录，策略继续执行到 240 step，因而还能计算
  `success_at_end`。

迁移到其他 benchmark 时，不能直接沿用“500、240、126、4 cycles”。应根据该 benchmark
的唯一 episode 数、horizon 和 reset ID 机制重新设计覆盖，并在结果中记录实际
`num_trajectories`。

### 9.3 最大吞吐评估命令

当前脚本默认值带有本实验路径，因此跨机器运行时应显式覆盖：

```bash
export RLINF_NVIDIA_EGL_ENV=/path/to/nvidia-egl/env.sh
export RLINF_OPD_MODEL_DIR=/absolute/path/to/model
export RLINF_OPD_STUDENT_MODEL_PATH=$RLINF_OPD_MODEL_DIR/RLinf-OpenVLAOFT-LIBERO-130-Base-Lora
export RLINF_OPD_TEACHER_MODEL_PATH=$RLINF_OPD_MODEL_DIR/RLinf-OpenVLAOFT-LIBERO-130
export RLINF_OPD_CHECKPOINT_ROOT=/absolute/path/to/checkpoints
export RLINF_OPD_EVAL_ROOT=/absolute/path/to/eval_output
export RLINF_OPD_EVAL_ACCELERATORS=0-6
export RLINF_OPD_EVAL_NUM_ENVS=126
export RLINF_OPD_EVAL_MAX_STEPS=960
export RLINF_OPD_EVAL_IN_PROCESS=1

bash evaluations/run_opd_eval_sweep.sh
```

`RLINF_OPD_EVAL_IN_PROCESS=1` 会只初始化一次 126 个 LIBERO/EGL 环境 worker，然后在
rollout worker 内热切换 baseline、checkpoint 和 teacher。每个 checkpoint 使用
`torch.load(..., mmap=True, weights_only=True)`，减少 7 个本地 reader 的额外 CPU copy。
每次切换模型后，Python、NumPy 和 PyTorch RNG 都按 `seed + rollout_rank` 重置，以保证
checkpoint 间使用一致的采样随机流。

只评估部分目标：

```bash
export RLINF_OPD_EVAL_ONLY=baseline,global_step_70,teacher
bash evaluations/run_opd_eval_sweep.sh
```

不设置 `RLINF_OPD_EVAL_IN_PROCESS=1` 时，脚本使用每个目标一个 Python 进程的诊断后备路径，
隔离更强但会反复创建模拟器，速度明显更慢。

### 9.4 EGL 设备映射

Ray 给每个 worker 设置的 `CUDA_VISIBLE_DEVICES` 可能只暴露一个物理 GPU，但 EGL 的
`eglQueryDevicesEXT()` 仍按节点物理设备编号枚举。如果错误地把进程局部 CUDA index 0
直接交给 EGL，多个 worker 会尝试在物理 GPU 0 建 context。

[`normalize_mujoco_egl_device_id()`](../../rlinf/envs/libero/egl.py) 在 LIBERO 子进程创建
`OffScreenRenderEnv` 前，把局部 fallback index 翻译回 `CUDA_VISIBLE_DEVICES` 中的物理
设备 ID。EGL 环境变量必须在 `ray start` **之前**加载，因为 Ray 会捕获启动环境。

当前 [`run_opd_eval_sweep.sh`](../../evaluations/run_opd_eval_sweep.sh) 仍把“7 GPU”和
`500/240` 校验写成实验专用逻辑。迁移 GPU 数或 benchmark 时，应将这些常量参数化或复制
成新的 benchmark launcher，不能只改 `RLINF_OPD_EVAL_ACCELERATORS`。

### 9.5 输出和失败恢复

每个 target 目录包含：

```text
<eval_root>/<label>/
├── tensorboard/
├── metrics.log
├── eval_metrics.json  # in-process driver 写入
├── run.log            # legacy 单目标进程路径写入
├── COMPLETED          # 成功标记
└── FAILED             # 失败时标记
```

sweep 根目录包含 `summary.csv`、`summary.json`、`sweep.log` 和 in-process TensorBoard。
两种 driver 的逐目标文件略有不同，summary 统一从 TensorBoard scalar 读取。
已有 `COMPLETED` 的 target 会跳过；缺少或大小为零的 `full_weights.pt` 会在评估前失败，
避免把部分 checkpoint 当作有效模型。

本次完整结果位于
[`logs/eval/opd_spatial_full_20260804`](../../logs/eval/opd_spatial_full_20260804)，
汇总和主图见[实验报告](experiment_report.md)。

### 9.6 生成实验主图

报告脚本从已审核的 [`plot_data.csv`](plot_data.csv) 读取 baseline、各 checkpoint 和
teacher 的成功数与 Wilson 95% 区间，输出 PNG、SVG 和 PDF。重新生成：

```bash
.venv_opd/bin/python \
  reports/opd_spatial_full_20260804/plot_success_vs_step.py
```

[`export_manifest.json`](export_manifest.json) 保存输入 summary、绘图数据和三个图像文件的
SHA-256，用于确认报告图没有脱离原始评估结果。跨环境复用时，应由新的 `summary.csv`
重新构造 plot data，而不是直接修改图中的数值。

## 10. 迁移到新环境

### 10.1 无需修改的部分

只更换环境且仍使用 OpenVLA/OpenVLA-OFT 时，通常不需要修改 OPD advantage、loss、teacher
scoring 或模型权重同步。环境 reward 的数值也不进入 OPD advantage。

### 10.2 必须满足的环境契约

1. 环境已注册到 `SupportedEnvType` 和 `get_env_cls()`，能由 RLinf `EnvWorker` 启动；
2. observation 能转换成模型 `predict_action_batch()` 所需字段，例如图像、proprio 和任务文本；
3. `prepare_actions()` 能把 `[B,C,action_dim]` 转成环境动作；
4. 每个 chunk 内返回可靠的 `terminations`/`truncations`/`dones`；
5. 训练默认使用 `auto_reset=false`、`ignore_terminations=false`，以生成 OPD mask；
6. `max_steps_per_rollout_epoch % num_action_chunks == 0`；
7. env、rollout、actor world size 和 total envs 满足 routing 整除；
8. environment process 可以被稳定 reset/close，不在多 step 后泄漏进程、GL context 或主存；
9. 独立评估能定义确定的 episode 集合、唯一 episode ID 和主成功指标。

### 10.3 建议的移植顺序

1. 先用目标模型做纯 standalone eval，验证 observation、action、normalization 和渲染；
2. 用 1 个环境打印/断言 action、dones 和 observation shape；
3. 用短 horizon、1 rollout epoch 跑 OPD 单卡或 2 卡基础路径；
4. 运行 3 step，确认第二次权重同步后的 rollout 行为改变；
5. 再扩大 `total_num_envs` 和 GPU placement；
6. 最后实现固定测试集 sweep，不要用训练在线 success 替代。

### 10.4 环境专用优化的边界

本实验的以下优化是 LIBERO 专用，不应直接复制到所有环境：

- 同 task reset 时复用 BDDL/MuJoCo 环境，只恢复 init state；
- EGL 物理 GPU 映射；
- 500 个 `(task_id, trial_id)` 的交错和去重；
- 240-step horizon 与 success semantics。

LIBERO Pro/Plus 的任务随机化依赖重建环境，因此
[`should_reconfigure_on_reset()`](../../rlinf/envs/libero/lifecycle.py) 只允许 standard LIBERO
在同 task 训练 reset 时复用。

## 11. 迁移到新模型

### 11.1 同类离散 token VLA

新离散 VLA 若能输出动作 token likelihood，按以下顺序接入：

1. 在 [`rlinf/config.py`](../../rlinf/config.py) 注册 `SupportedModel` 并加入 embodied model
   集合；
2. 在 `rlinf/models/embodiment/<model>/` 实现模型 factory 和 `BasePolicy` 接口；
3. 实现第 4 节的 `predict_action_batch()` 和 replay/scoring 契约；
4. 确保 rollout 保存的 `forward_inputs` 同时可被 student 和 teacher 使用；
5. 在 `validate_embodied_cfg()` 的 OPD model allowlist 中加入新模型；
6. 放宽
   [`EmbodiedFSDPActor.compute_opd_teacher_logprobs()`](../../rlinf/workers/actor/fsdp_actor_worker.py)
   的 OpenVLA allowlist，或改成 capability check；
7. 增加 shape、sampling transform、teacher freeze 和梯度 detach 单元测试；
8. 增加目标模型/环境的安装、Docker、CI e2e 和中英文示例文档。

推荐把硬编码 allowlist 最终重构成模型 capability，例如
`supports_opd_action_replay=True`，并提供统一的 `score_saved_actions()`；在完成该重构前，
不要仅删除 assertion，因为 assertion 后面仍假设 OpenVLA 风格的 `forward_inputs`。

### 11.2 不同架构 teacher

不同 teacher 需要额外 adapter。最低验收标准是对一批保存动作同时得到：

```text
student_old_logprobs.shape
== teacher_logprobs.shape
== current_student_logprobs.shape
```

shape 相同仍不够，还必须逐位置代表同一个物理动作变量。如果 teacher 使用不同 token bins，
应先定义共同动作分布或把两者转换成可比较的连续密度；不能把不同 token ID 的 categorical
log-prob 直接相减。

### 11.3 连续、高斯、flow 或 diffusion policy

| 模型类型 | 能否直接复用当前 OPD | 所需改动 |
|---|---|---|
| Categorical action tokens | 通常可以 | 模型 adapter、allowlist、测试 |
| Factorized Gaussian | 可以概念迁移 | 保存实际连续动作，teacher/current 计算相同坐标下逐维 log density；泛化 `token_level` 命名和 shape |
| Normalizing flow | 取决于是否可精确算 log density | 实现 replay log density 和 Jacobian，统一动作坐标 |
| Diffusion/flow matching 且无 tractable likelihood | 不能直接使用当前 loss | 需要定义可比较 surrogate，例如噪声预测蒸馏；相应重写 advantage/loss，而非仅接模型 |

对于非 token policy，应先把 OPD 核心从“token”抽象为“action factor”，再修改
`compute_opd_advantages`、loss preprocessing、config validation 和指标命名。保持旧路径测试，
避免破坏已验证的 OpenVLA 行为。

### 11.4 新后端

- Megatron actor：需要实现 teacher scoring、trajectory replay 和 checkpoint/weight sync 对等路径；
- SGLang/vLLM rollout：必须能返回每个实际动作 factor 的 old log-prob 和可 replay 输入；
- training pipeline：需要解决 rollout 后 teacher score 的全局依赖，目前 validator 明确拒绝；
- dedicated teacher workers：可减少 actor model swap，但需要新增 placement、channel、batch routing
  和 teacher 权重生命周期。

在这些实现完成前，不应绕过 `validate_cfg()` 强行启动。

## 12. 扩展到不同 GPU/CPU/内存配置

### 12.1 GPU 数改变

对于 `W` 张同型号 GPU：

1. 修改 actor/env/rollout placement；
2. 选择能被 `W` 整除的 `total_num_envs`；
3. 重新计算第 7.2 节的 `S`、`G/W` 和 micro-batch；
4. 重新压测 actor 和 teacher micro-batch；
5. 修改评估 launcher 中硬编码的 7-GPU 校验；
6. 检查每个 Ray worker 的 EGL physical ID。

不要简单按 GPU 数线性放大环境数。LIBERO 同时消耗 CPU、主存、子进程和 EGL context；
本机 126 个 eval env 已接近 128 逻辑 CPU 的合理上限。

### 12.2 主存不足时

按优先级调节：

1. 保持 `opd_teacher_load_concurrency=1`；
2. 保持 teacher 打分后释放和 rollout generate 后释放；
3. 降低 `total_num_envs`，同时重新选择能整除的 `rollout_epoch/global_batch_size`；
4. 降低 teacher/actor micro-batch；
5. 如有额外 GPU，将 rollout 与 actor 分离并允许 rollout 常驻；
6. 监控 cgroup RSS，而不只看 Python tensor 统计。

关闭 rollout release 可能减少模型重建时间，但会保留额外 CPU/GPU 副本；只有实测内存足够时
才值得尝试。若 rollout 常驻但与 actor 共置，仍必须在 phase 间 offload device 参数。

### 12.3 显存有余量时

依次尝试提高：

1. `actor.micro_batch_size`；
2. `actor.opd_teacher_micro_batch_size`；
3. `env.train.total_num_envs`，前提是 CPU/主存和 batch 整除允许；
4. teacher load concurrency，前提是 CPU shard-load 峰值可控。

每次只改一个维度，并比较完整 step 的 phase 时间。提高环境并行度若让 CPU 饱和，可能降低
GPU rollout 利用率；提高 micro-batch 若减少不了 micro-batch 次数，也可能没有明显收益。

## 13. 验证门槛

### 13.1 单元测试

```bash
source .venv_opd/bin/activate
pytest -q \
  tests/unit_tests/test_opd.py \
  tests/unit_tests/test_overlap_env_bootstrap.py \
  tests/unit_tests/test_libero_lifecycle.py \
  tests/unit_tests/test_libero_egl.py \
  tests/unit_tests/test_eval_sweep.py
```

这些测试覆盖：

- `teacher - student` 数学、float/shape 和 reward detach；
- token mask 与 loss；
- 共置 offload、teacher residency、dense sync 和 batch validation；
- fresh/resume 的初始同步差异；
- env bootstrap overlap 的调用顺序；
- LIBERO reset 复用和 EGL 映射；
- eval target discovery、排序、summary 和失败 checkpoint。

### 13.2 基础 E2E

在 CI 镜像的数据路径布局（模型位于 `/workspace/dataset`）下运行：

```bash
export REPO_PATH=$(pwd)
bash tests/e2e_tests/embodied/run.sh libero_spatial_opd_openvlaoft
```

该 CI 配置是 2 GPU、8-step 基础算法检查，使用 patch sync 且不释放 rollout。它不能替代
7 GPU optimized lifecycle 压测。本地目录布局不同时，应先复制该 E2E 配置并修改模型与
日志路径，不要在原 CI 配置里写入机器专用绝对路径。

### 13.3 新移植的最小验收序列

| 阶段 | 目标 | 通过条件 |
|---|---|---|
| Model contract test | 同一 batch 三次 replay | shape 一致、无 NaN/Inf、teacher 无 grad |
| 1 short step | rollout → teacher → backward | optimizer step 完成、GPU 无 OOM |
| 3 short steps | 重复释放/重建和同步 | step 2/3 权重版本更新、host RSS 不持续单调增长 |
| 1 full-horizon step | 真实 env/episode 压力 | 无 simulator/EGL/route 超时 |
| Checkpoint resume | DCP 恢复 | global step、optimizer、LR 连续，resume 首步执行 sync |
| Fixed eval subset | baseline + 1 ckpt + teacher | 相同 episode IDs 和 RNG 规则，轨迹数精确 |
| Full sweep | 所有 checkpoint | 每 target 有 COMPLETED、JSON、TensorBoard、summary |

## 14. 常见故障定位

| 现象 | 常见原因 | 处理 |
|---|---|---|
| `teacher_logprobs shape ... must match` | teacher tokenization/action bins 或 batch 顺序不同 | 对照第 4 节逐字段检查，不要强制 reshape |
| `OPD actor loss requires loss_mask` | 训练 env 开了 auto-reset 或忽略 termination | 关闭这两个选项，或实现跨 reset mask |
| action-chunk samples 不能整除 global batch | `R/E/H/C/G` 组合不合法 | 用第 7.2 节公式重新选 batch |
| env-to-actor routing assertion | worker 数和 env batch split 不完整 | 调整 total envs 或 placement |
| 共置配置启动前失败 | rollout 未 offload、teacher 常驻未释放 | 使用阶段化 lifecycle 参数 |
| released rollout 拒绝 patch sync | 重建模型没有 patch 基准 | 改用 dense bucket sync |
| GPU OOM 出现在 teacher score | rollout 未释放、teacher micro-batch 太大 | 检查 phase 顺序，降低 teacher micro-batch |
| GPU OOM 出现在 actor backward | actor micro-batch 太大或 FSDP no-sync 保留完整梯度 | 降低 micro-batch，保持当前同步策略 |
| Host RSS 每 step 上升 | full state、teacher shard 或 trajectory pages 未 trim | 检查 release 引用、`trim_host_memory()` 和 allocator 环境变量 |
| Ray 因内存杀 worker | cgroup 主存峰值超过阈值 | 降低 env/concurrency，避免同时构造多份模型 |
| `EGL_BAD_ALLOC`/错误 GPU 建 context | EGL env 在 Ray 后加载或物理 ID 映射错误 | Ray 启动前 source EGL，检查 `MUJOCO_EGL_DEVICE_ID` |
| sweep 轨迹数大于 benchmark | auto-reset 重复 episode 被计数 | 使用唯一 episode ID 去重 |
| sweep 每模型都很慢启动 | 未启用 in-process driver | 设置 `RLINF_OPD_EVAL_IN_PROCESS=1` |
| checkpoint 可评估但不能续训 | 只有 `full_weights.pt`，缺 DCP optimizer state | 评估可以；训练需完整 `global_step_N/actor/dcp_checkpoint` |
| fresh step 1 正常、step 2 失败 | 未覆盖重建/同步路径 | 使用 3-step smoke，而不是只跑 1 step |

## 15. 本实验产物和结果基准

训练运行：

```text
logs/20260731-14:41:47-libero_spatial_opd_openvlaoft_7gpu/
```

Resolved config 记录了实际 `max_steps=200`、`save_interval=10`；训练人工停止于完成 step 81
后，完整 checkpoint 为 step 10–80。

独立评估：

```text
logs/eval/opd_spatial_full_20260804/
```

每个模型评估 500 个固定 trial。关键 sanity baseline：

| 模型 | `success_once` |
|---|---:|
| Baseline | 74.4% |
| Step 70（最佳点估计） | 93.0% |
| Teacher | 91.4% |

这些数值用于验证复现是否明显偏离，不应作为新环境/新模型的硬编码测试阈值。完整统计、
置信区间、主图和解释见[实验报告](experiment_report.md)。

## 16. 移植完成清单

在宣布一个新 `<model> × <env>` OPD 组合可用前，逐项确认：

- [ ] Student rollout 是唯一环境动作来源，teacher 没有替代 student 行动；
- [ ] 保存的是实际采样动作，而不是 argmax、重新 tokenize 后的近似动作；
- [ ] old student、teacher、current student 对同一动作 factor 给出同 shape log-prob；
- [ ] sampling transform、动作 support、normalization 和 chunk 定义一致；
- [ ] teacher `eval()`、冻结、无梯度，OPD reward detach；
- [ ] termination 后 token 被正确 mask；
- [ ] rollout sample、global batch、world size 和 micro-batch 全部整除；
- [ ] placement 与 offload/release/weight-sync 策略一致；
- [ ] 3-step lifecycle、full-horizon、save/resume 均通过；
- [ ] 独立评估固定 episode 集合，baseline/checkpoint/teacher 使用相同 RNG 规则；
- [ ] 评估输出含精确 `num_trajectories`、主成功指标和失败标记；
- [ ] 新模型/环境有 unit test、GPU e2e、安装/Docker/CI 和中英文用户文档；
- [ ] 已记录硬件、软件版本、模型来源、resolved config 和 checkpoint provenance。

完成以上项目后，OPD 才算从“某个 YAML 能启动”迁移为可复现、可评估、可长期维护的工程实现。
