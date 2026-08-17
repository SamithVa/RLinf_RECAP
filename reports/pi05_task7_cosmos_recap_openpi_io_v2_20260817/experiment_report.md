# RLinf PI0.5 × Cosmos × RECAP：LIBERO Task 7 单任务续训实验报告

实验日期：2026-08-16 至 2026-08-17  
实验版本：`openpi_cosmos_rollout_v2`  
初始模型：`model/Pi05_few_shot_libero/global_step_6000`  
正式结果目录：`results/pi05_libero_task7_cosmos_recap_openpi_io_v2`  
状态：四个实验臂均完成一次 2000-step 训练；每个实验臂均完成四个 seed、每个 seed 50 条轨迹的正式测评；16/16 份结果通过一致性审计。

## 1. 结论摘要

- 旧实验四个模型、四个 seed 全部为 0，并不是 `global_step_6000` few-shot 模型本身失效。原 few-shot sweep 在 task 7 上为 **28/50（56%）**；使用修正后的参考评测链路直接复测同一模型目录为 **26/50（52%）**，确认基础模型具有非零能力。
- 旧版续训数据没有完整遵守 few-shot OpenPI 的输入输出契约：Cosmos rollout 的 gripper 是 `-1=open, +1=closed`，few-shot PI0.5 及其 normalization statistics 使用 `1=open, 0=closed`；Cosmos JPEG 与 OpenPI policy 图像之间还缺少一次宽度轴翻转。这会同时破坏动作监督和视觉分布，是旧版训练后四臂归零的主要原因。
- 新实现不再把 `cfg_model` 作为 `model_type`。模型始终注册为 `openpi`，通过 `OpenPi0ForCosmosRecapActionPrediction` 继承 RLinf 原生 `OpenPi0ForRLActionPrediction`，只增加可选的 Cosmos prefix 和新版 RECAP positive-prompt CFG。
- 正式四臂平均成功率为：baseline **90.5%**、Cosmos-only **83.0%**、RECAP-only **86.5%**、Cosmos+RECAP **81.0%**。三个新增算法均未超过 baseline；RECAP-only 最接近 baseline，低 4.0 个百分点。
- 两个在线 Cosmos 分支的每个 seed 都实际完成 520 个 query batch、5200 个 value sample；因此结果不是“配置打开但 Cosmos 没有执行”。在线 Cosmos 将单次测评平均耗时从 baseline 的 8.33 分钟增加到约 18.5–19.6 分钟。
- 当前结果证明移植链路已经工作，但不能证明 Cosmos/RECAP 在该设置下有效。训练数据的 RECAP 正标签占 **91.7%**，而 Cosmos-only 训练时把 scalar value 固定为 0.5、测评时却使用在线真实 value；这两个因素都需要在下一阶段优先消融。

## 2. 实验目标

本实验在 RLinf 中完成以下闭环：

1. 以 PI0.5 few-shot checkpoint `global_step_6000` 为共同初始化；
2. 只在 LIBERO task 7 上继续训练；
3. 将 StarVLA 的 Cosmos 和“以 Cosmos 为 value model 的新版 RECAP”迁移到 RLinf 原生 OpenPI；
4. 保留四臂矩阵：baseline、Cosmos-only、RECAP-only、Cosmos+RECAP；
5. 每个实验臂只训练一次，训练 seed 固定为 42；
6. 每个训练后模型分别用 195、196、197、198 四个策略/Cosmos seed 测评；
7. 环境 reset seed、task/trial 集合保持一致，使四臂结果可以按 seed 对照。

目标任务：

| 字段 | 值 |
|---|---|
| Suite | `libero_10` |
| Task ID | `7` |
| Task name | `LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket` |
| Language instruction | `put both the alphabet soup and the cream cheese box in the basket` |

## 3. 四臂定义

四个实验臂使用同一模型类、同一数据 cohort 和同一训练超参数，只改变 Cosmos token 与 RECAP CFG 两个功能开关。

| 实验臂 | Cosmos future/value prefix | 新版 RECAP positive CFG | 在线 Cosmos 测评 | 训练数据中的 scalar value |
|---|---:|---:|---:|---|
| baseline | 关闭 | 关闭 | 关闭 | 不输入模型 |
| Cosmos-only | 开启 | 关闭 | 开启 | 固定为 `0.5`，future latent 保留 |
| RECAP-only | 关闭 | 开启 | 关闭 | 仅用于离线生成 RECAP 标签，不输入模型 |
| Cosmos+RECAP | 开启 | 开启 | 开启 | 使用缓存中的真实 Cosmos value |

新版 RECAP 不增加 critic 或 value head。训练时，RECAP 正样本在任务 prompt 后追加 `\nAdvantage: positive`；其中 10% 以 unconditional route 训练。测评时对 base prompt 与 positive prompt 分别计算 flow velocity，并使用

```text
v_cfg = (1 - 1.5) * v_base + 1.5 * v_positive
```

完成 classifier-free guidance。

Cosmos 分支把 `future_visual_latent` 和 scalar value 投影成额外 prefix tokens，附加在原生 OpenPI 图像/语言 prefix 后。训练时 Cosmos token dropout 为 0.2；baseline 与 RECAP-only 不创建 Cosmos projector。

## 4. 旧版全 0 问题的诊断

### 4.1 对照证据

| 检查对象 | Task 7 结果 | 解释 |
|---|---:|---|
| 历史 few-shot sweep，`global_step_6000` | 28/50，56% | 用户提供的原始非零基线，评测 seed 195 |
| 修正后的 few-shot 参考链路复测 | 26/50，52% | 同样为非零；两次运行并非 bitwise 相同，本项只用于验证能力未归零 |
| 旧版四臂结果目录 | 16 次均为 0/50 | 续训/评测链路存在系统性契约问题 |
| 修正后正式 baseline | 41–48/50，均值 90.5% | 重新训练与评测后恢复正常 |

旧版结果位于 `results/pi05_libero_task7_cosmos_recap`，四臂成功数均为 `[0, 0, 0, 0]`。新版结果单独写入带 `openpi_io_v2` 后缀的目录，避免旧结果被误读或复用。

### 4.2 Gripper 契约不一致

真实 task 7 Cosmos HDF5 中，gripper 标签只包含 `{-1, +1}`：

- Cosmos/LIBERO physical action：`-1=open, +1=closed`；
- PI0.5 few-shot checkpoint 与 norm stats：`1=open, 0=closed`。

旧版训练将 signed gripper 直接交给 OpenPI Normalize，造成 supervision 与 checkpoint 统计空间不一致。新版在 Normalize 前执行：

```text
-1 (open)   -> 1 (open)
+1 (closed) -> 0 (closed)
```

前六个机械臂动作维度逐值复制，不做符号或尺度变化。测评执行动作时再将模型输出按 `> 0.5` 阈值转换回 LIBERO 的 `-1/+1` physical command。

### 4.3 图像方向不一致

Cosmos rollout JPEG 已经包含 LIBERO 的垂直校正，而 few-shot OpenPI policy 还要求额外的水平翻转。新版把 policy 输入和 Cosmos 输入显式分开：

| 数据流 | 图像处理 | value/latent 处理 |
|---|---|---|
| 离线训练：Cosmos rollout → OpenPI policy | 对 primary/wrist 只做一次宽度轴翻转 `image[:, ::-1]` | 缓存的 scalar value 与 future latent 原样保留 |
| 在线测评：LIBERO/OpenPI observation → Cosmos | 撤销 OpenPI 额外的水平翻转，恢复 Cosmos rollout 方向 | Cosmos 返回的 value/latent 原样附加，不再次翻转 |
| OpenPI policy 测评 | 保持 few-shot evaluator 的 policy 图像方向 | 仅 Cosmos 分支读取附加字段 |

因此，“Cosmos value 输出是否翻转”的答案是：**不翻转**。scalar value 没有空间方向；future latent 也保持 Cosmos 原始坐标。只有送入不同模型的 RGB 图像按各自契约转换。

### 4.4 评测协议未完全复用 few-shot

旧版 task-7 结果把环境 seed 与策略 seed 一起改为 195–198，不能保证四个模型看到原 few-shot 的相同 reset states。新版协议改为：

- LIBERO 环境 seed 永远为 0；
- 固定、有序使用 task 7 的 50 个 reset state；
- `runner.eval_seed` 只控制 PI0.5 sampling 与 Cosmos sampling；
- 强制使用 `action_adapter: pi05_openpi`；
- 每次执行 5 个 action 后重新规划。

## 5. 继承式 OpenPI 实现

新实现保持 RLinf 原生 OpenPI 为唯一基础模型：

- `OpenPi0ForCosmosRecapActionPrediction(OpenPi0ForRLActionPrediction)`：增加 Cosmos prefix 和 RECAP CFG；关闭两个开关时直接调用父类原生 SFT/rollout 路径。
- `FSDPCosmosRecapSftWorker(FSDPSftWorker)`：复用原生 FSDP SFT worker，只替换数据加载、模型输入字段和分组学习率；构造时明确拒绝 `cfg_model`。
- `OpenPiCosmosRecapRolloutWorker`：复用原生多步 rollout worker；在线 Cosmos 为显式 opt-in，并在每次评测结束时释放隔离子进程。
- Hydra 中 `actor.model.model_type` 和 `rollout.model.model_type` 均固定为 `openpi`。

主要实现文件：

- [`rlinf/models/embodiment/openpi/cosmos_recap_action_model.py`](../../rlinf/models/embodiment/openpi/cosmos_recap_action_model.py)
- [`rlinf/models/embodiment/openpi/cosmos_conditioning.py`](../../rlinf/models/embodiment/openpi/cosmos_conditioning.py)
- [`rlinf/workers/sft/fsdp_cosmos_recap_worker.py`](../../rlinf/workers/sft/fsdp_cosmos_recap_worker.py)
- [`rlinf/workers/rollout/hf/openpi_cosmos_recap_worker.py`](../../rlinf/workers/rollout/hf/openpi_cosmos_recap_worker.py)
- [`rlinf/data/cosmos_recap/libero.py`](../../rlinf/data/cosmos_recap/libero.py)
- [`rlinf/data/cosmos_recap/training.py`](../../rlinf/data/cosmos_recap/training.py)
- [`rlinf/data/cosmos_recap/online.py`](../../rlinf/data/cosmos_recap/online.py)
- [`rlinf/envs/action_utils.py`](../../rlinf/envs/action_utils.py)

## 6. 数据与 RECAP 标签

### 6.1 训练数据

训练 cohort 被锁定为 Cosmos rollout task 7 的 episode 351–400，避免依赖目录中偶然存在的文件集合。

| 项目 | 数值 |
|---|---:|
| 总 episode | 50 |
| Train episode | 45 |
| Validation episode | 5 |
| Train frames | 12,079 |
| Validation frames | 1,355 |
| Train 中成功 episode | 40/45 |
| Validation 中成功 episode | 5/5 |
| Train RECAP 正标签 | 11,072/12,079，91.66% |
| Validation RECAP 正标签 | 1,355/1,355，100% |

训练只消费 `split=train` 的 45 个 episode；当前配置没有在训练中运行 validation。每份 source episode 都同时要求存在并通过校验的 Cosmos cache 和 RECAP sidecar，且 sidecar 中保存的 cache SHA-256 必须与当前 cache 一致。

### 6.2 RECAP 构造

正式 sidecar tag 为 `recap_n10_q30_fail300`，主要参数如下：

| 参数 | 值 |
|---|---:|
| Lookahead | 10 |
| Gamma | 1.0 |
| Failure reward | -300 |
| Failure positive quantile | 30% |
| Task 7 advantage threshold | 0.0121785 |

成功轨迹全部作为正样本；失败轨迹按 Cosmos value 推导的连续 advantage 选择 top-quantile 正样本。由于 45 个训练 episode 中有 40 个成功，最终正标签占 91.7%，导致 RECAP 的 positive/base 路由高度不平衡。这个事实对结果解释非常重要。

## 7. 正式训练设置

四个实验臂都从同一个 `global_step_6000` 权重与同一份 norm stats 初始化。

| 项目 | 设置 |
|---|---|
| 资源 | 单机 7× NVIDIA L20，actor 使用 GPU 0–6 |
| 训练 seed | 42 |
| 训练步数 | 2000 step/arm |
| Micro batch | 1/rank |
| Global batch | 28 |
| OpenPI action horizon | 10 |
| Action dimensions | 7 |
| OpenPI denoising steps | 10 |
| Base LR | `1e-5` |
| Action-head LR | `2.5e-5` |
| Cosmos projector LR | `5e-4` |
| LR warmup | 500 step，之后 constant |
| Adam betas | `(0.9, 0.95)` |
| Weight decay | `1e-10` |
| Gradient clip | 1.0 |
| FSDP | 7 rank，`no_shard`，保存 full model weights |
| Checkpoint | 仅在 step 2000 保存正式 checkpoint |

训练结果：

| 实验臂 | 2000-step 耗时 | 最后一个 batch loss | 最后 grad norm | Full weights 大小 |
|---|---:|---:|---:|---:|
| baseline | 2:20:18 | 0.1040 | 1.74 | 8,526,557,589 B |
| Cosmos-only | 2:20:32 | 0.1070 | 1.82 | 8,531,670,996 B |
| RECAP-only | 2:20:23 | 0.0921 | 1.91 | 8,526,557,589 B |
| Cosmos+RECAP | 2:20:52 | 0.0611 | 1.71 | 8,531,670,996 B |

四臂纯训练累计约 9 小时 22 分。最后一个 batch loss 只用于证明训练有限且稳定；不同分支的 conditioning/routing 不同，不能根据这一列判断最终策略优劣。

训练配置与入口：

- [`examples/sft/config/pi05_libero_task7_cosmos_recap_base.yaml`](../../examples/sft/config/pi05_libero_task7_cosmos_recap_base.yaml)
- [`examples/sft/config/pi05_libero_task7_cosmos_recap_baseline.yaml`](../../examples/sft/config/pi05_libero_task7_cosmos_recap_baseline.yaml)
- [`examples/sft/config/pi05_libero_task7_cosmos_only.yaml`](../../examples/sft/config/pi05_libero_task7_cosmos_only.yaml)
- [`examples/sft/config/pi05_libero_task7_recap_only.yaml`](../../examples/sft/config/pi05_libero_task7_recap_only.yaml)
- [`examples/sft/config/pi05_libero_task7_cosmos_plus_recap.yaml`](../../examples/sft/config/pi05_libero_task7_cosmos_plus_recap.yaml)
- [`examples/sft/run_pi05_libero_task7_cosmos_recap_matrix.sh`](../../examples/sft/run_pi05_libero_task7_cosmos_recap_matrix.sh)

## 8. 正式测评协议

| 项目 | 设置 |
|---|---|
| 测评对象 | 四个 `global_step_2000` 正式 checkpoint |
| Policy/Cosmos seeds | 195、196、197、198 |
| Environment seed | 固定为 0 |
| Trial | task 7 的 50 个固定、有序 reset state |
| 主指标 | `success_once`，轨迹中至少成功一次 |
| 每个模型总轨迹数 | 4×50=200；四个 seed 重复相同 reset states，不是 200 个唯一场景 |
| Episode 上限 | 520 env step |
| Termination | 忽略提前终止，保持统一 rollout 合同 |
| Action adapter | `pi05_openpi` |
| Action execution prefix | 5 |
| OpenPI denoising | 10 step |
| Cosmos denoising | 5 step |
| 并行度 | 5 个 rollout rank，GPU 0–4；50 trial 均分 |
| 在线 Cosmos | 仅 Cosmos-only 和 Cosmos+RECAP 开启；每个 rollout rank 启动独立 Cosmos 子进程 |

评测配置与入口：

- [`evaluations/libero/pi05_task7_cosmos_recap/common.yaml`](../../evaluations/libero/pi05_task7_cosmos_recap/common.yaml)
- [`evaluations/run_pi05_libero_task7_cosmos_recap_matrix.sh`](../../evaluations/run_pi05_libero_task7_cosmos_recap_matrix.sh)
- [`evaluations/eval_pi05_libero_task7_cosmos_recap.py`](../../evaluations/eval_pi05_libero_task7_cosmos_recap.py)

## 9. 正式结果

### 9.1 四臂四 seed 矩阵

| 模型 | Seed 195 | Seed 196 | Seed 197 | Seed 198 | 合计 | 平均 ± 总体标准差 | 相对 baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| **baseline** | 41/50，82% | 45/50，90% | 47/50，94% | 48/50，96% | **181/200** | **90.5% ± 5.36%** | 0.0 pp |
| Cosmos-only | 44/50，88% | 40/50，80% | 37/50，74% | 45/50，90% | 166/200 | 83.0% ± 6.40% | -7.5 pp |
| RECAP-only | 45/50，90% | 44/50，88% | 46/50，92% | 38/50，76% | 173/200 | 86.5% ± 6.22% | -4.0 pp |
| Cosmos+RECAP | 42/50，84% | 36/50，72% | 45/50，90% | 39/50，78% | 162/200 | 81.0% ± 6.71% | -9.5 pp |

标准差是四个 seed 成功率的总体标准差（`ddof=0`）。合计列便于核对成功数，但四个 seed 使用同一组 50 个环境 reset states，因此不能把 200 条轨迹当作完全独立同分布样本计算显著性。

### 9.2 按 seed 的配对差值

| 模型减 baseline | Seed 195 | Seed 196 | Seed 197 | Seed 198 | 平均 |
|---|---:|---:|---:|---:|---:|
| Cosmos-only | +6 pp | -10 pp | -20 pp | -6 pp | -7.5 pp |
| RECAP-only | +8 pp | -2 pp | -2 pp | -20 pp | -4.0 pp |
| Cosmos+RECAP | +2 pp | -18 pp | -4 pp | -18 pp | -9.5 pp |

三个新增分支只在 seed 195 上高于 baseline，其余 seed 没有形成稳定增益。这更符合“seed 195 偶然有利”，而不是算法带来一致提升。

### 9.3 在线 Cosmos 证据与测评成本

| 实验臂 | 平均 wall time/seed | 相对 baseline | Query samples/seed | 四 seed value mean | Value 总范围 |
|---|---:|---:|---:|---:|---:|
| baseline | 8.33 min | 1.00× | 0 | — | — |
| Cosmos-only | 18.46 min | 2.22× | 5,200 | 0.6205 | [0.0483, 1.0000] |
| RECAP-only | 9.74 min | 1.17× | 0 | — | — |
| Cosmos+RECAP | 19.62 min | 2.36× | 5,200 | 0.6267 | [0.0312, 1.0000] |

每个在线分支、每个 seed 都有 520 个 query batch、5200 个 query sample，平均约 0.565 秒/sample。GPU 健康检查显示五个 OpenPI rollout worker 与五个 Cosmos value server 同时存活，GPU 0–4 各占约 15.9 GiB，rollout 阶段利用率约 97–100%。

## 10. 结果分析

### 10.1 新评测链路已经恢复可信性

未续训的 few-shot checkpoint 在参考链路上得到 52%–56%，正式 baseline 续训后四个 seed 为 82%–96%。这同时排除了“checkpoint 完全损坏”“task ID 选错”“50 条轨迹没有真正执行”和“指标始终写零”等解释。

16 份正式 JSON 均记录 task 7、50 条轨迹、环境 seed 0、正确 policy seed、`pi05_openpi` adapter、5-step action prefix、`model_type=openpi` 和对应正式 checkpoint。结果变化来自策略行为，而不是不同实验臂使用了不同任务集合。

### 10.2 当前超参数下，新增分支没有超过 task-specific SFT

baseline 从 52%–56% 的 few-shot 起点提升到 90.5%，说明 45 个 task-7 train episode 对普通 task-specific SFT 已经非常有效。Cosmos/RECAP 在这个较强 baseline 上没有增加成功率，反而分别下降 7.5、4.0 和 9.5 个百分点。

不能由此推断 Cosmos 或 RECAP 算法整体无效。当前实验只覆盖一个任务、一个训练 seed 和一个 2000-step checkpoint，没有为新分支单独调参，也没有 checkpoint sweep。

### 10.3 RECAP 标签严重偏向正类

训练 frames 中 91.66% 被标为 positive。训练时 positive 样本还有 90% 概率追加 positive prompt，因此绝大多数 update 都来自 positive conditional route，base/unconditional route 的覆盖较弱。RECAP-only 仍达到 86.5%，但没有稳定超过 baseline；优先应重新设计 split 或 failure sampling，使标签比例与 StarVLA 参考实验更接近。

### 10.4 Cosmos-only 存在需要单独验证的 train/eval value 差异

Cosmos-only 训练配置把 scalar value 固定为 0.5，以隔离 future visual latent；正式在线测评则把 Cosmos 当前预测的真实 value 输入同一 projector，四 seed 平均约为 0.6205。训练和测评的 value 分布并不一致，可能降低该分支表现。

下一次实验应至少增加两项严格对照：

1. 训练和测评都固定 value=0.5；
2. 训练和测评都使用真实 Cosmos value。

在这两项对照完成前，不宜把 Cosmos-only 的 -7.5 pp 全部归因于 future latent 无效。

### 10.5 在线 Cosmos 的成本较高

在线 Cosmos 将每 seed 的测评时间增加约 10–11 分钟，使总耗时达到 baseline 的 2.2–2.4 倍。由于成功率没有改善，当前设置的精度/成本比不理想。后续在扩大 seed 或 task 数量前，应先用离线 value–return 相关性和小规模 matched ablation 验证 conditioning 是否有信号。

### 10.6 `success_at_end` 不是本实验主指标

四臂平均 `success_at_end` 约为 9.5%–10.0%，显著低于 `success_once`。评测在首次成功后仍继续执行动作，策略可能破坏已完成状态；因此主结论使用 LIBERO 常用的 `success_once`。若部署关心完成后保持状态，需要加入成功检测后的 stop/no-op 评测。

## 11. 验证与审计

完成的验证包括：

- 真实 Cosmos action 数据检查：gripper 唯一值严格为 `{-1, +1}`；
- 非对称 RGB 样本检查：policy 图像等于 Cosmos JPEG 的一次水平翻转；
- 动作检查：前六维 bitwise 保持，gripper 严格映射为 `1/0`；
- cache 检查：转换前后 Cosmos scalar value 与 future latent bitwise 不变；
- 50 份 task-7 cache/sidecar 全部存在，45 train / 5 validation，SHA-256 关系通过；
- 7 GPU、1-step 正式训练 smoke 通过，loss/grad norm 有限；
- Cosmos 在线分支真实启动五个独立子进程并产生非零 value 统计；
- 四个 2000-step full-weight checkpoint 均存在，包含 7 个 DCP shard；
- 16 份评测结果执行自动契约审计，`audit_errors=0`；
- 训练和测评 controller 日志未发现 traceback、worker crash、CUDA OOM 或 NaN；
- 相关单元/回归测试共 **75 passed**，Ruff 检查通过；测试仅有一个与本实验无关的 warning。

重点回归测试：

- [`tests/unit_tests/test_cosmos_recap.py`](../../tests/unit_tests/test_cosmos_recap.py)
- [`tests/unit_tests/test_cosmos_recap_model.py`](../../tests/unit_tests/test_cosmos_recap_model.py)
- [`tests/unit_tests/test_cosmos_recap_online.py`](../../tests/unit_tests/test_cosmos_recap_online.py)
- [`tests/unit_tests/test_cosmos_value_adapter.py`](../../tests/unit_tests/test_cosmos_value_adapter.py)
- [`tests/unit_tests/test_openpi_cosmos_recap.py`](../../tests/unit_tests/test_openpi_cosmos_recap.py)
- [`tests/unit_tests/test_libero_fewshot.py`](../../tests/unit_tests/test_libero_fewshot.py)
- [`tests/unit_tests/test_pi05_libero_eval.py`](../../tests/unit_tests/test_pi05_libero_eval.py)

## 12. 局限与下一步建议

按优先级建议：

1. **先做 Cosmos-only matched-value 对照。** 消除训练固定 0.5、测评真实 value 的分布差异。
2. **重新平衡 RECAP 数据。** 增加失败 episode 或按标签分层采样，避免 91.7% positive；同时报告每个 batch 的 positive/conditional 比例。
3. **验证 Cosmos value 是否真的可排序。** 保存每个 task/trial、每个 replanning step 的 value、实际后续 return 和最终成功，计算 rank correlation、AUC 与 calibration，而不是只看 value mean。
4. **增加训练 seed。** 当前每臂只有 train seed 42；建议至少 3 个训练 seed，再在相同 reset states 上做配对测评。
5. **保存中间 checkpoint。** 将 `save_interval` 改为 500，评测 step 500/1000/1500/2000，判断新增分支是否早期有效但后期退化。
6. **小规模调参后再扩大矩阵。** 优先扫描 RECAP guidance scale、unconditional probability、Cosmos dropout 和 projector LR；先用 10–20 条轨迹筛选，再运行完整 4×4×50。
7. **持久化 per-trial 结果。** 当前正式 JSON 只保存聚合指标；有 per-trial 数据后才能进行可靠的配对检验和错误案例分析。

## 13. 复现命令

前提：Ray 已在单机 7 GPU 环境启动，`REPO_PATH` 指向当前 RLinf checkout，OpenPI tokenizer、PI0.5 checkpoint、Cosmos checkpoint、rollout cache 和 RECAP sidecar 均存在。

训练四臂：

```bash
export REPO_PATH=/private/Projects/RLinf
export RLINF_TASK7_EXPERIMENT_ROOT="$REPO_PATH/results/pi05_libero_task7_cosmos_recap_openpi_io_v2"
bash examples/sft/run_pi05_libero_task7_cosmos_recap_matrix.sh
```

测评四臂四 seed：

```bash
export REPO_PATH=/private/Projects/RLinf
export RLINF_TASK7_EXPERIMENT_ROOT="$REPO_PATH/results/pi05_libero_task7_cosmos_recap_openpi_io_v2"
bash evaluations/run_pi05_libero_task7_cosmos_recap_matrix.sh
```

矩阵脚本会跳过已有且 `status=passed` 的结果，允许安全续跑。正式测评默认从四个 `task7_<arm>/checkpoints/global_step_2000` 目录加载权重。

相关测试：

```bash
.venv/bin/python -m pytest -q \
  tests/unit_tests/test_cosmos_recap.py \
  tests/unit_tests/test_cosmos_recap_model.py \
  tests/unit_tests/test_cosmos_recap_online.py \
  tests/unit_tests/test_cosmos_value_adapter.py \
  tests/unit_tests/test_openpi_cosmos_recap.py \
  tests/unit_tests/test_libero_fewshot.py \
  tests/unit_tests/test_pi05_libero_eval.py
```

## 14. 产物索引

### 14.1 正式结果与日志

- [正式结果根目录](../../results/pi05_libero_task7_cosmos_recap_openpi_io_v2)
- [训练 controller 日志](../../results/pi05_libero_task7_cosmos_recap_openpi_io_v2/training_controller.log)
- [测评 controller 日志](../../results/pi05_libero_task7_cosmos_recap_openpi_io_v2/eval_controller.log)
- [few-shot 修正链路预检结果](../../results/pi05_task7_preflight_openpi_io_v2/libero_10/global_step_6000/eval_metrics.json)
- [历史 few-shot 56% 结果](../../results/pi05_libero_four_suite_fewshot_eval/seed42_k10_20000/libero_10/global_step_6000/eval_metrics.json)
- [旧版全 0 结果目录](../../results/pi05_libero_task7_cosmos_recap)

### 14.2 正式 checkpoint

- `results/pi05_libero_task7_cosmos_recap_openpi_io_v2/task7_baseline/checkpoints/global_step_2000`
- `results/pi05_libero_task7_cosmos_recap_openpi_io_v2/task7_cosmos_only/checkpoints/global_step_2000`
- `results/pi05_libero_task7_cosmos_recap_openpi_io_v2/task7_recap_only/checkpoints/global_step_2000`
- `results/pi05_libero_task7_cosmos_recap_openpi_io_v2/task7_cosmos_plus_recap/checkpoints/global_step_2000`

每个 seed 的原始记录位于：

```text
results/pi05_libero_task7_cosmos_recap_openpi_io_v2/
  <arm>/seed_<195|196|197|198>/eval_result.json
```

## 15. 最终结论

本实验完成了从 StarVLA 思路到 RLinf 原生 OpenPI 的继承式迁移，统一了 few-shot gripper 与图像方向，确认 Cosmos value/latent 不应随 policy 图像一起翻转，并建立了可续跑、可审计的四臂四 seed 测评矩阵。旧版全 0 已被消除，正式 baseline 达到 90.5%。

在当前 task 7、train seed 42、2000-step 设置下，Cosmos-only、RECAP-only 和 Cosmos+RECAP 均未超过 baseline。补充的 fixed/fixed Cosmos-only 对照已完成，四 seed 平均成功率为 84.0%；工程闭环已经成立，但算法收益尚未成立。真实 value 的 2000-step 训练/四 seed 测评按当前实验决策暂缓。

## 16. 补充对照：Cosmos-only 训练与测评均固定 value=0.5

### 16.1 实验状态与契约

本补充实验复用原 Cosmos-only 的 2000-step checkpoint；该 checkpoint 的训练 value 已是固定 `0.5`。新增测评显式设置 `rollout.online_cosmos.value_override: 0.5`，因此训练与测评的 scalar value 契约完全一致。Cosmos 仍然在线运行并提供 `future_visual_latent`，只有输入策略的 scalar value 被覆盖。

| 项目 | 配置 |
|---|---|
| 实验臂 | `cosmos_only_fixed_value` |
| 任务 | task 7，LIBERO-10 |
| checkpoint | `task7_cosmos_only/checkpoints/global_step_2000` |
| value contract | `fixed_train_fixed_eval` |
| policy/Cosmos seeds | 195、196、197、198 |
| 每个 seed | 50 条轨迹 |
| 环境 reset | seed 0，固定且有序 reset state IDs |
| action adapter | `pi05_openpi`，chunk 5 |
| 设备 | rollout/Cosmos GPU 0–4；LIBERO EGL GPU 6 |

### 16.2 结果

| seed | 成功数 | 成功率 | 原始 Cosmos value 均值 | conditioning value min/mean/max | query batches/samples |
|---:|---:|---:|---:|---|---:|
| 195 | 42/50 | 84% | 0.6153 | 0.5 / 0.5 / 0.5 | 520 / 5200 |
| 196 | 38/50 | 76% | 0.6044 | 0.5 / 0.5 / 0.5 | 520 / 5200 |
| 197 | 43/50 | 86% | 0.6258 | 0.5 / 0.5 / 0.5 | 520 / 5200 |
| 198 | 45/50 | 90% | 0.6393 | 0.5 / 0.5 / 0.5 | 520 / 5200 |
| **平均** | **168/200** | **84.0%** | **0.6212** | **0.5 / 0.5 / 0.5** | **2080 / 20800** |

四 seed 成功率的样本标准差约为 5.9 个百分点。作为上下文，原先“训练固定 0.5、测评使用真实在线 value”的 Cosmos-only 结果为 83.0%；在本 matched 对照中提高 1.0 个百分点，尚不足以说明固定 value 带来算法收益。

### 16.3 自动审计

四份 `eval_result.json` 均满足：`status=passed`、50 条轨迹、`value_contract=fixed_train_fixed_eval`、`value_override=0.5`、原始 Cosmos value 仍为非恒定真实预测、conditioning value 的 min/mean/max 均精确为 0.5、520 query batches/5200 samples，以及五个在线 worker 的 CUDA 可见设备依次为 0–4。测评完成后七张 GPU 均已释放。

结果文件：

```text
results/pi05_libero_task7_cosmos_value_matched_openpi_io_v2/
  cosmos_only_fixed_value/seed_{195,196,197,198}/eval_result.json
```

### 16.4 真实 value 实验暂缓

随后启动的 `real_train_real_eval` 训练在模型初始化阶段按用户要求停止，Ray worker 已清理，未生成真实 value checkpoint，也未进行真实 value 测评。因此本报告当前只记录 fixed/fixed 补充结果；真实 value 结果不应被当作 0、失败或缺失测评结果。
