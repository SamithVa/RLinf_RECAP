# RLinf OPD × LIBERO-Spatial 实验报告

实验日期：2026-07-31 至 2026-08-04  
训练运行：`20260731-14:41:47-libero_spatial_opd_openvlaoft_7gpu`  
独立评估：`opd_spatial_full_20260804`  
状态：训练人工停止于完成 step 81 后；baseline、step 10–80 的全部已保存 checkpoint 及 teacher 均已完成独立评估。

## 1. 结论摘要

- 独立评估覆盖 10 个模型状态，每个状态使用相同的 500 条固定 LIBERO-Spatial 轨迹，共计 5,000 条轨迹。
- 初始 baseline 的 `success_once` 为 **74.4%**；teacher 为 **91.4%**。
- OPD 在前 10 step 即提升至 **87.8%**，获得了 baseline 到最佳点总增益的 72.0%。
- 最佳 checkpoint 是 **step 70：93.0%（465/500）**，相对 baseline 提升 **18.6 个百分点**，失败率由 25.6% 降至 7.0%，即失败率相对下降 **72.7%**。
- step 70 的点估计比 teacher 高 1.6 个百分点，但二者 95% Wilson 区间明显重叠；现有单次 500 轨迹结果支持“达到 teacher 水平”，不足以证明统计显著地超过 teacher。
- step 80 为 92.2%，较 step 70 回落 0.8 个百分点，但仍处于统计波动范围内。以主指标选择模型时推荐 step 70；若更重视成功后保持最终状态，则 step 30 的 `success_at_end=85.0%` 更好。

## 2. 主图

![OPD 成功率随训练 step 的变化](opd_success_vs_step.png)

图 1：baseline 作为 step 0；蓝线为 OPD student 的 `success_once`，误差棒为每个 500 轨迹样本的 95% Wilson 区间；红色虚线为 teacher 点估计上界 91.4%，浅红区域为 teacher 的 95% Wilson 区间。step 70 的 93.0% 是本次扫描的最佳点。

矢量版本：[SVG](opd_success_vs_step.svg) · [PDF](opd_success_vs_step.pdf)

## 3. 实验设置

### 3.1 训练

| 项目 | 设置 |
|---|---|
| 任务 | LIBERO-Spatial |
| Student 初始化 | `./model/RLinf-OpenVLAOFT-LIBERO-130-Base-Lora` |
| Teacher | `./model/RLinf-OpenVLAOFT-LIBERO-130` |
| 模型 | OpenVLA-OFT，BF16，FlashAttention 2 |
| 算法 | OPD；token-level `A = log π_teacher − log π_student` |
| 资源 | 单机 7× NVIDIA L20；actor、rollout、env 共置于 GPU 0–6 |
| Actor | FSDP full-shard、gradient checkpointing、LR `2e-6` |
| Batch | micro batch 40，global batch 5,040，7 rank 下梯度累积 18 次 |
| 训练环境 | 56 个并行环境，group size 8，9 个 rollout epoch，共 504 条轨迹/step |
| 轨迹 | 240 环境步，action chunk 8；采样温度 1.6 |
| Checkpoint | 每 10 step 保存；现有 step 10、20、…、80 |
| 运行进度 | 目标 200 step，人工停止于完成 step 81；最近可恢复点为 step 80 |
| 训练耗时 | 到 step 80 为 96:05:26；到 step 81 为 97:17:27，约 0.83 step/小时 |

为提升 7 卡利用率，训练实现采用 rollout 模型及时释放、teacher CPU 预加载、teacher 打分后释放、环境 bootstrap 与后续阶段重叠，以及 500 GiB 主机内存作为阶段缓冲。该配置避免同时常驻多份 teacher 对显存的挤占，但单个训练 step 仍主要受 LIBERO 环境交互和 teacher/actor 阶段串行依赖限制。

### 3.2 独立评估

| 项目 | 设置 |
|---|---|
| 评估对象 | baseline、step 10–80 共 8 个 checkpoint、teacher |
| 覆盖范围 | 每模型 500 个唯一 `(task_id, trial_id)`，固定且有序 |
| 公平性 | 每次切换模型后将 Python、NumPy、PyTorch 随机数重置为 seed 0 |
| 并行度 | 7 GPU × 18 env/GPU = 126 个并行环境 |
| 环境调度 | 每个 env 最多连续运行 4 条 240-step 轨迹，504 个槽位中只计数 500 个唯一试验 |
| EGL | NVIDIA EGL，来自 `/private/nvidia-egl`；物理 GPU 0–6 一一映射 |
| 策略采样 | `do_sample=True`，temperature 1.6，top-p 1.0 |
| Episode | 固定 240 step；忽略提前终止，以一致长度计算 `success_once` 和 `success_at_end` |
| 主指标 | `success_once`：一条轨迹中至少成功一次的比例 |
| 统计区间 | 基于成功数/500 的双侧 95% Wilson score interval |

评估进程保留 126 个 LIBERO/EGL worker，只在模型之间热切换权重。纯评估累计耗时约 **1.54 小时**，平均 **9.25 分钟/模型**；该数字不包括第一次创建环境和模型切换的额外时间。

## 4. 完整独立评估结果

| 模型 | 成功数/500 | `success_once` | 95% Wilson CI | 较 baseline | 与 teacher 差值 | `success_at_end` | 纯评估耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline（step 0） | 372/500 | 74.4% | [70.4%, 78.0%] | +0.0 pp | -17.0 pp | 69.0% | 9.10 min |
| Step 10 | 439/500 | 87.8% | [84.6%, 90.4%] | +13.4 pp | -3.6 pp | 81.6% | 9.13 min |
| Step 20 | 449/500 | 89.8% | [86.8%, 92.2%] | +15.4 pp | -1.6 pp | 84.4% | 9.24 min |
| Step 30 | 453/500 | 90.6% | [87.7%, 92.9%] | +16.2 pp | -0.8 pp | **85.0%** | 9.25 min |
| Step 40 | 456/500 | 91.2% | [88.4%, 93.4%] | +16.8 pp | -0.2 pp | 82.8% | 9.27 min |
| Step 50 | 456/500 | 91.2% | [88.4%, 93.4%] | +16.8 pp | -0.2 pp | 79.4% | 9.24 min |
| Step 60 | 453/500 | 90.6% | [87.7%, 92.9%] | +16.2 pp | -0.8 pp | 74.6% | 9.31 min |
| **Step 70** | **465/500** | **93.0%** | **[90.4%, 94.9%]** | **+18.6 pp** | **+1.6 pp** | 74.6% | 9.33 min |
| Step 80 | 461/500 | 92.2% | [89.5%, 94.2%] | +17.8 pp | +0.8 pp | 69.0% | 9.27 min |
| Teacher | 457/500 | 91.4% | [88.6%, 93.6%] | +17.0 pp | +0.0 pp | 46.4% | 9.39 min |

在该评估配置中 `reward_coef=1`，因此 `eval/return` 与 `success_once` 数值相同。`eval/reward` 还反映首次成功所需时间，完整原始值保存在评估 `summary.csv` 和各模型的 `eval_metrics.json` 中。

## 5. 结果分析

### 5.1 学习速度与平台期

step 10 已从 74.4% 提升到 87.8%，贡献了 baseline 到 step 70 总提升的 72.0%，说明 OPD 的主要收益很早出现。step 20–40 继续缓慢提升，并在 step 40 达到 91.2%，与 teacher 仅差 0.2 个百分点。step 40–80 的结果集中在 90.6%–93.0%，呈现平台期和小幅随机波动，而不是严格单调增长。

### 5.2 Teacher 上界的解释

teacher 在本次随机采样评估中的点估计为 91.4%。step 70 和 step 80 的点估计略高于这条参考线，但 step 70 仅比 teacher 多成功 8/500 条轨迹，且 95% 区间分别为 `[90.4%, 94.9%]` 和 `[88.6%, 93.6%]`。因此图中的“teacher 上界”应理解为经验参考线，而不是严格不可超过的数学上界。

要检验 student 是否真实优于 teacher，需要保存每个 `(task_id, trial_id)` 的成败结果并进行配对检验，同时在多个 rollout seed 上重复评估。当前汇总指标不足以支持显著超越的结论。

### 5.3 OPD 收敛信号

训练 TensorBoard 中，`train/actor/opd_reverse_kl` 从 global step 1 的 0.8242 降至 global step 80 的 0.0471，下降 **94.3%**；`actor/grad_norm` 同期从 11.46 降至 0.551。训练环境的在线 `success_once` 从 59.9% 提升到 step 80 的 94.6%。这三项共同说明 student 已快速接近 teacher 的动作分布并进入稳定区间。

训练在线成功率使用每 step 504 条训练轨迹，其状态分配、提前终止和奖励缩放与独立评估不同，因此不能把 94.6% 直接当作固定测试集成绩；模型选择应以第 4 节的独立 500 轨迹评估为准。

### 5.4 `success_once` 与 `success_at_end` 的分离

评估设置在首次成功后仍持续执行动作直至 240 step。因而：

- `success_once` 回答“轨迹中是否至少成功过一次”，是标准主指标；
- `success_at_end` 回答“第 240 step 时是否仍处于成功状态”，用于诊断成功后的状态保持能力。

teacher 的 `success_once=91.4%`，但 `success_at_end=46.4%`；step 70 分别为 93.0% 和 74.6%。这不是聚合错误，而是说明策略在完成任务后继续动作，可能把已成功状态重新破坏。若部署要求机器人完成后稳定停止，应增加成功检测后的 stop/no-op 机制，或单独采用提前终止评估。

## 6. 模型选择建议

1. **主推荐：step 70。** 固定测试集 `success_once` 最高，为 93.0%。
2. **保守推荐：step 40。** 仅训练到 step 40 即达到 91.2%，几乎追平 teacher；在训练成本敏感时性价比更高。
3. **最终状态优先：step 30。** `success_at_end=85.0%` 是所有已评估模型中最高。
4. 暂不因为 step 80 的 0.8 个百分点回落而判定退化；该差异小于单次 500 轨迹评估的不确定性。

## 7. 局限与下一步

- 当前每个模型只有一个随机 rollout seed；建议至少运行 3–5 个 seed，报告均值和跨 seed 方差。
- 应持久化每个 task/trial 的结果，给出 10 个 LIBERO-Spatial task 的分项成功率及 student–teacher 配对检验。
- 为部署增加“首次成功后停止”的评估，单独衡量成功保持和安全终止能力。
- 如果继续训练到 200 step，建议每 10 step 独立评估并采用 early stopping；现有曲线表明 step 40 后边际收益已显著减小。
- 当前结论只覆盖 LIBERO-Spatial；泛化结论需要在 LIBERO-Object、Goal、Long 等任务套件复验。

## 8. 可复现性与产物

原始汇总：[`summary.csv`](../../logs/eval/opd_spatial_full_20260804/summary.csv)  
评估日志：[`in_process.log`](../../logs/eval/opd_spatial_full_20260804/in_process.log)  
评估配置：[`libero_spatial_opd_openvlaoft_eval.yaml`](../../evaluations/libero/libero_spatial_opd_openvlaoft_eval.yaml)  
训练配置：[`libero_spatial_opd_openvlaoft_7gpu.yaml`](../../examples/embodiment/config/libero_spatial_opd_openvlaoft_7gpu.yaml)

重新生成主图：

```bash
.venv_opd/bin/python \
  reports/opd_spatial_full_20260804/plot_success_vs_step.py
```

报告目录还包含：

- [`opd_engineering_reuse_guide.md`](opd_engineering_reuse_guide.md)：本实验的训练、评估、资源生命周期及跨模型/环境复用工程指南；
- [`plot_data.csv`](plot_data.csv)：主图使用的精确数据和 95% 区间；
- [`plot_success_vs_step.py`](plot_success_vs_step.py)：确定性绘图脚本；
- [`export_manifest.json`](export_manifest.json)：源数据及 PNG/SVG/PDF 的 SHA-256 provenance；
- [`opd_success_vs_step.png`](opd_success_vs_step.png)、[`SVG`](opd_success_vs_step.svg)、[`PDF`](opd_success_vs_step.pdf)：主图导出文件。
