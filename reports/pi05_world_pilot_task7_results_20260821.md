# π0.5 × World Pilot task 7 评测结果

日期：2026-08-21  
任务：LIBERO benchmark `task_id=7`，`LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket`  
基础模型：`model/Pi05_few_shot_libero/global_step_6000`  
评测结果目录：`results/pi05_world_pilot_task7_v1_eval/`

## 评测合同

- 环境：标准 LIBERO-10，固定 `task_id=7`。
- 环境 seed：`0`。
- 每个 seed：50 个有序 reset states。
- policy/WAM eval seeds：`195, 196, 197, 198`。
- E0–E3 使用各自 seed-42、`global_step_2050` checkpoint。
- E4/E5 不训练，均复用 E3 `full` checkpoint。
- E4 `joint_shuffle_eval`：同一个 batch 内联合置换 future latent 和 action prior，保持二者配对但破坏与当前 observation 的对应关系。
- E5 `zero_condition_eval`：将 future latent 和 action prior 同时置零。
- Cosmos value：所有 arm 均未解码、未传输、未消费。
- 非 baseline arm 每个 eval seed 产生 5,200 个 WAM 样本；平均 WAM 延迟约 0.565 s/sample。

## 成功率

`success_once` 为每条轨迹是否曾经成功，括号内为成功条数/50。

| Arm | seed 195 | seed 196 | seed 197 | seed 198 | 合计 | 平均 |
|---|---:|---:|---:|---:|---:|---:|
| E0 baseline | 78% (39/50) | 72% (36/50) | 60% (30/50) | 66% (33/50) | 138/200 | **69.0%** |
| E1 latent steering | 88% (44/50) | 82% (41/50) | 82% (41/50) | 78% (39/50) | 165/200 | **82.5%** |
| E2 action steering | 86% (43/50) | 86% (43/50) | 84% (42/50) | 86% (43/50) | 171/200 | **85.5%** |
| E3 full | 94% (47/50) | 86% (43/50) | 88% (44/50) | 96% (48/50) | 182/200 | **91.0%** |
| E4 joint shuffle | 86% (43/50) | 86% (43/50) | 88% (44/50) | 84% (42/50) | 172/200 | **86.0%** |
| E5 zero condition | 82% (41/50) | 88% (44/50) | 86% (43/50) | 84% (42/50) | 170/200 | **85.0%** |

## 相对结果

相对 E0 的平均成功率变化：

| 对比 | 变化 |
|---|---:|
| E1 − E0 | +13.5 pp |
| E2 − E0 | +16.5 pp |
| E3 − E0 | +22.0 pp |
| E4 − E0 | +17.0 pp |
| E5 − E0 | +16.0 pp |
| E3 − max(E1, E2) | +5.5 pp |
| E4 − E3 | −5.0 pp |
| E5 − E3 | −6.0 pp |

## 逐 seed 结果文件

每个 JSON 均由 `WorldPilotEvalRunner` 写入并包含 resolved Hydra config、checkpoint、评测 seed、WAM 查询统计和 `intervention_mode`：

```text
results/pi05_world_pilot_task7_v1_eval/
  baseline/seed_{195,196,197,198}/eval_result.json
  latent_steering/seed_{195,196,197,198}/eval_result.json
  action_steering/seed_{195,196,197,198}/eval_result.json
  full/seed_{195,196,197,198}/eval_result.json
  joint_shuffle_eval/seed_{195,196,197,198}/eval_result.json
  zero_condition_eval/seed_{195,196,197,198}/eval_result.json
```

## 初步结论

E1、E2 和 E3 均高于 baseline，E3 达到 91.0%，并比两个单路径 arm 的较高值再提升 5.5 个百分点。E4 和 E5 仍分别达到 86.0% 和 85.0%，没有回落到 baseline；因此本轮控制实验说明模型在错误配对或零条件下仍具有较强鲁棒性，尚不能据此断言推理时必须依赖精确的 paired WAM 信息。后续应结合 latent/action 注入强度、条件 dropout 和更严格的独立置换控制继续分析。

