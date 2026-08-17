# RLinf 中 PI0.5、Cosmos 与 RECAP 迁移任务清单

更新时间：2026-08-11

本文档是当前迁移工作的状态基线。状态只按实际代码和已保存的测试证据判定，不把“依赖已安装”或“模块可导入”记作“功能已实现”。

状态含义：

- ✅ 已实现且已有测试证据。
- 🟡 已实现基础代码，但仍需真实数据、分布式训练或回归测试。
- ❌ 尚未实现。
- ⏸ 可选或后续工程化项目，不阻塞最小闭环。

## 当前结论

当前已经完成三条可运行链路：第一条是“RLinf Cosmos adapter → 独立 Ray value
Worker → 可恢复 cache → RECAP sidecar”；第二条是“真实 Cosmos cache/RECAP
sidecar → PI0.5 Cosmos prefix/CFG → RLinf Ray/FSDP actor update → checkpoint
save/resume”；第三条是“RLinf LIBERO 环境观测 → 在线 Cosmos value/future latent →
PI0.5 CFG rollout → 固定 action prefix 执行”。因此，可以确认基于预计算缓存的
Cosmos+RECAP 训练最小闭环以及在线 Cosmos 策略评测最小闭环均已完成。

已验证真实 StarVLA PI0.5 checkpoint、真实成功/失败 rollout、真实 Cosmos value/
future latent、StarVLA 数值对齐、正负 CFG 路由、独立学习率优化器，以及正式
Hydra/Ray/FSDP 训练入口。复制并更新依赖后的统一 `.venv` 已通过原 OPD
OpenVLA-OFT 7 卡 3 步回归、RLinf 原生 OpenPI embodied e2e，以及关闭 Cosmos 后的
原生 OpenPI-CFG 非零学习率 optimizer step。仍不能宣称“在线联合 Runner”已完成：
当前训练 Runner 消费严格校验的离线缓存，尚未在同一训练生命周期内调度 Cosmos
Worker 动态生成 value/latent。LIBERO-10 的 500 个 rollout、137752 帧已于
2026-08-11 使用 7 个确定性分片完成全量缓存，并完成 10 个任务的 RECAP calibration
和 500 份 sidecar。四组组件消融配置及其正式 Ray/FSDP 单步 smoke 已完成；
组合模型已完成 1 条 trajectory/20 control steps 的真实在线评测 smoke。四组均已
完成 2000-step 正式训练并保存 `global_step_500/1000/1500/2000` checkpoint；7 卡
在线评测 batch=4 与 batch=8 pilot 均已通过。当前正在依次运行同 seed、同
task/trial 的四组完整 LIBERO success-rate 评测；工程化安装仍待完成。

Cosmos 推理/训练链路的验收状态：

1. [x] RLinf 代码负责构造和加载本地 Cosmos checkpoint。
2. [x] RLinf Worker 接收图像、机器人状态和任务文本，并返回经过校验的 value/latent。
3. [x] 已完成真实 checkpoint、真实数据的 GPU 推理，而不只是 Python import。
4. [ ] 同一个训练 Runner 通过 Hydra/Ray placement 同时调度 actor 与在线 Cosmos Worker；当前为独立缓存生成阶段加正式 actor 训练阶段。
5. [x] 推理结果已进入 cache、RECAP advantage 和 actor update，并通过端到端 smoke。
6. [x] 专用 RLinf 评测入口已把实时环境观测送入 Cosmos，并把 value/latent 注入
   PI0.5 rollout；该入口为显式 opt-in，不改变现有 RLinf 评测入口。

## 一、已实现且已验证

### 1. 资产与数据预检

- [x] ✅ 检查 `datasets/` 和 `model/` 下的本地资产。
- [x] ✅ 校验 PI0.5、Cosmos Policy、Cosmos Predict2 tokenizer/base model 的 HFD manifest 和文件大小。
- [x] ✅ 扫描 `LIBERO-Cosmos-Policy`：2000 个 HDF5 trajectory，1700 个成功、300 个失败。
- [x] ✅ 扫描 `LIBERO_LeRobot_v3`：5614 个 episode、842714 帧，覆盖 spatial、object、goal、10 和 90 五个 suite。
- [x] ✅ 严格预检返回 `READY`。
- [x] ✅ 生成资产报告：`reports/cosmos_recap_phase1_20260810/asset_manifest.json`。
- [x] ✅ 已知非阻塞警告：PI0.5 权重旁仍有 `.aria2` 控制文件，但实际大小和 manifest 均通过。

### 2. LIBERO 数据契约与任务映射

- [x] ✅ 实现 Cosmos HDF5 episode 文件名的严格解析。
- [x] ✅ 实现任务文本规范化和基于文本的 suite/task 映射。
- [x] ✅ 检测出 40 个任务中有 33 个数值 task-id 不一致。
- [x] ✅ 明确禁止通过 episode 序号或数值 task-id 直接对齐 Cosmos HDF5 与当前 LeRobot 数据。
- [x] ✅ 实现 LeRobot v3 episode 元数据、packed parquet、packed video 路径、帧区间和任务文本校验。
- [x] ✅ 实现当前数据集 fingerprint，供缓存身份和可恢复生成使用。

相关代码：

- `rlinf/data/cosmos_recap/contracts.py`
- `rlinf/data/cosmos_recap/normalization.py`

### 3. OpenPI 归一化统计

- [x] ✅ 从当前 LeRobot v3 的 LIBERO-10 数据重新计算 OpenPI quantile normalization statistics。
- [x] ✅ 统计覆盖 379 个 episode、101469 个 transition。
- [x] ✅ 生成 OpenPI 原生格式：`datasets/derived/cosmos_recap/libero_10/norm_stats.json`。
- [x] ✅ 生成带 fingerprint 和来源信息的 provenance manifest：`datasets/derived/cosmos_recap/libero_10/norm_stats.manifest.json`。
- [x] ✅ 校验 q01/q99 与现有 checkpoint 统计一致。

### 4. StarVLA PI0.5 到 RLinf OpenPI 的 checkpoint 接入

- [x] ✅ 实现 StarVLA PI0.5 key 到原生 OpenPI key 的转换。
- [x] ✅ 支持 `native`、`starvla_pi05` 和 `auto` 三种 checkpoint format。
- [x] ✅ 对 StarVLA 分支执行严格 key/shape 审计和 `strict=True` 加载。
- [x] ✅ 默认 `native` 分支仍保留原 RLinf 加载路径，新增逻辑只在显式配置时启用。
- [x] ✅ 813/813 个 tensor key 和 shape 完全匹配，无 missing、unexpected 或 shape mismatch。
- [x] ✅ 保存兼容性报告：`reports/cosmos_recap_phase1_20260810/pi05_native_compatibility.json`。

相关代码：

- `rlinf/data/cosmos_recap/checkpoint.py`
- `rlinf/models/embodiment/openpi/__init__.py`
- `toolkits/cosmos_recap/audit_pi05_compatibility.py`

### 5. PI0.5 真实 GPU 推理

- [x] ✅ 通过 RLinf 的 `get_model()` 加载 StarVLA PI0.5，而不是只检查 safetensors header。
- [x] ✅ 加载 3616757520 个参数。
- [x] ✅ 使用本地 tokenizer 和新生成的 normalization statistics。
- [x] ✅ 在 NVIDIA L20 上完成真实前向。
- [x] ✅ 输出 action shape 为 `[1, 10, 7]`，所有值均为有限值。
- [x] ✅ 本次 smoke 的加载时间约 130.82 秒、前向约 1.57 秒、峰值显存约 7.64 GB。
- [x] ✅ 保存运行报告：`reports/cosmos_recap_phase1_20260810/pi05_runtime_smoke.json`。

相关脚本：`toolkits/cosmos_recap/smoke_pi05_runtime.py`。

### 6. Cosmos 专用运行环境

- [x] ✅ 主环境由 `.venv_opd` 独立复制为 `.venv`，旧 shebang 已替换。
- [x] ✅ PI0.5 主环境保持 Torch 2.6.0+cu124 和 Transformers 4.53.2。
- [x] ✅ 因 Cosmos 与 OpenPI 的 Torch、Transformers、NumPy 和 `ml-dtypes` 版本冲突，建立独立解释器 `.venv/cosmos/bin/python`。
- [x] ✅ Cosmos 环境使用 Python 3.10、Torch 2.7.0+cu128、torchvision 0.22.0+cu128 和 Transformers 4.57.1。
- [x] ✅ 已安装并导入 `flash-attn 2.7.3`、`natten 0.21.0`、`transformer-engine 2.2`、`xformers 0.0.30`。
- [x] ✅ 已验证 CUDA 12.8 可用并识别 NVIDIA L20。
- [x] ✅ 已导入 Cosmos 的 `checkpoint_db`、`cosmos_utils` 和 `wan2pt1` 模块。
- [x] ✅ Cosmos fork 当前固定来源提交为 `85614b39941d424f7d8857773ce79f1130709dc8`。

注意：Cosmos 重依赖仍只存在于专用 Python 3.10 环境；实际 checkpoint 推理证据
见第 10、11 节。

### 7. 缓存与状态转换基础函数

- [x] ✅ 实现 OpenPI 8 维 state 与 Cosmos 9 维 proprio 的双向转换。
- [x] ✅ 实现 quaternion/axis-angle 转换及 round-trip 测试。
- [x] ✅ 实现 action chunk 的边界 padding。
- [x] ✅ 实现基于 dataset fingerprint、episode 和 frame 的确定性 seed。
- [x] ✅ 定义 suite 分区的 Cosmos cache 路径和 HDF5 schema validator。
- [x] ✅ 缓存身份不依赖旧 Cosmos HDF5 episode 序号。

相关代码：

- `rlinf/data/cosmos_recap/libero.py`
- `rlinf/data/cosmos_recap/cache.py`

### 8. RECAP 数学基础

- [x] ✅ 实现 reward/return 构造。
- [x] ✅ 实现 `[-1, 0]` value normalization。
- [x] ✅ 实现单调 isotonic regression/PAVA。
- [x] ✅ 实现与 StarVLA 公式一致的 N-step TD advantage。
- [x] ✅ 实现确定性 train/validation episode split。
- [x] ✅ 实现按任务计算 failure threshold。
- [x] ✅ 实现 success 全正样本和 failure top-quantile 标签语义。

相关代码：`rlinf/data/cosmos_recap/advantages.py`。

### 9. 已完成的自动测试

- [x] ✅ `tests/unit_tests/test_cosmos_recap.py`：14/14 通过。
- [x] ✅ `tests/unit_tests/test_cosmos_value_adapter.py`：5/5 通过。
- [x] ✅ `tests/unit_tests/test_cosmos_recap_model.py`：4/4 通过。
- [x] ✅ Cosmos/RECAP 离线链路相关单元测试 23/23 通过；在线观测转换、响应校验、
  action prefix、统计聚合和在线/休眠 projector 配置校验 13/13 通过，相关测试
  合计 36/36。
- [x] ✅ 新增代码 Ruff 检查通过。
- [x] ✅ 严格资产预检通过。
- [x] ✅ PI0.5 813/813 兼容性审计通过。
- [x] ✅ PI0.5 真实 GPU runtime smoke 通过。
- [x] ✅ Cosmos 真实 checkpoint、真实 LeRobot 帧 runtime smoke 通过。
- [x] ✅ RLinf Cluster/Ray → value Worker → Cosmos 子进程的真实帧 RPC 通过。
- [x] ✅ 生成并校验一个 214 帧完整 episode 的真实 Cosmos cache。
- [x] ✅ 生成并校验一对真实成功/失败 rollout 的完整 Cosmos cache。
- [x] ✅ 从真实 value trajectory 生成 RECAP sidecar，并与 StarVLA 原实现逐数组对齐。
- [x] ✅ 原 OPD OpenVLA-OFT 7 卡 3 步回归通过。
- [x] ✅ RLinf 原生 OpenPI 2 卡 embodied CI 单步 e2e 通过。
- [x] ✅ 关闭 Cosmos/StarVLA 路由及模块学习率后的原生 OpenPI-CFG 非零学习率
  optimizer step 通过。
- [x] ✅ RLinf LIBERO → 在线 Cosmos → PI0.5 CFG → 环境 action 的 20 步闭环评测
  smoke 通过，4 次 Cosmos 查询均完成并正常释放子进程。

已验证命令：

```bash
.venv/bin/python toolkits/cosmos_recap/preflight.py
.venv/bin/python toolkits/cosmos_recap/audit_pi05_compatibility.py
CUDA_VISIBLE_DEVICES=0 .venv/bin/python \
  toolkits/cosmos_recap/smoke_pi05_runtime.py
.venv/bin/ruff check rlinf/data/cosmos_recap \
  rlinf/models/embodiment/openpi/__init__.py \
  toolkits/cosmos_recap tests/unit_tests/test_cosmos_recap.py
.venv/bin/python -m pytest -q tests/unit_tests/test_cosmos_recap.py
CUDA_VISIBLE_DEVICES=0 .venv/cosmos/bin/python \
  toolkits/cosmos_recap/smoke_cosmos_value.py
.venv/bin/python toolkits/cosmos_recap/smoke_cosmos_value_worker.py
.venv/bin/python toolkits/cosmos_recap/cache_cosmos_lerobot.py \
  --episode-index 0 --max-episodes 1 --max-frames-per-episode 0 --batch-size 4
.venv/bin/python toolkits/cosmos_recap/compute_recap_advantages.py \
  --suite libero_10 --task-id 8 --episode-id 445 --episode-id 450
.venv/bin/python toolkits/cosmos_recap/audit_recap_starvla_alignment.py
.venv/bin/python -m pytest -q \
  tests/unit_tests/test_cosmos_recap.py \
  tests/unit_tests/test_cosmos_value_adapter.py \
  tests/unit_tests/test_cosmos_recap_model.py \
  tests/unit_tests/test_cosmos_recap_online.py
```

### 10. RLinf 自有 Cosmos value adapter 与真实 GPU 推理

- [x] ✅ 在 `rlinf/data/cosmos_recap/cosmos_value.py` 实现依赖轻量、显式加载的
  `CosmosValueAdapter`；主 RLinf/OpenPI 环境不会导入 Cosmos 重依赖。
- [x] ✅ adapter 只接受本地 policy checkpoint、T5 embeddings、dataset
  statistics 和 VAE tokenizer，并强制 Hugging Face/Transformers/Datasets 离线。
- [x] ✅ 实现两路 RGB `uint8`、9 维 proprio、任务文本和 seed 的严格输入契约。
- [x] ✅ 实现 action、raw value、`[0, 1]` normalized value 和 future visual latent
  的提取及 shape/dtype/finite 校验。
- [x] ✅ 使用真实 LeRobot v3 `libero_10/episode-0/frame-0` 完成两次 GPU 推理。
- [x] ✅ 实际加载 `Cosmos-Policy-LIBERO-Predict2-2B.pt`，模型参数量为
  1956413440，峰值显存约 8.14 GB。
- [x] ✅ 输出 value 为 `0.0840808749`，action shape 为 `[16, 7]`，future visual
  latent shape 为 `[16, 2, 28, 28]`，所有输出均为有限值。
- [x] ✅ 同一 seed 连续两次的 value、raw value、action 和 latent 最大绝对差均为 0。
- [x] ✅ 保存运行报告：
  `reports/cosmos_recap_phase1_20260810/cosmos_value_runtime_smoke.json`。

相关代码：

- `rlinf/data/cosmos_recap/cosmos_value.py`
- `toolkits/cosmos_recap/smoke_cosmos_value.py`
- `tests/unit_tests/test_cosmos_value_adapter.py`

### 11. 独立 Cosmos value Worker 与跨版本运行边界

- [x] ✅ 在 `rlinf/workers/value/cosmos_value_worker.py` 实现显式启动的独立
  `CosmosValueWorker`；未注册到任何原有 Runner，默认配置不会启动它。
- [x] ✅ 明确验证 Ray 2.56.1 不允许 Python 3.11 cluster 直接承载 Python 3.10
  Actor；采用 `RLinf Ray Worker (3.11) → Unix socket → Cosmos subprocess
  (3.10)`，不修改 Ray 或 RLinf 原有行为。
- [x] ✅ 实现 batch 请求/响应契约、pickle protocol 4 长度前缀、本地私有 Unix
  socket、启动/请求超时和子进程异常 traceback 传播。
- [x] ✅ Cosmos 子进程继承 Ray 分配的 `CUDA_VISIBLE_DEVICES`；健康检查确认只看见
  GPU 0 上的一张 NVIDIA L20。
- [x] ✅ 实现优雅 shutdown、超时 terminate/kill 兜底、临时 socket/log 清理，以及
  Linux 父进程死亡联动，防止 Worker 异常退出后遗留占用显存的进程。
- [x] ✅ 在真实 LeRobot frame 上完成单机 Ray round trip，模型参数量
  1956413440，RPC 输出 value 为 `0.0840808749`，与 P0 单进程基线一致。
- [x] ✅ action batch shape 为 `[1, 16, 7]`，future visual latent batch shape 为
  `[1, 16, 2, 28, 28]`，所有输出为有限值；完成后无 Ray/Cosmos 残留进程。
- [x] ✅ 保存运行报告：
  `reports/cosmos_recap_phase1_20260810/cosmos_value_worker_smoke.json`。

相关代码：

- `rlinf/workers/value/cosmos_value_worker.py`
- `rlinf/data/cosmos_recap/cosmos_value_server.py`
- `rlinf/data/cosmos_recap/ipc.py`
- `toolkits/cosmos_recap/smoke_cosmos_value_worker.py`

### 12. RLinf 原生 Cosmos cache generator 与完整 episode

- [x] ✅ 实现 `toolkits/cosmos_recap/cache_cosmos_lerobot.py`，通过 RLinf
  Cluster/value Worker 读取当前 LeRobot v3 packed primary/wrist video 和状态。
- [x] ✅ 实现 `PackedLeRobotV3FrameReader` 和 episode-aligned state reader，不依赖
  StarVLA 的 dataloader 或旧 Cosmos HDF5 episode 序号。
- [x] ✅ cache 绑定 schema、dataset fingerprint、suite、episode/frame、任务文本、
  checkpoint/tokenizer、seed 和推理步数。
- [x] ✅ batch payload 先落盘并 flush，再提交 `completed` 标记；中断后最多安全
  重算未标记帧，不会接受半写数据。
- [x] ✅ 先生成 episode 0 的前 5 帧，关闭并重开 HDF5，校验 latent/value/raw
  value/seed/frame identity；相同目标重跑得到 pending=0 且不启动 Worker。
- [x] ✅ 从第 6 帧继续生成到 214/214；未覆盖前 5 帧，完成后从 partial 原子改名
  为 `episode-000000.cosmos-visual-value.hdf5`。
- [x] ✅ 完整 cache 大小 10799308 bytes，SHA-256 为
  `5162960d4da1738842a6e76af4f404ecf3a9acc8db0bfbc7cfd717e82d1baf73`；
  value 范围 `[0.0840808749, 1.0]`，raw→normalized 最大误差为 0。
- [x] ✅ 214 个确定性 seed 全部匹配，latent 为 float16 且全部有限；完整目标再次
  重跑仍不启动 Worker，且无 partial/Ray/Cosmos 残留。
- [x] ✅ 保存证据：
  `reports/cosmos_recap_phase1_20260810/cosmos_cache_minimal_first_run.json`、
  `cosmos_cache_minimal_resume_run.json`、`cosmos_cache_episode0_complete.json` 和
  `cosmos_cache_episode0_resume_complete.json`。

### 13. 真实 rollout cache、RECAP sidecar 与 StarVLA 数值对齐

- [x] ✅ 明确区分训练数据边界：LeRobot demonstrations 用于 Cosmos 专家训练；
  RECAP 成败标签只从 `datasets/LIBERO-Cosmos-Policy` 的真实 rollout 读取，未给
  demonstration 伪造成败标签。
- [x] ✅ 实现严格 rollout reader、JPEG 解码、fingerprint、success/failure/task
  过滤、确定性 split、可恢复 cache 和 schema validator。
- [x] ✅ 为 LIBERO-10 task 8 生成一对完整真实缓存：success episode 445 为
  341/341 帧，failure episode 450 为 351/351 帧，共 692 帧。
- [x] ✅ success value 范围为 `[0.03887245, 1.0]`；failure value 范围为
  `[0.0146932, 0.5667647]`；首次 5 帧生成后重跑 pending=0，随后成功续写至完整。
- [x] ✅ 实现 train-only isotonic calibration、failure threshold、N-step TD
  advantage、标签 sidecar、calibration provenance 和 cache SHA-256 绑定。
- [x] ✅ 对真实小样本运行 RECAP：2 个 episode、692 帧，return 范围
  `[-650, 0]`，threshold 为 `-0.01538461446762085`，isotonic model 含 81 个 block。
- [x] ✅ 动态加载 StarVLA 原始 `compute_cosmos_advantages.py`，逐数组比较 isotonic
  block、threshold、calibrated value、advantage、value_next、reward sum、有效
  reward 数和标签；所有浮点最大绝对误差为 0，标签完全一致。
- [x] ✅ 记录小样本 tie 行为：failure 中 184 帧恰好等于 threshold，StarVLA 使用
  `>=`，因此 failure 正样本为 281/351（80.057%），而不是名义 30%；这是原算法
  在两 episode calibration 上的确定性结果，不擅自改成 `>`。

证据：

- `reports/cosmos_recap_phase1_20260810/rollout_cache_task8_pair_complete.json`
- `reports/cosmos_recap_phase1_20260810/recap_task8_pair_manifest.json`
- `reports/cosmos_recap_phase1_20260810/recap_task8_pair_starvla_alignment.json`

### 14. PI0.5 Cosmos prefix、RECAP actor batch 与正式训练闭环

- [x] ✅ 实现 `CosmosReCapRolloutDataset`，严格校验 source/cache/sidecar identity、
  dataset fingerprint、schema、完整性、cache SHA-256，以及 cache/sidecar value
  逐元素一致性。
- [x] ✅ 使用真实 episode 445/450 构造 692 帧训练集；OpenPI transforms 后 state
  为 `[32]`、actions 为 `[10, 32]`、三路 prompt token 均为 `[200]`，Cosmos latent
  为 `[16, 2, 28, 28]`，value/advantage 与 sidecar 对齐。
- [x] ✅ 实现与 StarVLA 一致的 Cosmos future-visual/value projector：两帧 latent
  生成 32 个 visual token，value 生成 1 个 token；输入 latent/value detach，只训练
  projector。
- [x] ✅ Cosmos conditioning、图像 mask、dropout 和 `>=` CFG threshold compatibility
  均为显式 opt-in；RLinf 原默认配置和原 `>` 路由不变。
- [x] ✅ 训练与 CFG inference 的 conditional/unconditional 分支均接入相同 Cosmos
  prefix，并保留 RLinf 现有 guidance 公式。
- [x] ✅ StarVLA checkpoint 只允许新 projector keys 缺失；其他 missing、unexpected
  或 shape mismatch 均直接失败。
- [x] ✅ 实现显式启用的 StarVLA optimizer groups：action head 693422112 个参数使用
  `2.5e-5`，Cosmos projector 2553888 个参数使用 `5e-4`；不配置时完全委托 RLinf
  原 `build_optimizer()`。
- [x] ✅ 真实模型 direct smoke 完成 loss、backward、AdamW step 和 CFG action
  inference；loss `0.3732893`、grad norm `2.390575`，峰值显存约 11.95 GB。
- [x] ✅ 正式 `SFTRunner + FSDPCfgWorker + Hydra + Ray + FSDP` 完成真实 batch
  actor update；另分别覆盖 negative-unconditional 和 positive-conditional 路由。
- [x] ✅ 保存 `global_step_1` 后，从完整模型/optimizer/scheduler checkpoint 恢复并
  继续到 `global_step_2`；恢复步 loss `0.502`、grad norm `1.60`，进程正常退出。
- [x] ✅ 正式组合配置：
  `examples/offline_rl/config/cosmos_recap_cfg_openpi.yaml`。

证据：

- `reports/cosmos_recap_phase1_20260810/cosmos_recap_model_smoke.json`
- `reports/cosmos_recap_phase1_20260810/cosmos_recap_optimizer_smoke.json`
- `reports/cosmos_recap_phase1_20260810/cosmos_recap_runner_checkpoint_resume_smoke.json`

### 15. 统一 `.venv` 下的原 OPD 7 卡回归

- [x] ✅ 使用原 `libero_spatial_opd_openvlaoft_7gpu` 配置启动 RLinf 正式
  Embodied Runner；新增 Cosmos/PI0.5 参数均未启用。
- [x] ✅ Actor、rollout、LIBERO env 各 7 个 rank 均完成初始化；Actor base/LoRA
  checkpoint 和 OPD expert/teacher checkpoint 均成功加载。
- [x] ✅ 完成 3 次真实 LIBERO rollout、教师 replay/logprob、OPD advantage、
  backward、optimizer step，以及第 2/3 步 actor→rollout 权重同步。
- [x] ✅ 三步 `opd_reverse_kl` 分别为 `1.0807953`、`0.6992485`、
  `0.6076863`；policy loss 分别为 `-5.8495355`、`-3.9918745`、
  `-3.4723604`，所有训练指标均为有限值。
- [x] ✅ 运行使用 `.venv/bin/python`：Python 3.11.14、Torch 2.6.0+cu124、
  Transformers 4.53.2、Tokenizers 0.21.4、Ray 2.56.1；进程退出码为 0。
- [x] ✅ 运行结束后无 Ray 或 GPU compute process 残留。
- [x] ✅ OpenVLA-OFT 仍提示其推荐 Transformers 4.40.1/Tokenizers 0.19.1，
  但新的实际版本已通过 3 步 rollout 与训练回归；该提示记为兼容性告警，不是本次
  smoke 的功能失败。
- [x] ✅ 2 卡诊断运行在 OPD backward 触发 L20 OOM；按照原报告推荐的 7 卡配置、
  `enable_gradient_accumulation: false` 后通过，未为此修改 RLinf/OPD 代码。

证据：

- `reports/cosmos_recap_phase1_20260810/opd_venv_regression_smoke.json`
- `logs/20260810-23:39:48-libero_spatial_opd_openvlaoft_7gpu/tensorboard/`

### 16. RLinf 原生 OpenPI 与 OpenPI-CFG 回归

- [x] ✅ 按仓库 `test-install` 标准驱动器解析 OpenPI CI job、检查资产路径并预览
  原命令；CI 硬编码的 `/workspace/dataset/RLinf-Pi05-SFT` 本机未挂载，使用内容
  等价的本地原生 checkpoint `/private/data/models/RLinf-Pi05-LIBERO-SFT`，只覆盖
  Actor/rollout 的模型路径。
- [x] ✅ 运行 `libero_spatial_ppo_openpi05` 原 CI 配置，未设置
  `checkpoint_format`，实际走默认 `native` 分支；2 卡 Worker、16 条真实 LIBERO
  trajectory、GAE、Actor/Critic backward/step 和权重同步全部完成，退出码为 0。
- [x] ✅ 该 e2e 保留 CI 的 `torch.compile max-autotune`；首次 rollout 含编译约
  `523.72s`，Actor training 约 `3.00s`，总 step 约 `530.85s`。
- [x] ✅ 原生 OpenPI-CFG 正式 `SFTRunner + FSDPCfgWorker + Ray + FSDP` 单步通过：
  `checkpoint_format: native`、`cosmos_conditioning_enabled: false`、
  `starvla_routing_compat: false`、`include_cosmos: false`。
- [x] ✅ `action_head_lr` 和 `cosmos_prefix_projector_lr` 均为 `null`，因此委托
  RLinf 原 `build_optimizer()`；最终 loss `0.4505418`、grad norm `1.5432351`、
  learning rate `1e-5`，确认完成非零学习率 optimizer step。
- [x] ✅ 两次正式回归结束后无 Ray 或 GPU compute process 残留。

证据：

- `reports/cosmos_recap_phase1_20260810/native_openpi_cfg_regression_smoke.json`
- `logs/native_openpi_e2e_20260810/tensorboard/`
- `logs/cfg_rl/cosmos_recap_cfg_openpi-20260811-11:06:31/`

### 17. LIBERO-10 全量缓存清点与 7 卡分片试跑

- [x] ✅ 清点 `libero_10` 的 500 个 rollout、137752 帧；每个任务 50 个 episode，
  覆盖 task 0–9，成功/失败样本均存在。
- [x] ✅ 按源 episode 文件名做确定性 7 分片；各 shard 分别包含 71–72 个 episode、
  18957–20157 帧，分片之间不共享输出文件。
- [x] ✅ 7 个 RLinf Ray Worker 同时完成真实 Cosmos checkpoint 装载，GPU 0–6
  各绑定一个 Worker/Cosmos Python 3.10 子进程。
- [x] ✅ 每个 shard 独立生成 5 帧，共生成 35 帧；7 份 HDF5 partial cache 均通过
  schema、fingerprint、frame count、finite value/latent 校验，进程退出码均为 0。
- [x] ✅ 全量运行会识别并续写上述 partial，同时跳过此前已完成的 task 8
  ep 445/450；启动时总待生成量为 137025 帧。
- [x] ✅ 7 卡全量 cache 已完成：500/500 final、0 partial、137752/137752 帧、
  0 error result；本次续跑生成 137025 帧，实际占用 6944609229 bytes。
- [x] ✅ 最慢 shard wall time 为 11838.91 秒，7 卡 aggregate GPU time 为
  22.28 GPU-hours，生成吞吐为 11.57 frames/s（各卡约 1.70–1.72 frames/s）。
- [x] ✅ 全量 RECAP 已完成：10 个任务、500 份 sidecar、0 partial；失败帧正例率
  30.79%，376 个成功 episode 的 101439 帧全部为正标签。
- [x] ✅ `CosmosReCapRolloutDataset` 以 `verify_cache_sha256: true` 独立校验全部
  500 组 source/cache/sidecar，并成功读取首帧、中间帧和末帧训练样本。

证据：

- `reports/cosmos_recap_phase1_20260810/rollout_cache_7shard_pilot_shard_0.json`
  至 `rollout_cache_7shard_pilot_shard_6.json`
- `logs/cosmos_recap_shards/pilot_20260811/`
- `logs/cosmos_recap_shards/full_20260811/`
- `reports/cosmos_recap_phase1_20260810/rollout_cache_libero10_full_summary.json`
- `reports/cosmos_recap_phase1_20260810/recap_libero10_full_manifest.json`
- `reports/cosmos_recap_phase1_20260810/recap_libero10_full_summary.json`

### 18. RLinf 在线 Cosmos 策略评测闭环

- [x] ✅ 抽取可复用的 `CosmosValueSubprocessClient`；独立 value Worker 继续使用同一
  客户端，其公开请求/健康检查行为不变。
- [x] ✅ 实现 RLinf LIBERO `BHWC uint8` 观测到 Cosmos 双视角 RGB、9 维 proprio、
  task text 和确定性 seed 的严格转换，并抵消 OpenPI 既有水平翻转。
- [x] ✅ 实现响应 batch/shape/seed/finite/range 校验，把在线 future latent/value
  注入 PI0.5 CFG rollout batch。
- [x] ✅ PI0.5 每次预测 10 个 action、环境固定执行前 5 个；执行前统一转换为
  `float32`，不修改原 RLinf/OpenPI worker 的行为。
- [x] ✅ 新增专用 `CosmosReCapRolloutWorker`、评测 Runner 与 Hydra 入口；只有
  `rollout.online_cosmos.enabled: true` 的专用配置会启动 Cosmos。
- [x] ✅ baseline、Cosmos-only、RECAP-only、Cosmos+RECAP 四份评测配置已通过
  Hydra compose；现有 RLinf evaluation 仍启动原 `MultiStepRolloutWorker`。
- [x] ✅ 使用组合模型 `global_step_1` checkpoint 完成真实 LIBERO task 0/trial 0、
  20 control steps 闭环 smoke：4 query batch/4 sample，Cosmos 参数量
  1956413440，平均 1.087 秒/sample，value 范围 `[0.06485, 0.31399]`。
- [x] ✅ Cosmos Python 3.10 子进程、Ray 与 GPU 资源均正常关闭，无残留进程。
- [x] ✅ 使用组合模型 `global_step_2000` 完成真实 7 卡 batch=4 pilot：一个
  LIBERO Env Worker 管理 28 个环境，7 个 rollout rank 各接收 4 条观测；10 个
  control steps、14 个 query batch/56 个 Cosmos sample 全部完成，平均
  `0.740778` 秒/sample，7 个子进程均正常关闭。
- [x] ✅ 进一步完成 batch=8 容量 pilot：56 个环境路由到 7 个 rank，每个 rank
  batch=8；未发生 OOM，验证后把完整评测固化为 9 个 520-step 周期，即 56×9=504
  个 episode 槽位，覆盖 500 个固定 task/trial 并忽略 4 个耗尽槽位。

证据：

- `reports/cosmos_recap_phase1_20260810/cosmos_recap_online_eval_smoke.json`
- `reports/cosmos_recap_phase1_20260810/cosmos_recap_7gpu_eval_pilot.json`
- `reports/cosmos_recap_phase1_20260810/cosmos_recap_7gpu_batch8_eval_pilot.json`
- `logs/cosmos_recap_online_smoke_20260811_env0_rollout4/run.log`
- `tests/unit_tests/test_cosmos_recap_online.py`

### 19. 四组 2000-step 正式训练

- [x] ✅ Baseline、Cosmos-only、RECAP-only、Cosmos+RECAP 均使用正式
  `SFTRunner + FSDPCfgWorker + Ray + FSDP` 完成 2000 个 optimizer step，退出码
  均为 0，日志中无 traceback、OOM、NaN 或 Inf。
- [x] ✅ 四组均保存 `global_step_500/1000/1500/2000`；最终
  `full_weights.pt` 每份为 8531670996 bytes，并同时保留 optimizer/scheduler
  checkpoint。
- [x] ✅ 首轮 Baseline/RECAP-only 在第 2 步暴露 FSDP 参数 writeback shape 问题；
  根因是四组模型拓扑不一致。仅在两份专用消融配置中实例化不接收 Cosmos 输入且
  learning rate 为 0 的休眠 projector，使四组拓扑一致；没有修改 RLinf 默认配置，
  5-step 定位 smoke 和随后 2000-step 正式训练均通过。
- [x] ✅ Baseline 全程只走 unconditional 路由；RECAP-only 的 conditional/
  unconditional 路由随 sidecar label 生效；两者休眠 projector 不参与更新。

证据：

- `results/cosmos_recap_ablation_full_20260811/*/*/checkpoints/global_step_2000/`
- `logs/cfg_rl/ablation_full_20260811/`
- `logs/cfg_rl/ablation_full_20260811_run3/`

### 20. PI0.5 四组 LIBERO few-shot SFT

- [x] ✅ 只接入 `libero_spatial`、`libero_object`、`libero_goal` 和 `libero_10`；
  配置与 manifest 均显式排除 `libero_90`。
- [x] ✅ 四组分别暴露 `episodes_per_task` 参数；当前 seed 42 的 smoke/full 默认均为
  5，因此每组选择 50 个 episode、合计 200 个 episode 和 33223 帧。
- [x] ✅ 选择按 task 分层且可复现；40 个 task 均严格选择 5 个 episode，并基于被选
  帧生成一份联合 OpenPI normalization statistics。
- [x] ✅ 新增 LeRobot-v3 Parquet/视频 few-shot reader、专用 SFT Worker、Hydra 入口
  和配置；没有改变 RLinf 通用 SFT/OpenPI 数据加载行为。
- [x] ✅ 7 张 L20 均参与 2-step smoke，global batch 28、micro batch 1、
  `train_expert_only=true`；step 1/2 的 loss 分别为 0.452/0.454，grad norm 分别为
  1.14/1.07，全部为有限值，退出码为 0。
- [x] ✅ OpenPI 会直接调用共享 embedding 和 q/k/v projection，绕过嵌套 FSDP
  forward hook；专用配置使用 RLinf 已有的 FSDP1 `no_shard` 兼容路径，使 7 个 rank
  继续执行 all-reduce，同时保留模型原有的 bf16/fp32 混合稳定性参数。
- [x] ✅ step 2 checkpoint 保存通过：`full_weights.pt` 为 8526557589 bytes，并保存
  7 个 optimizer/scheduler DCP shard；Ray、GPU 和 NCCL shared-memory 均无残留。
- [x] ✅ K5 的 5000-step 全量 few-shot SFT 已于 2026-08-12 01:34 完成（历史产物，
  按 2026-08-14 新计划不再作为后续实验基线）；使用 7 卡、
  global batch 28、micro batch 1，日志中无 traceback、OOM、NCCL、NaN 或 Inf。
  `global_step_1000/2000/3000/4000/5000` 五份 checkpoint 均含 8.526 GB
  `full_weights.pt`、非空 metadata 和 7 个非空 DCP shard。
- [x] ✅ 已新增 K5/K10 共用的四套固定评测链路：显式排除 LIBERO-90，每个
  checkpoint 分别评测 `libero_spatial/object/goal/10` 的全部 500 个固定 trial，
  使用 7 个 rollout rank，并保留环境 Worker 在同一 suite 内热切换五份权重。
- [x] ✅ 评测链路支持目标级 `COMPLETED`/`FAILED` 标记和中断续跑，强制校验每项
  `num_trajectories == 500`，并生成逐项 JSON、suite CSV、20 项总表和五步四套
  `success_once` 矩阵；Python 语法、Ruff、shell 语法及空结果 20 项汇总 smoke 已通过。
- [x] ⏹️ K5 正式评测已按用户要求停止；已完成 `libero_spatial` 的 5/5 个目标和
  `libero_object` 的 4/5 个目标，共 9/20 项，每项均严格统计 500 个固定 trial。
  `libero_object/global_step_5000` 被中断并标记 `FAILED`，其余未启动目标保持 pending。
- [x] ⏹️ 已取消后续自动链：K5 剩余评测、K10 训练和 K10 评测均未继续启动；当前
  没有残留 Ray、训练、评测或 GPU 计算进程，已有 checkpoint、日志和结果均保留。
- [x] 🔎 已完成 0% 结果的只读诊断：指标聚合不是分母/重复计数问题；已完成的 9 项
  均为 `success_once=0.0`、`return=0.0`，且每项 `num_trajectories=500`。日志中每个
  唯一 `(task_id, trial_id)` 都记录为 `success=False`；自动 reset 产生的重复告警被
  去重，不影响 500 条有效 trial。
- [x] 🔎 已确认主要协议错误：K5 norm stats 的 OpenPI action 第 7 维范围为 `[0, 1]`
  （q01=0、q99=1），而 LIBERO Panda 环境需要 `[-1, +1]`。StarVLA 评测显式执行
  `g_libero = 2*g_openpi - 1`；RLinf 当前 `prepare_actions_for_libero` 对
  `model_type=openpi` 不做转换，直接把 `[0,1]` 送进环境。这会使夹爪命令失配，足以
  造成所有任务均无法完成；尚未修改通用 RLinf 行为，也尚未在修正后重跑验证。
- [x] ✅ 已在不改变默认 RLinf 行为的前提下增加显式 `pi05_openpi` adapter；仅
  `evaluations/libero/pi05_fewshot_eval/common.yaml` 启用。单元测试覆盖
  `0/.5/1 → -1/0/1`、越界裁剪和默认路径不变，5/5 通过。
- [x] ✅ 已完成 7-env/1-chunk smoke：五个 checkpoint 均严格加载并完成评测，结果和
  resolved config 保存在 `results/pi05_libero_four_suite_fewshot_eval/`
  `seed42_k5_5000_gripperfix_smoke/libero_spatial/`。
- [x] ⏹️ K5 正式四 suite 评测已按新计划放弃；不再启动剩余 20 项，也不再将其
  结果作为后续结论。历史中断目录仍保留在
  `results/pi05_libero_four_suite_fewshot_eval/` 供追溯。

证据：

- `datasets/derived/pi05_libero_four_suite_fewshot/seed42_k5/manifest.json`
- `reports/cosmos_recap_phase1_20260810/pi05_libero_four_suite_fewshot_smoke.json`
- `logs/pi05_libero_four_suite_fewshot/smoke_7gpu_2step_retry6.log`
- `results/pi05_libero_four_suite_fewshot_smoke/seed42_k5_7gpu_2step_retry6/checkpoints/global_step_2/`
- `tests/unit_tests/test_libero_fewshot.py`
- `evaluations/eval_pi05_fewshot_sweep.py`
- `evaluations/run_pi05_libero_fewshot_eval.sh`
- `evaluations/summarize_pi05_fewshot_eval.py`
- `examples/offline_rl/config/cosmos_recap_*_from6000_openpi.yaml`
- `evaluations/libero/libero_10_*_from6000_cfg_pi05_eval.yaml`
- `examples/sft/run_pi05_libero_four_suite_fewshot.sh`
- `examples/sft/run_pi05_libero_k5_eval_k10_chain.sh`
- `results/pi05_libero_four_suite_fewshot_eval/seed42_k5_5000/`
- `rlinf/envs/action_utils.py`（当前 OpenPI-LIBERO action 未做夹爪坐标转换）
- `starVLA_pi05/examples/simBenchmarks/LIBERO/eval_files/openpi/pi_libero_common.py`
  （参考实现的 `convert_openpi_gripper_to_libero`）

## 二、已有基础实现，但仍需运行测试

### 1. RLinf 原有 OpenPI 和 OPD 回归

- [x] ✅ 新增 PI0.5 loader 的默认值是 `checkpoint_format: native`；已运行 RLinf
  原生 OpenPI embodied e2e，并完成 rollout、Actor/Critic step 与权重同步。
- [x] ✅ 已使用复制并替换依赖后的 `.venv` 重跑 OPD 7 卡、3 步最小训练 smoke。
- [x] ✅ 已验证更新后的 Transformers/OpenPI 依赖未破坏原 OpenVLA-OFT
  rollout、OPD teacher replay 和 actor update 路径。
- [x] ✅ 现有 OPD Actor 与 expert/teacher checkpoint 均成功加载，rollout 正常，
  连续 3 个 actor update 完成；历史 OPD 训练 checkpoint 的 resume 测试按新计划不再执行。
- [x] ✅ 已验证原生 OpenPI-CFG loader、默认路由与原优化器路径；关闭所有 Cosmos/
  StarVLA opt-in 后完成非零学习率 optimizer step。

验收标准：原 RLinf/OPD 配置无需增加 Cosmos 参数即可保持原行为，关键指标和 tensor shape 不发生非预期变化。

### 2. PI0.5 FSDP 训练与环境 rollout

- [x] ✅ 已验证单卡 RLinf FSDP actor 初始化。
- [x] ✅ 已验证 Ray worker 内通过 Hydra 配置加载 StarVLA PI0.5。
- [x] ✅ 已完成真实 batch 的 loss、backward、optimizer step 和 checkpoint save/resume。
- [x] ✅ 专用在线评测路径在送入环境前显式把 action prefix 规范为 `float32`；
  20 control steps 的真实 LIBERO 环境接口已接受并完成执行。

### 3. 缓存 schema

- [x] ✅ HDF5 schema、seed、action chunk、两阶段 batch commit 和 validator 已有
  unit test，并已写入真实 Cosmos 输出。
- [x] ✅ 已验证 partial cache 关闭/重开、续写、重复执行幂等和 final 原子改名。
- [x] ✅ 已完成一个 214 帧真实 episode 的逐帧双视频读取、缓存写入和完整校验。
- [x] ✅ CLI 的确定性 shard 选择已在 7 个并行 Worker/GPU 上完成真实 Cosmos
  前缀生成验证，7 个 shard 的设备映射、输出隔离和 manifest 均通过。
- [x] ✅ 已补齐损坏 cache 的生产 CLI 拒绝/隔离路径：默认模式 fail-fast；显式
  `--continue-on-error` 时将 final/partial cache 移入 `_quarantine/`，并在 manifest
  中记录 `status=passed_with_isolations`、错误阶段和隔离路径。

### 4. RECAP 数学与真实数据

- [x] ✅ 已使用真实 success/failure Cosmos value trajectory 计算 advantage 和标签。
- [x] ✅ calibration 只读取确定性 train split；sidecar/manifest 保存 split 与拟合 provenance。
- [x] ✅ 已对全部 10 个 LIBERO-10 任务验证 failure threshold、正负样本比例和
  advantage 分布；每个任务 threshold 均来自 train-split failure frames。
- [x] ✅ 全局 continuous advantage 范围为 `[-0.3994443, 0.3671926]`，均值
  `0.0007464`、标准差 `0.0379814`；各任务失败帧正例率为 29.93%–31.99%。
- [x] ✅ 已与 StarVLA 原实现的同一真实小样本逐数组数值对齐，最大误差为 0。

### 5. Cosmos 环境边界

- [x] ✅ 已加载 `Cosmos-Policy-LIBERO-Predict2-2B.pt` 并完成真实前向。
- [x] ✅ 已验证本地 T5 embeddings、dataset statistics 和 VAE tokenizer 路径重定向。
- [x] ✅ 已补齐 Cosmos 配置扫描实际需要的 `lerobot==0.4.4` 和
  `datasets==4.8.5`，且 `LeRobotDataset` 可导入。
- [x] ✅ 已验证主环境 Python 3.11 与 Cosmos Python 3.10 不能作为同一 Ray
  cluster 的不同 Actor；已通过常驻子进程 IPC 隔离该版本边界。
- [ ] 🟡 Cosmos 环境的手工安装步骤尚未固化到 `requirements/install.sh`。
- [x] ✅ 主 `.venv` 中探测期误装的 `cosmos-policy` 已移除；Cosmos 环境中
  直接 Ray Actor 探测所装的 `ray` 也已移除，运行时只保留必要的 IPC 边界。
- [ ] 🟡 `decord` 的 wheel 内部仍携带旧 CPython tag，`uv pip check` 会报告平台元数据不匹配；实际 import 已通过。最小闭环优先使用 PyAV，后续可从源码构建 decord 以消除告警。

## 三、尚未实现

### 1. Cosmos value worker 的训练 Runner 集成与联合调度

- [ ] ❌ 尚未把已验证的独立 value Worker 接入训练 Runner 生命周期。
- [ ] ❌ 尚未实现 Worker RPC 的失败重试、幂等 request-id 和 Worker 自动重建。
- [x] ⏸ 在线评测已配置 Cosmos/PI0.5 rollout 与 env 的独立 GPU placement；训练仍
  消费已验证的离线 cache，不需要在训练 step 内争用 Cosmos GPU。
- [x] ✅ 专用在线评测 Hydra experiment 已验证多组件启动和正常关闭；训练 Runner
  内动态 value Worker 的 Hydra 配置仍未添加。
- [ ] ❌ 尚未验证 Worker 崩溃后的 Runner 失败恢复。

### 2. RLinf 原生 Cosmos cache generator 的规模化验证

- [x] ✅ 已实际并行运行 7 个 shard，并保存独立 manifest 和聚合报告。
- [x] ✅ 已完成 500 个 episode、10 个任务、137752 帧的 LIBERO-10 cache；
  500/500 final、0 partial、0 error result。
- [x] ✅ 已补齐并通过坏视频、坏 episode 的 continue-on-error 隔离测试：源 episode
  预扫描逐文件跳过并记录，PyAV 解码失败会丢弃 reader container，当前 episode 的
  partial cache 会进入 `_quarantine/`，其他 episode 可继续处理。
- [x] ✅ 已形成全量容量、吞吐和 GPU 时间报告：6.5 GiB、11.57 frames/s、
  22.28 aggregate GPU-hours。

### 3. RECAP 到 RLinf 训练链路的接入

- [x] ⏸ 当前 StarVLA RECAP 语义是离线 sidecar + CFG prompt routing，不需要把
  boolean advantage 注册成 RLinf 的 GAE/GRPO advantage；保持现有 registry 不变。
- [x] ✅ 已实现从完整 Cosmos rollout cache 读取 value trajectory 并生成带 provenance
  的训练 sidecar/label，且与 StarVLA 原实现数值一致。
- [x] ✅ 已将 advantage、positive/failure label 接入 actor batch；不修改 RLinf replay
  buffer，因为当前迁移使用 RLinf 原有 offline CFG/SFT Runner。
- [x] ✅ 已实现 RECAP prompt routing、positive-only conditional 语义、CFG loss 指标
  和现有 `CfgMixtureDataset` 数据集权重行为。
- [x] ✅ 已实现 Runner 中“读取已生成 Cosmos value/latent + RECAP sidecar → actor
  update”闭环；同一 Runner 在线生成 Cosmos 输出仍列在第 1 节。
- [x] ✅ 每次启动/恢复都会重新校验 cache fingerprint、split、sidecar provenance、
  cache SHA-256 和逐帧 value 一致性，checkpoint save/resume 已通过。

### 4. Hydra 配置与可运行入口

- [x] ✅ 已在专用组合配置中完整覆盖 StarVLA PI0.5 loader/model 参数；原 PI0.5
  model YAML 未改默认值。
- [x] ✅ 在线评测配置已包含 Cosmos 路径、解释器、seed、推理步数、超时和
  env/rollout placement；训练 Runner 的独立 value Worker 配置仍未添加。
- [x] ✅ 已添加 Cosmos+RECAP Hydra 配置，并复用 RLinf 正式 `train_cfg.py` 入口完成
  Ray/FSDP 训练与恢复。
- [x] ✅ 已提供 baseline、Cosmos-only、RECAP-only 和 Cosmos+RECAP 四组可复现
  配置；四组固定使用同一份 rollout train split，只切换 Cosmos prefix 与 RECAP
  prompt routing 两个组件，避免数据来源变化混入消融结果。
- [x] ✅ 四组配置均通过 Hydra compose/`validate_cfg`，并各自使用正式
  `SFTRunner + FSDPCfgWorker + Ray + FSDP` 完成真实 checkpoint、真实 cache/
  sidecar 的非零学习率单步 smoke；四组 loss/grad norm 均为有限值，路由计数与
  预期一致，退出后无 Ray/GPU 残留。
- [x] ✅ 组合配置内已提供单机启动命令；多机和多组件在线 placement 命令待补。

### 5. 评测与实验闭环

- [x] ✅ K5 few-shot 的五个 `global_step_{1000,2000,3000,4000,5000}` checkpoint
  已逐一验证：`full_weights.pt` 与 7 个 DCP shard 均完整。
- [x] ✅ 已加入仅对 PI05 few-shot 评测生效的 `pi05_openpi` gripper adapter；
  `[0,1]` 输出在进入 LIBERO 前映射为 `[-1,1]`，不改变 RLinf 默认动作路径。
- [x] ✅ adapter 单元测试 5/5 通过，7-env 真实 LIBERO smoke 通过。
- [x] ⏹️ K5 的原四-suite 全量评测和 `global_step_5000` 优先评测均已放弃；历史
  中断目录和部分日志仅作追溯，不产生有效 success-rate 结论。
- [ ] 🟡 新四组实验尚未启动：统一以
  `model/Pi05_few_shot_libero/global_step_6000` 作为初始 baseline checkpoint，
  运行 Baseline、Cosmos-only、RECAP-only、Cosmos+RECAP。
- [ ] 🟡 新四组模型尚未完成同一评测协议下的 success-rate 测试和汇总。
- [x] ✅ 本轮不要求与 StarVLA 的结论完全一致；只保留相同任务定义和可复现 seed
  作为 RLinf 内部四组比较约束。
- [ ] 🟡 新四组训练/评测完成后，仍需生成统一的 checkpoint、success-rate、
  资源消耗和隔离异常汇总报告。
- [x] ✅ 已产出全量 cache 容量/吞吐/GPU 时间与四组单步训练指标报告。
- [x] ✅ Cosmos+RECAP 已完成 1 条 trajectory/20 steps 的在线功能 smoke，并产出
  Cosmos 加载、显存、query latency、value 分布和 shutdown 报告；该 smoke 不计作
  完整 success-rate 评测。

### 6. 安装、Docker、CI 与文档

- [ ] ❌ 当前 Cosmos 环境是本地手工构建，尚未写入 RLinf `requirements/install.sh`。
- [ ] ❌ 尚未添加固定 Cosmos fork commit 和依赖版本的可重复安装脚本。
- [ ] ❌ 尚未添加 Docker build stage。
- [ ] ❌ 尚未添加 embodied e2e CI 配置。
- [ ] ❌ 尚未编写中英文使用文档和示例页面。
- [x] ✅ 已运行相关 Cosmos RECAP 子集回归：`test_cosmos_recap.py` 18/18、
  `test_cosmos_recap_online.py` 13/13；RLinf 全量回归仍未运行。

### 7. 2026-08-14 计划调整

- [x] ✅ 清理 K5 评测和历史 OPD resume 测试的过期待办；K5 结果不再进入后续实验结论。
- [x] ✅ 确认共同初始权重为
  `model/Pi05_few_shot_libero/global_step_6000`，其 native checkpoint、norm stats
  和 `full_weights.pt` 均已存在。
- [x] ✅ 已添加四组 from-6000 实验配置：Baseline 作为零步评测对照，Cosmos-only、
  RECAP-only、Cosmos+RECAP 默认各训练 2000 个 additional steps。
- [x] ✅ 已保存顺序启动器
  `toolkits/cosmos_recap/run_from6000_ablation.sh`；已修正为 Baseline 只做
  `global_step_6000` 原始 checkpoint 评测，不再训练，正式只训练后三组。
- [x] ✅ 已于 2026-08-14 16:32 启动三组正式训练链；当前为 Cosmos-only，完成后
  自动进入 RECAP-only 和 Cosmos+RECAP。
- [x] ✅ 首次 Cosmos-only 重试在 step 1 触发容器 64MB `/dev/shm` 的 DataLoader
  共享文件限制；四个 from-6000 配置已固定 `data.num_workers=0`，随后重启的
  Cosmos-only 已通过前 6 个 step，正在继续正式训练。
- [x] ✅ 用户确认 Baseline 已经完成过一轮评测；该轮使用的 seed 与本轮多 seed
  协议不同，因此不能直接复用为本轮四组对照结果。Baseline 不重新训练，仍使用
  原始 `global_step_6000`，但需在本轮 `196 197 198 199 200` 五个 seed 下补做
  与其余三组完全相同 task/trial 协议的评测。
- [x] ✅ 多 seed 评测口径已补回：采用 StarVLA 已使用的 `196 197 198 199 200`，
  四个 arm 使用相同 seed/task/trial；已保存
  `toolkits/cosmos_recap/eval_from6000_multiseed.sh`，Baseline 仅补做这些 seed 的
  对照评测，不进行任何训练。
- [x] ✅ 已添加对应四组 LIBERO-10 评测配置；评测默认加载 global_step_6000，后续可
  通过 `RLINF_*_FROM6000_CKPT` 指向各组训练后的 checkpoint。
- [x] ✅ 隔离机制的生产 CLI smoke 已通过：坏 episode 可跳过并写入
  `passed_with_isolations` manifest，损坏 cache 会移动到 `_quarantine/` 且不覆盖
  已有文件；7 卡 `global_step_6000` baseline 的 1-step FSDP smoke 也已通过
  （清理残留 NCCL 临时文件后，使用 `NCCL_SHM_DISABLE=1`，loss=0.528）。

## 四、下一步执行顺序

### P0：先证明 Cosmos 在 RLinf 内能真实推理

- [x] ✅ 实现最小 Cosmos adapter，只负责本地 checkpoint 加载和单帧 value 推理。
- [x] ✅ 新增 `smoke_cosmos_value.py`。
- [x] ✅ 使用一个真实 LeRobot frame 运行推理并保存 JSON 报告。
- [x] ✅ 校验 value 有限、范围正确、seed 可复现，并校验 latent shape。

P0 已于 2026-08-10 完成；“单进程 Cosmos 推理”已从 ❌ 改为 ✅。

### P1：接入 RLinf worker 和配置

- [x] ✅ 将 adapter 封装为独立 value worker。
- [x] ✅ 定义 batch 请求/响应 contract 和显式 OmegaConf 配置结构。
- [x] ✅ 在单机 Ray cluster 上完成一次真实 checkpoint/真实帧 worker round trip。
- [x] ✅ 验证新增 Worker 未注册到原有 actor/rollout/Runner 默认路径。
- [x] ✅ 已添加可由正式 actor 训练 Runner 消费的 Cosmos+RECAP Hydra experiment
  YAML；在线 Cosmos Worker 与 actor 联合 placement 配置仍待后续。

### P2：生成最小真实缓存

- [x] ✅ 先生成 1 个 episode 的前 5 帧缓存。
- [x] ✅ 验证写入、关闭、重开、resume、幂等和 schema validator。
- [x] ✅ 扩展并完成一个 214 帧完整 episode。
- [x] ✅ 已用 7 个 shard/7 张 GPU 同时生成真实前缀，并验证设备映射、partial
  cache、manifest 和无残留退出。

### P3：连接 RECAP

- [x] ✅ 从真实缓存生成 value trajectory、calibration、advantage 和 label sidecar。
- [x] ✅ 与 StarVLA 同一真实小样本做逐数组数值对齐，最大误差为 0。
- [x] ✅ 接入 actor batch，并在 direct model 和正式 Ray/FSDP Runner 中完成 optimizer step。
- [x] ✅ 完成完整模型、optimizer、scheduler 的 save/resume smoke。

### P4：回归与工程化

- [x] ✅ P4.1 重跑原 RLinf OpenPI/CFG 与 OPD 最小实验，确认原功能不受影响。
  - [x] OPD OpenVLA-OFT 7 卡、3 步最小实验已通过。
  - [x] RLinf 原生 OpenPI embodied e2e 已通过。
  - [x] RLinf 原生 OpenPI-CFG 非零学习率 optimizer step 已通过。
- [x] ✅ P4.2 生成 LIBERO-10 全任务训练 cache/RECAP sidecar，并输出覆盖率与分布报告。
  - [x] 完成 500 episode/137752 帧清点和确定性 7 分片计划。
  - [x] 完成 7 卡真实 Cosmos 多分片前缀试跑。
  - [x] 完成 7 卡全量 cache、全量 RECAP sidecar、分布报告和训练消费者独立校验。
- [ ] P4.3 以 `model/Pi05_few_shot_libero/global_step_6000` 为共同初始权重，
  完成 Baseline 零步评测，以及 Cosmos-only、RECAP-only、Cosmos+RECAP 三组训练和评测。
  - [x] 旧四组组件受控配置、Hydra/Ray/FSDP 单步 smoke 和 2000-step 历史 checkpoint
    已保存，但它们不是本轮 `global_step_6000` 基线实验结果。
  - [x] Cosmos/RECAP 在线 20-step 功能 smoke 已通过；不计作本轮 success-rate。
  - [x] 新四组 baseline-start 配置已确认，7 卡 1-step baseline smoke 已通过；
    正式训练顺序为 Cosmos-only → RECAP-only → Cosmos+RECAP；Baseline 直接评测
    原始 `global_step_6000`。
  - [ ] 同 seed、同 task/trial 的四组 LIBERO success-rate 评测待执行。
- [ ] P4.4 添加安装脚本、Docker、CI 和中英文文档。

## 五、必须长期保持的约束

- 不修改或改变 RLinf 原有配置的默认行为；所有新功能必须显式启用。
- OpenPI/OPD 主环境与 Cosmos 环境保持隔离，不尝试强行合并冲突依赖。
- Cosmos cache 必须绑定数据集 fingerprint、episode index 和 frame index。
- 当前 LeRobot 与旧 Cosmos HDF5 trajectory 不允许按 episode 序号对齐。
- task 映射必须基于规范化文本并在不唯一或缺失时直接报错。
- validation/test episode 不得参与 isotonic calibration 或 threshold 拟合。
- 任何真实训练前必须先通过单帧、单 episode、单 worker 和单 optimizer-step 四级 smoke。
