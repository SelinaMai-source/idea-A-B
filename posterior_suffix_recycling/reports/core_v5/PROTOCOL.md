# Core v5 实验协议

## 数据、策略与重置

主入口是官方 LIBERO-Goal 的 `put_the_bowl_on_the_stove`、`put_the_bowl_on_the_plate`、`put_the_bowl_on_top_of_the_cabinet` 子集。每任务 50 条完整专家示教，固定 seed 按整条轨迹划分 40 条训练和 10 条验证。只以训练集拟合观测均值和方差。输入为官方格式的 15 维末端位姿、夹爪状态与关节角，拼接任务 one-hot。一个共享 80 hidden GRU 预测 7 维动作。没有图像、物体位置标签或额外示教，不代表完整 LIBERO benchmark。训练窗口长度 16，batch 48，Adam 步长 0.001，学习率调度恒定。LIBERO 沿用 OSC_POSE 与官方的五步 reset settling，最多执行 280 次策略动作，以模拟器完整任务成功为准。

官方 init bank 每任务 50 份 state。开发 checkpoint、selector probe 和隔离的最终评价使用互斥索引。数据验证保留集仅供 BC 损失。选择器接口只接收 probe bank。所有方法的计时训练结束后才统一读取最终评估组。实际校验覆盖完整示教 ID 互斥、官方 reset 原始状态哈希互斥、示教首帧原始状态与银行的精确哈希无重合、观测维度和重复 reset 的逐帧结果。精确哈希不检验近似的几何相似性。

默认训练 seed 510311，轨迹切分 seed 620311。开发起点来自第一项通过门槛的均匀训练 checkpoint。要求验证 MSE 低于 0 步且开发池任务均值在 [0.10, 0.90]。所有方法从同一完整 checkpoint 启动。模型、Adam、scheduler、Python/NumPy/Torch/CUDA RNG、额外的训练数据流、已发生的任务及窗口索引、更新步数、数据指纹都保存。Robomimic Can/Square lowdim 仅用于替代管线验证，不能用于 LIBERO 的推论。

## 对照、探测与成本

- `uniform` 全训练示教均匀采样任务。`quality_uniform` 同样均匀采样任务，但每任务只保留动作差分平方均值最低的 75% 训练示教，按 demo ID 打破平局。`local_progress` 使用自己上一段真实主训练前后每组验证 MSE 相对进步，在进步最大组与均匀之间各分配一半。
- Aioli-success 和 DataMIL-group-meta 适配的映射及数值检查见单独报告。两者请求各自所需的 clone、评估和评分。自适应选择器用这两个建议、均匀和最多两个固定替代混合。每轮重新估计。机制诊断固定三个纯组、三个 50/50 和全均匀共七臂。各候选从同一训练状态执行 100 次同配置更新，且同一轮共用任务内 reset IDs。
- Aioli 用每任务两个校准 reset。选择器候选第一批用另一组每任务两个 reset。预算允许时对尚能改变决策的候选追加每任务 2、4 个。配对区间宽度或结果平局无法支持胜过均匀至少 5 个百分点且与其他保留候选可分辨时，回退均匀。七臂机制审计只用第一批独立 reset，每任务两个。
- 固定总算法时间比较给每方法 180 秒。统一为主更新、clone 恢复和更新、probe（含 reset）、评分、checkpoint 切换计时。付费方法按 profile 预留末段主更新时间，探测用完配额时回退均匀。主更新中断时只接受截止前已完成整块训练和快照的模型。简单方法连续训练，按自身所需的验证付费，不请求其他方法的探针。机制诊断是单独预算。首轮 CPU 180 秒超时，记录到 60/66 个回合，归档原次尝试。读取任何完整七臂排序前，把相同机制诊断的独立上限调到 300 秒，其他参数及每方法 180 秒未改。CUDA 会话默认最多 14,400 秒。公开最终评价不计入算法预算，单独报告耗时并进入端到端时间。

## 指标、确认门槛与停止条件

主要指标为固定总算法时间的任务均值成功率，以及用已采样模型可用时间构造的 step-function success-time AUC。代码记录 1/4、1/2、3/4 和预算结束时附近已可用的模型。AUC 从实际生效时间积算，稀疏抽样使它近似连续训练轨迹。次要指标含任务成功、最差任务、相对开发 checkpoint 的遗忘幅度、clone、probe、评估时间、实际更新数。最终公开比较双方使用相同的评估 reset IDs。单个开发 seed 不足以推断算法稳定性。

阶段 D 仍待 H1、H2、H3 都有支持后才锁定。设计前须在整个仓库和历史记录核对新训练 seeds，保留新训练重复及独立评估池。主要对照用配对训练 seeds，家庭假设用 Holm 控制多重比较。单个比较若 seed 差值标准差为 0.10，检测 +0.05 的双边 5% 水平、80% power 正态近似需要 32 个训练配对。若按五个对照的最保守 0.01 阈值，约 47 个配对。这是样本量敏感性计算，当前没有足够重复估计标准差，也未锁定确认 seed。更多同 clone 的回合可降低环境噪声，仍需独立训练重复。

若强简单或适配基线已解决问题、排序差无法跨 seed 重现、纠正后成功未增加、成本抵消收益、只有开发 seed 的效果，或已有工作覆盖剩余研究差异，则停止晋级。起点不可学习或小样本无法分辨时记录 `BUDGET_UNDERPOWERED` / `INCONCLUSIVE`。H1、H2、H3 分开判定。

## 运行入口

```bash
uv sync --locked
uv pip install --python .venv/bin/python --target cache/core_v5/dependencies --no-deps -r configs/core_v5/libero_requirements.txt
bash scripts/run_core_v5_cpu.sh prepare
bash scripts/run_core_v5_cpu.sh attribution
bash scripts/run_core_v5_cpu.sh cpu
bash scripts/run_core_v5_cpu.sh verify
bash scripts/run_core_v5_cpu.sh cpu-mechanism
bash scripts/run_core_v5_single_gpu.sh --profile-only
# 从同一个有界 CUDA 会话重新 profile、训练开发起点、运行机制诊断及六方法等时试验
bash scripts/run_core_v5_single_gpu.sh
```

本机 `uv` 可用 `.bootstrap/bin/uv`。数据来自官方作者镜像的固定 revision，校验和与 LFS 元数据一致。资产用固定官方代码归档。模拟器禁用渲染，本机 Mac 设 `MUJOCO_GL=disable`，Linux 默认 EGL。源码和依赖指纹记录于各真实运行产物。 [协议配置](../../configs/core_v5/protocol.json) · [数据 SHA-256](../../configs/core_v5/libero_data_sha256.json) · [实测资源](../../results/core_v5/RESOURCE_PROFILE.json)

安装诊断先发现 `ControlEnv` 只从官方 `env_wrapper` 模块可导入，随后检测到早期草案索引超出官方 50 个 init state。这两次启动在策略拟合前终止。按官方模块与固定 50 项银行修复后执行。依赖以 `--no-deps` 独立安装三项，保留项目 `uv.lock` 中原始 NumPy、Torch 和模拟器版本。
