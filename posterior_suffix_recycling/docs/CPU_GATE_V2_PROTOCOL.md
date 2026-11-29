# CPU gate v2 协议

- T1 以均匀 context 查询计费，reward 是计划执行前缀经 clip 后相对解析目标的负 MSE，最优 reward 为 0。T2 使用 pinned FPO GridWorld `two_walls`，采用官方 transition 与终止逻辑。实际 primitive steps 计费，`gamma=.99`，GAE `lambda=.95`。到达目标或 100 步结束即重新开始 episode。
- 主设置 H4/K2/L4，strict Gaussian `sigma=.05`。actor 与 critic 均为两层宽 64 的 MLP。T1 原始示教训练/验证划分 4096/1024。flow 家族重用同一 BC 权重。DPPO 用相同数据和 1,000 updates 的 diffusion BC。T2 从种子初始化。初始化采样分布按方法各自评估。
- Adam 每次最多 128 个 rollout 决策，minibatch 64，2 epochs，critic LR .001，梯度范数上限 1。DPPO 保留 denoising transition 展开。FPO 每个样本取 50 个 CFM 噪声时间对，adapter microbatch 1024。线程、种子和各 baseline 的差异见冻结配置与 [基线审计](CPU_GATE_V2_BASELINES.md)。
- 开发种子 32001–32005，8192 交互，候选 LR 为 .0001/.0003/.001。核心及入围 E/F/G 用 constant 与 linear。原始 .15 和 full joint 为次要固定 LR 对照。
- Protocol A 保留各论文适配的 sampler、clipping 和 schedule。严格族按各自开发 AUC 选 schedule。Protocol B 的主要对照共用 linear schedule，按等额 LR 搜索名额选各方法 LR。G 的 B 臂与 raw terminal 采用完全相同的 LR 与 schedule，使最后一层评分成为唯一变化。A 中 FPO 按官方定义让 actor 与 critic 共用衰减 LR，专门在 A 的 linear 设置中用等额名额选初始 LR。FPO 在 B 中保留 sampler 与共同固定 critic LR。严格族内部对照用于估计器归因。
- 依据机制实验划定 E、F 的学习矩阵。E 以 guide 构建缩短 50% 并保留 80% 方差收益为工程筛选参考，优先选两种。EF 和 GF 的学习入口有各自先验门槛。组合必须相对最佳单组件改善至少 1%，5 个配对种子至少 4 个方向一致，且训练成本不超过其 1.5 倍。
- 最终每项任务以开发 AUC 选择一位 PSR champion，总计最多两种。确认前落盘 source/protocol SHA、任务方法设置、交互和时间预算、独立评估池。正式种子 92001–92010；每种设置从初始 checkpoint 重训 32768 交互。T1 使用 1024 contexts，T2 常规 64、末尾 128 episodes。冻结后不回看 held-out 选择超参。
- 固定时间用独立 4096 交互吞吐探针，取两倍 FPO 训练秒数向上取整，至少两秒，按任务冻结。计入环境采样、策略推理、posterior、校准、guide、密度、反向和 Adam，评估与端到端时间分列。linear 按 elapsed training seconds 衰减。到点后的首个完整 update 停止，记录超时。固定时间 AUC 在观测值夹住截止点时做线性插值，末尾性能使用实际结束时的 checkpoint。
- T1 主指标为归一化 Regret-AUC，T2 为归一化 discounted Return-AUC。配对单位为训练种子。配对 t 区间与配对 $d_z$ 按方法及任务输出。主对照的 p 值在同一任务、协议和预算组内进行 Holm 校正。T1 最强论文对照门槛为 10% 相对改善。T2 非劣界为 0.5 Return-AUC 和 5 个百分点 success。
- 运行时存放 Git HEAD、source/配置 SHA、BC 与环境散列、独立 RNG、曲线及实际计时。完整运行和恢复都校验指纹。固定交互可逐 update 边界恢复，固定时间恢复以已累计训练秒数继续。不同操作系统和依赖版本会产生新的运行身份。

完整冻结清单见 [protocol lock](../results/cpu_gate_v2/protocol_lock.json)。运行入口与表格见 [README](../README.md) 和 [RESULTS](../reports/cpu_gate_v2/RESULTS.md)。

固定交互运行使用最多三个并发 CPU worker，每个 worker 一条训练线程。前期部分开发结果来自单 worker，计算优势判断以独占单 worker 的吞吐探针和正式等时间结果为准。
