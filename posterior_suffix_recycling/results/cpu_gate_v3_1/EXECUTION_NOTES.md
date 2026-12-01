# 执行和复核记录

项目从 v3 已审查提交 f9f59bcff69b42a86cb2a749b47135ad9d4a0863 起步。先 fetch 了 origin/11.28_v0，左右差异 0/0。原 v2 和 v3 目录及代码保留。

第一次吞吐探针的三个 T1 worker 可能共享同一临时 BC 文件，其中一个产生 FileNotFoundError。原探针原始结果与错误保留在 `profile_attempts/initial`。按 BC 指纹锁定共享文件后，在开发和确认前重跑整个探针。实际墙钟含两次探针。

6 个解析冻结批各产生 6 种 raw 和 6 种执行 KL 匹配更新。Fisher 析因用直接解。独立神经诊断样本全部重新产生，按 train/heldout bank 记录采样交互及耗时。两个约束臂共享 bank，因此汇总收费时按任务和训练种子计一次。神经诊断的 U 条件经验界和参与样本不能当作解析执行 KL。

固定时间使用独占 worker，训练包含并行环境执行、适配方法必要步骤以及保存当前 actor 的内存快照。评估、持久 checkpoint、预热和初始化另计入端到端。更新跨过预算时恢复之前的 actor，保存其权重指纹和严格截止时间。主时间 AUC 左端保持。正式 C 不使用未来 checkpoint 插值。

Pendulum 用 Gymnasium 0.29.1 官方环境和 SB3 PPO 2.4.1。配置继承 RL Zoo 对 Pendulum 的基础训练设置，关闭状态依赖探索以使用可审查的标准对角 Gaussian PPO 和其默认单位初始标准差。SB3 在 timeout 用终点观测做 bootstrap，GAE 使用 `gamma=0.9, lambda=0.95`。动作由 SB3 在执行时裁到官方 torque 边界，PPO 密度评估采样的原 Gaussian 变量。训练奖励和观察不做运行时归一化，advantage 归一化。确定性评价在固定 32 个新种子上进行，曲线记录学习后的 Gaussian 探索尺度。向量化评价的动力学和奖励沿用 v3 已与官方环境逐步核验的实现。 [SB3 源码](https://github.com/DLR-RM/stable-baselines3/tree/9555dd9859025561db12f331fc33be279b023a0a) · [RL Zoo 配置](https://github.com/DLR-RM/rl-baselines3-zoo/blob/b8ff1a6342fd4310dfcd101569c046053a9d8d76/hyperparams/ppo.yml#L14-L27)
