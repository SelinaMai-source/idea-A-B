# v3.1 近邻与可识别性复核

复核日期 2026-12-02。当前状态为 **NOT_ESTABLISHED**。

| 工作 | 已有机制与此次边界 |
| --- | --- |
| [TruDi](https://arxiv.org/html/2606.15260) | 轨迹 KL 上界正则化生成策略，在总体任务上给已有 trust-region 对照。本轮只检验在相同旧后验 bank 和 surrogate 下，有限样本 Fisher 或约束各自改变什么。 |
| [FPO](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3d43cc5692bf68944ee7cd31b97d0c11-Abstract-Conference.html) | 以 flow-matching loss 的指数差构造 PPO 代理比率。本轮 T2 使用 v3 固定 CFM 统计、原 ODE sampler 及学习率衰减，保留 sampler 对初始回报的影响。使用的是小任务适配。 |
| [PolicyFlow](https://arxiv.org/abs/2602.01156) | 连续流上的速度变分和随机条件密度提供另一种更新。此次沿用 v3 上游 pin 与 parity 证据。 |
| [Flow-DPPO](https://arxiv.org/abs/2606.11025) | 使用转移 KL 和 advantage 方向构建 PPO mask。T1 开发保留 v3 固定的适配 loss 与 sampler，只搜索与便宜 PPO 同数量的 LR。 |
| [DoobPO](https://arxiv.org/abs/2610.28990) | 通过 Doob transform 建立奖励倾斜和漂移匹配更新，作者提供机器人配置。本轮只继承代码审查。 |
| [Reverse Flow Matching](https://proceedings.mlr.press/v306/li26fw.html) | ICML 2026 的目标是 Q 能量下的反向条件端点均值，并用 Stein 控制变量。作者 `rfm.py` 在 latent 中采样中间点、求两个端点后验均值并回归差值。该结果约束“后验用于策略优化”的一般主张。 [实现](https://github.com/azizanlab/ReverseFlowMatching/blob/7e6410abd2a6b89a0cadd4f567936f53eb3e59da/src/agent/rfm.py) |
| [Marginal Policy Gradients](https://arxiv.org/abs/1806.05134) · [CAPG](https://proceedings.mlr.press/v80/fujita18a.html) | 通过积分执行等价类降低评分方差。截断、取整和生成路径积分需要各自准确的条件分布。 |
| [DBPO](https://arxiv.org/html/2604.03540v4) | 给定观测与噪声，原生一步模型有条件 Gaussian likelihood，在线 PPO 只对实际执行切片评分。作者的 `_reduce_executed_prefix` 对切片 log probability 求和。精确执行前缀 likelihood 已有同类方法。 [实现](https://github.com/YuxuanGao0822/DBPO/blob/99ac74871a6e98da634a9c5b6ce77b0944ea02de/dbpo/methods/dbpo/ppo_adapter.py) |
| [Unified Path-Space View](https://arxiv.org/html/2608.14430v3) | 给出路径空间比率、价值梯度估计、多样本复用与权重的设计空间。新增候选数量或单独改善梯度误差不足以区分本项目。 |
| [IWAE](https://arxiv.org/abs/1509.00519) | 样本 log-mean 与 Jensen 收紧有直接先例。该结构只能解释本轮约束为何可能允许更大的原步长。 |

已有恒等式包括 KL 链式分解、Rao–Blackwell 条件平均与 Jensen 不等式。增加 M、调 radius/damping、对齐 critic 和普通 nested Monte Carlo 分配属于估计或实验实现选择。待验证的研究假设是利用可部署的执行等价类，获得独立学习与时间优势。局部几何变化、边缘目标误差和真实训练优势分别见对应实验。

本轮重核 RFM 与 DBPO 的作者实现，前轮 FPO、PolicyFlow、Flow-DPPO 和 DoobPO 的已固定源码和 parity 保持可追溯。只有 FPO 和 Flow-DPPO 小任务适配、内部对照与 Gaussian PPO 正对照进入本轮学习实验。 [v3 审计](../cpu_gate_v3/NOVELTY_AUDIT.md) · [前轮代码 pin](../../configs/cpu_gate_v3/upstreams.json) · [本轮机制](MECHANISM_SEPARATION.md) · [实测结果](RESULTS.md)
