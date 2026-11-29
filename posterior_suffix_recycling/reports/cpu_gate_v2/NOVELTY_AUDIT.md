# PSR 近邻工作审查

复核日期 2026-11-29。当前 novelty 状态为 **NOT_ESTABLISHED**。候选问题是重规划生成策略只执行计划的前缀时，训练比率中保留的 nuisance 是否在真实 PPO 更新里造成可测且代价可控的损失。

| 相关工作 | 已覆盖范围 | PSR 尚待证明的差异 |
| --- | --- | --- |
| [Marginal Policy Gradients](https://arxiv.org/abs/1806.05134) | 动作空间存在多对一映射时可对执行结果计算推前分布的 policy gradient，条件平均降低方差。 | 生成链中整个前缀条件决定后验几何。独立贡献需要具体验证这种 nuisance 对有限更新的损失。 |
| [Clipped Action Policy Gradient](https://proceedings.mlr.press/v80/fujita18a.html) 和 [PPO 实现](https://github.com/pfnet-research/capg) | 用高斯边界概率替换动作边界处的原始 PDF，已有 PPO 应用。 | G 将相应质量用于生成链末步，加入 GridWorld 的离散区间。T1/连续 clip 是该工具的直接应用。 |
| [Likelihood Estimation Beyond Loss Design](https://proceedings.mlr.press/v306/choi26o.html) | 生成策略的 likelihood 估计本身可以区分和解释 RL 训练表现。 | 需要在同 sampler 和真实运行时间下说明部分执行专属的收益。 |
| [Unified Path-Space View，Prop. 4 和 App. C.5](https://arxiv.org/html/2608.14430v3) | 扩散路径上的重要性估计已有统一推导。一个 posterior anchor 搭配独立候选的 KDE 条件平均已有证明。 | F 将同一身份应用到旧策略 suffix innovations，改用 prefix 或 effect 后验。anchor 构造与权重恒等式已有先例。 |
| [BR-SNIS，NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/04bd683d5428d91c5fbb5a7d2c27064d-Abstract.html) · [代码](https://github.com/gabrielvc/br_snis) | i-SIR 反复回收样本，以一个当前候选搭配 proposal 池；目标平稳时可解释为条件平均。 | 本项目应用到动作前缀和旧策略 trace。高维权重退化限制这项应用。 |
| [Likelihood-Informed MCMC](https://arxiv.org/abs/1411.3688) 和 [Data-Free Likelihood-Informed Dimension Reduction](https://arxiv.org/abs/2102.13245) | 用期望信息矩阵、低维 likelihood-informed subspace、先验补空间构造可重用几何。 | E 在每次 policy snapshot 刷新小样本校准并用 rollout 特定 VJP 修正均值。工程贡献取决于实际训练时间和精度。 |
| [FEROM](https://arxiv.org/abs/2611.10369) | 用 reveal-order marginal 处理离散扩散生成中的 nuisance 变量与 reveal-order 路径评分。 | PSR 使用不同的 Gaussian suffix 和执行前缀，生成路径边缘化的想法存在近邻。 |
| [One Act, Many Masks / EMPO](https://arxiv.org/html/2610.29427v1) | 对具有同一可执行效果的文本响应聚合 policy 更新。 | GF 的条件目标适配连续 raw prefix、clip 和离散执行效应。效果等价类思想已明确成立。 |
| [Q-Chunking](https://arxiv.org/abs/2507.07969) · [DQC](https://arxiv.org/abs/2512.10926) · [AQC](https://arxiv.org/abs/2605.05544) | action chunking、生成与执行范围的解耦、可变 chunk 时长分别已有 actor-critic 或 value-learning 处理。 | 本轮问题是固定计划执行长度下的 on-policy 比率、估计器和时间成本。 |
| [Action Upcycling](https://arxiv.org/abs/2609.34911) | 测试时按动作平滑度复用未执行 tail，减少策略调用。 | 本轮固定计划 K，测量训练比率归约和样本效率。 |
| [PolicyFlow](https://arxiv.org/abs/2602.01156) · [ProphRL](https://arxiv.org/abs/2511.20633) | 连续 normalizing flow likelihood 和 flow-action likelihood 权重有并行发展。 | 当前代码保留 strict Gaussian density，关于效率的证据限于所测小任务。 |

DPPO、ReinFlow、FPO 的正式出处与固定代码见 [基线审计](../../docs/CPU_GATE_V2_BASELINES.md)。比较边界包括 FPO 的 CFM proxy、ReinFlow learned noise 和 DPPO denoising-MDP。搜索还覆盖 conditional latent resampling、nuisance-induced clipping、部分执行、likelihood-informed proposals 和 effect marginalization。

## 各路线的证据与失败边界

| 路线 | 问题与改变 | 证据范围 | 反例、成本和推广风险 |
| --- | --- | --- | --- |
| E1/E2/E3 | 同一旧策略的多个 prefix 使用共享 covariance，逐样本 VJP 保留均值变化，再做完整 MH。 | common-case 线性一致、异质 case 目标矩稳定。冻结 T1 BC 的 E1 加速约 78% 并保留约 93% full-guide 方差收益。 | H/K 或耦合改变后 covariance 可能失配，独立校准和反向仍有成本。稠密低秩实现的性能不足以单独主张算法贡献。 |
| F1/EF | 以真实 posterior anchor 做小池条件平均，可用 E 做更匹配的 proposal。 | 标量及 14/28/56 维解析检查，neural 1,024 paired probes。 | 高维或强耦合时权重集中到 anchor。正确的是条件比率的期望，有限 clip 仍偏。多个候选增加新密度反向。 |
| G/GF | 用执行区间质量替换最终 raw PDF，可继续回收剩余 suffix。 | 稳定性和 MC frequency 有解析验证。T1 BC 中窄分布的边界梯度空间很小，T2 round 才提供较大机制空间。 | 若数据极少进入饱和区，连续任务 G 效果很小。离散环境收益无法单独说明真实机器人部分执行问题。 |
| 原始 PSR、Global 1、Full guide 与 Action 1 | 改变 stationary MH 对旧 suffix 后验的探索。 | 线性 oracle 提供待消除方差量，H4/K4 时 raw suffix 路线退化到 terminal。 | action-wide change 及中间路径变化对不同实际行为指标的因果含义仍待验证。 |

最终候选、实际学习代价以及在 baseline 下的反证见 [RESULTS](RESULTS.md) 和 [RESEARCH_DECISION](RESEARCH_DECISION.md)。实验来自两个 CPU 小任务。要形成可辩护的研究贡献，还需在有明确执行前缀结构的设置中证明收益可复现、与强 baseline 的差距达到实用量级，并且时间匹配后仍成立。
