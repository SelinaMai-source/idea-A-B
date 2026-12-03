# 文献重叠与待检验假设

| 原始工作 | 已有贡献 | Core v6 的使用边界 |
| --- | --- | --- |
| Butterfly Effects of SGD Noise，ICLR 2024 | 实证展示 BC 的 minibatch 参数噪声可以在近乎相同的单步损失下被闭环放大，EMA 可缓和这类不稳定。 | 闭环放大现象与 EMA 归于既有工作。固定同一 EMA 后用闭环方向信息减少抽样噪声，是 R1/R2 的共同待验证假设。 [论文](https://proceedings.iclr.cc/paper_files/paper/2024/hash/f8b06ac8601473c3232aec9facbe79ad-Abstract-Conference.html) |
| Aioli，ICLR 2025 | 在线估计数据组 mixing law 的线性响应，使用指数更新并继续训练。 | R0 改为同起点闭环 clone 探测。逐轮改变任务混合仍会改变直接 BC 目标，和 R1/R2 的目标保持问题不同。 [论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/71cc3acb2578bdd1e52bf9f85bbb1af0-Abstract-Conference.html) |
| DataMIL，ICLR 2026 | datamodel 代理与有限数据影响回归、replay metagradient，包含用真实成功作回归目标的 DM-rollouts。 | R0 实际运行的是三组中心差分适配版。数据影响或闭环成功用于选择已有先例。 [论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/033d9e8dbbbc0ad90e59222cf1db0fc2-Abstract-Conference.html) |
| Not All Samples Are Created Equal，ICML 2018 | 以可控的梯度范数代理做重要性采样，验证何时加速可覆盖采样成本。 | 校正权重、范数分布及付费判断均是既有工具。R1 用 oracle 闭环轨迹度量检验方向依赖的收益。 [论文](https://proceedings.mlr.press/v80/katharopoulos18a.html) |
| SRG，ICML 2022 | 研究 stochastic reweighted gradient descent 的方差和光滑强凸下的渐近误差，并讨论预条件组合。 | 使用更新过时的梯度分数和概率底板属于抽样工程。当前结论限定于固定目标的离散条件无偏和实测结果。 [论文](https://proceedings.mlr.press/v162/hanchi22a.html) |
| GraB，NeurIPS 2022 | 用梯度平衡与 discrepancy minimization 构造 epoch 顺序，在光滑条件下分析 herding 收敛。 | R2 用梯度来平衡 minibatch 沿用既有思路。这里独立有放回抽取整块用于保留条件期望，GraB 的 reshuffling 分析不直接适用。 [论文](https://proceedings.nips.cc/paper_files/paper/2022/hash/3acb49252187efa352a1ae0e4b066ced-Abstract-Conference.html) |
| Accelerating SGD Using Antithetic Sampling，2018 preprint | 通过相关抽样引入批内负相关，同时保持总梯度估计无偏。 | 等大小块的反对偶例子和协方差交叉项已有先例。闭环加权分组能否付费后增益需要数据。 [论文](https://arxiv.org/abs/1810.03124) |
| InneR，2026 preprint | 用策略对输入状态的 Jacobian 与 action inner product 建立状态空间局部度量，通过共享不敏感空间的正则项训练模仿策略。 | 它说明 Jacobian 拉回度量和任务相关方向已有研究。本轮用参数对整条闭环状态轨迹的 Jacobian 计算采样/分组分数，并保持 BC 目标与参数梯度期望。 [作者项目](https://collab.me.vt.edu/inner/) |

数学检查验证条件均值和方差的标准恒等式。Oracle 筛查是可微人工动力学的实际学习。R0 才包含真实 LIBERO 学习与闭环评估。两条目标保持路线是同一假设下的两种原型。现阶段没有可据以主张方法原创性的实验或理论证据。
