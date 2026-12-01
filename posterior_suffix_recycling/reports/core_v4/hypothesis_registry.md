# Core v4 假设登记

开发训练种子 35001–35003，独立确认 95001–95010。三条路线使用独立随机数命名空间。第一份冻结在 profile 之前，第二份冻结在独立确认之前，开发评价只作选择。T1/T2 只给开发证据。等时间训练从初始状态重启，独占 worker，回退越过截止的更新。

## R1 · transport_ratio

**问题与目标。** U 含生成过程所有阶段的执行前缀坐标。Y 是最后真正执行的动作，是 U 的函数。V 含未执行的中间后缀，完全未使用的最终后缀因子已积分。估计量为固定 U 下的搬运比率 $W=q_\theta(U,T(V))|\det D_VT|/q_0(U,V)$。实际学习目标为固定 PPO clipping 下的期望 surrogate。

**恒等式。** 固定 α 时，每个后缀新坐标为其旧坐标加上依赖更早坐标的位移。变换为三角双射且对角为 1。替换变量给出 $E_0[W\mid U]=p_\theta(U)/p_0(U)$。α=1 保留每个早期后缀的标准化 innovation，固定对角 Gaussian 的 nuisance 因子抵消。α=.5 评分所有中间 nuisance 因子。旧模型、存储路径和观测被固定，新移动坐标保留梯度。K=H 的路径变换恒等。

**限制。** 对任一 advantage 符号，clipped PPO 项是两个仿射项的最小值或可等价化为分段凹函数。Jensen 给出条件 surrogate 不超过精确边缘比率的 surrogate。无偏 ratio 因此不足以推出无偏 clipped objective。依赖同一个 V 的自适应 α 改变 Jacobian，本轮只用 0、.5、1。后缀重用、warm start 或 temporal ensembling 改变执行等价类，当前推导的适用性随之改变。

**假设与反例。** 适度运输可能降低某些条件的离散度与 clipping gap，强耦合可反向放大。三组 Gaussian 解析反例与额外纯 nuisance 对照，非线性独立 quadrature、有限差分、逆映射和数值 Jacobian 检验已作为独立检查。错误 detach 的梯度差直接记录。训练中记录 ratio 方差、clipping、梯度范数与额外 BPTT 成本。

**Learner 与停止。** 统一小型 PPO，保留 terminal、global、identity 和 FPO adapted。T1/T2 另含了旧 A/E 参考。exact U/Y 只进入线性 toy。留出神经任务的结构不同于开发，强耦合压力测试使用不同交互回报函数。只有同一留出结构上的真实 AUC 在交互与在线时间下超过冻结强对照才晋级。

## R2 · interruption_probe

**问题与目标。** 可观测物理状态、原 pending chunk 与 age 构成 augmented state。公共冻结生成器一次产生完整 H 步计划，环境执行状态变化。两种 meta-action 各消耗一步原始交互。计划到头强制重规划。目标为 $E_h[\sum_t\gamma^t(r_t-\lambda\widehat c_{gen}1_{replan})]$。固定生成成本由独立 profile 测量。实际调用、累计生成秒和物理回报另列。环境没有注入 wall latency，故不推导真实延迟鲁棒性。

**条件结论。** 采样 $M\sim q$ 后到 M 以前必定继续。当 age 为 j 且已观察到前缀时，令 $s_j(m)=1$（$m\geq j$），或 $s_j(m)=\prod_{i=m}^{j-1}\eta_i$（$m<j$）。可观测信息给出 $p_j=\sum_mq_ms_j(m)$，后验与 $q_ms_j(m)$ 成正比。下一次继续 propensity 等于 $b_j=p_{j+1}/p_j$。策略与 eta 的输入排除 M。内部动作支持由 q1>0 和 eta∈(0,1) 保障，qH>0 对单个强制前缀提供额外支持。两次原计划连乘可直接超过 $1/q_H$。

在固定 target epoch 和相同冻结生成器下，动作块生成条件比率抵消。对完整 episode 从 $D_T=0$ 反推 $D_t=\widehat V_t+\rho_t(r_t+\gamma D_{t+1}-\widehat Q_t)$。两个 meta-action 均使用边际 propensity。DR 没有 ratio clipping，Retrace 对照用 $0.9\min(1,\rho)$。一步 TD 使用相同的目标继续概率和 $(1-h)Q_{replan}+hQ_{continue}$ bootstrap。Q 与 h 固定在 batch 内，批次间保守更新。表格近似策略改善没有单调保证。

**假设、负对照与停止。** 两步反例中 completion-only 为 +0.6，真值与序列 DR 均为 −1。另测外生停止和缺支持。H8/H16 训练包含无扰动、位置偏移和强扰动，确认用未参与选择的 H16 hazard schedule。优化 q 只使用本运行独立校准段，前 16 个 episode 拟合初始 Q，后 16 个用冻结 Q 估计剩余平方，均计入训练交互。固定一级网格最小化 $\sum_k v_k/G_k$，在 uniform 的 mandatory 预算内保留 q1 与 qH 下限。比值受益只有在固定总交互与在线时间超过一步 Q、Retrace、固定 K 和相应非 DR 根据对照时才能归因。用已保存的完整轨迹复核该判断。

## R3 · bundle_replay

**问题与目标。** 在固定示教池和共同初始化下，用有限在线 reset/probe 估计多组 SGD 响应，优化下一轮预定交错顺序的更新个数。DP 的可观察替代目标为 $\sum_j\log\widehat p_j(n_j)$，预算约束 $\sum_j n_j\le B$。组和入口来自存下的池和带噪 proxy。真实 simulator stage 只在环境内部求成功位，选样器无真实阶段标签或真实通过概率。探针半计数平滑改变替代目标，此约定与选定的曲线均记录。解析 DP 的零成功率使用负无穷。

**条件界。** 在独立串行模型及所有候选分配上若 $|p_j-\widehat p_j|\le\epsilon_j$，把乘积逐项替换给出 $|J-\widehat J|\le\sum_j\epsilon_j$。分别在真最优和替代最优上应用该界，得到配置选择 regret $\le2\sum_j\epsilon_j$。这是产品近似的条件结论，误差需要覆盖入口分布、共享参数训练干扰和统计误差。神经网络不自动拥有这类统一上界。

**Learner 与负对照。** 基础真实 SGD 在 K=2/B=4 给出 (2,2) 成功、把预算全给任一阶段失败。均匀也成功。扩展含不同难度、重复与无关组、无互补、共享参数双向效应、带噪通过和 proxy 错误。留出入口偏移及带中段恢复支路的 episode 测替代乘积在非独立场景的表现。所有 probe 使用训练池入口，拟合与评估 RNG 分开。在线成本包含 SGD、clone、探针全部分支、重置及选样时间。对照包括均匀、BC loss、局部进步、一步终端影响、结构覆盖、最弱优先、同探针预算均衡与 toy 穷举。若同成本优势消失或最弱优先匹配，停止给当前分配器增加复杂度。

[数学及反例](../../results/core_v4/mathematical_checks.json) · [冻结](../../results/core_v4/protocol_lock.json) · [文献](literature_and_code_audit.md)
