# CPU gate v2 数学定义

## 保留的随机变量

记高斯生成链为 $Z_{0:L}$，计划执行长度为 $K$，完整动作长度为 $H$。Terminal 对最后一层未执行坐标精确积分，评分密度为 $q_\theta(W,U_L)$，其中 $W=Z_{0:L-1}$。完整联合基线评分 $p_\theta(Z_{0:L})$。部分前缀 $U=Z_{0:L,1:K}$ 的旧后验在白化 suffix 坐标上为 $\pi(\xi\mid U,o)\propto\phi(\xi)\exp(-\|e(\xi)\|^2/2)$。早停只影响实际交互计数和回报，评分使用采样前固定的 $K$。

对固定物理候选路径 $X$，条件期望满足

$$
\mathbb E_{X\sim q_{\rm old}(\cdot\mid U,o)}
\left[\frac{q_\theta(X\mid o)}{q_{\rm old}(X\mid o)}\right]
=\frac{p_\theta(U\mid o)}{p_{\rm old}(U\mid o)}.
$$

原 rollout 路径在给定前缀后提供旧后验样本。保持该后验不变的 MH 链可以从此位置出发。有限候选相关，路径比率平均后再应用 PPO clip。由于 clip 非线性，条件比率的无偏性无法推出 clipped surrogate 的无偏性。

## E · 共享精度矩阵

对独立旧策略校准池的 $B$ 个样本，在零 innovation 点求 $J_b=\nabla_{\xi}e_b(0)$。固定 $\bar P=I+B^{-1}\sum_b J_b^\top J_b$，用 Cholesky 求解协方差 $\bar C$。E1 采用 $\bar C$，E2 采用 $\operatorname{diag}(\bar C)$，E3 保留 $\bar P-I$ 的最大 4 或 8 个特征方向，其补空间保留单位先验协方差。实现中的低秩近似仍用稠密矩阵。

每个 rollout 的均值为 $-\bar C g_i$，$g_i=\nabla_\xi\|e_i(0)\|^2/2$ 由一次批量反向 VJP 取得。每个旧策略 snapshot 用独立 RNG 刷新合成校准池，当前 anchor、测试集和奖励均不参与矩阵估计。所有均值和矩阵均从更新图中分离。

Independence MH 采用 $\log\pi(\xi')-\log\pi(\xi)+\log g_i(\xi)-\log g_i(\xi')$。高斯近似质量影响接受度与移动，目标由完整校正保持。高维和异质线性实验检验目标的条件白化矩，独立线性 common-case 检验与 full guide 的数值一致性。

## F · Posterior-anchored pool

以随机等概率的索引 $J$ 放入旧后验 anchor，其余 $M-1$ 个从固定 proposal $g$ 独立抽样。给定无序候选集合，$P(J=j\mid X_{1:M})\propto\pi(X_j)/g(X_j)$。用 softmax 归一化这些 log weights，在固定路径上计算

$$
\log\sum_j w_j\exp(\log q_\theta(X_j)-\log q_{\rm old}(X_j)).
$$

实现存储首位 anchor，估计器对排列不变。F1 用标准高斯先验，先验项相消。EF 用 E 的固定 proposal，保留完整先验与 proposal 校正项。权重集中度描述候选池的退化。

## G · 执行效果密度

保留 $W$，最终评分的 $Y=T(U_L)$ 经过任务实际变换。T1 在 $(-1,1)$ 使用高斯 PDF，并在两个边界使用相应尾部概率质量。T2 将高斯划为三个区间，边界为 $-0.5,+0.5$。中间区间在适合的尾部用 log-CDF 或 log-SF 做稳定 log-difference。维度间条件独立，取各坐标 log 概率和。该计算得到增强密度 $q_\theta(W,Y)$。进一步积分 $W$ 才能得到完整的 $p_\theta(Y)$。

GF 固定前 $L$ 个时间点的 prefix 和最后的 $Y$，最后似然替换为该变换的质量或密度。候选存储中的原始终点与 $Y$ 一致。GF 的评分始终使用相同的 effect density。G+E 需要为 effect 目标重推导 guide。

## Nuisance clipping

在 $U\sim N(a,1)$、$V\mid U\sim N(b+\beta U,1)$、$R(U)=U$ 中，旧 $a=b=0$ 到新策略的边缘 KL 是 $a^2/2$，条件 KL 是 $b^2/2$。真实 reward 梯度为 $(1,0)$。即使 $a=0$，联合比率也可能触发 PPO 的方向性 clipped branch。报告分别统计区间外比例、额外剪切、缺少剪切和有限更新梯度差。神经对照的 48-state guide 参考近似 raw-prefix 条件平均。对 G 的参考差同时可能含评分目标的变化。理论背景和近邻工作见 [Novelty audit](../reports/cpu_gate_v2/NOVELTY_AUDIT.md)。
