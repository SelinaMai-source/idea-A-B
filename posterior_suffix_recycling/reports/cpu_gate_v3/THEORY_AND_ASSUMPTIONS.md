# 理论与假设

## 生成变量与执行记录

给定 observation，$X$ 表示完整生成变量或按参考测度合法积分后的增强路径。A1/A2/A3 的 $X$ 为 terminal 增强变量，保留早期所有 latent 和最终计划执行动作。P1 也实现完整 joint 的解析密度。$U$ 是各阶段保留的前缀，$Y$ 是最终动作或执行效果，满足 $X\mapsto U\mapsto Y$。神经后验固定 $U$。T1 与 T2 保留原裁剪和取整。Pendulum 动作为 $2\tanh z$。神经算法在原增强路径上评分；P1 用无界 Gaussian 动作。

## A · posterior-bound trust region

设 $R(X)=q_\theta(X)/q_0(X)$，$\bar R_M=M^{-1}\sum_j R(X_j)$。假设共同支持、有限可积矩和合法交换微分积分。固定 old snapshot、proposal、候选物理坐标和旧分母，并保证各候选具有给定 $U$ 的旧后验边缘。MH 候选可相关，原 rollout anchor 已服从该条件分布。由条件期望、数据处理和两次 Jensen，

$$
\mathbb E_0[\bar R_M\mid U]=p_\theta(U)/p_0(U),\qquad
D_{\rm KL}(p_0(Y)\Vert p_\theta(Y))\le D_{\rm KL}(p_0(U)\Vert p_\theta(U))
\le B_M^U=\mathbb E_0[-\log\bar R_M]\le D_{\rm KL}(q_0(X)\Vert q_\theta(X)).
$$

IID 候选的总体负 log 均值对 $M$ 非增。将 $M+1$ 候选的均值写为所有删一均值的平均并应用 Jensen 即可。一般相关链没有这个删一同分布性质。有限 rollout 的经验 $B_M$ 可能低于真实 $D_{\rm KL}(U)$，也可能为负。P1 输出逐更新的经验差值和低估比例。

二维解析模型的平均 score 为 $(Y_1+c\overline{Z},Y_2)$。IID 时的 Fisher 为 $\operatorname{diag}(1+c^2/M,1)$。AR(1) 以 $[M+2\sum_{k=1}^{M-1}(M-k)\rho^k]/M^2$ 代替 $1/M$。在真实执行 KL 相同的条件下比较预条件方向和解析回报，分列有限样本标准误及 $c=0$ 的数值误差。

A1 用 M1 的 mean log 约束。A2/A3 用同一规则产生 M4 候选，均最大化 $\mathbb E[A\bar R_M]$。A2 约束 $-\operatorname{mean}_{i,j}\log R_{ij}$，A3 约束 $-\operatorname{mean}_i\log\bar R_i$。优化使用平均 old-score 的经验 PSD 外积和固定 damping 0.05。JVP 得到 score 投影，VJP 应用转置，CG 最多十次，线搜索最多十次，每次退半。方向 Fisher 收紧和相邻投影 score 相关性分别记录，相关性包含状态和前缀的共享变化。

### 大 nuisance 位移

纯 nuisance 条件下 $\log R=-\kappa+\sqrt{2\kappa}\varepsilon$。对于 $0<p\le1$，Jensen 和凹幂次可加上界给出

$$
\mathbb E\log\bar R\le p^{-1}\log\mathbb E\,\bar R^p
\le (1-p)\log M/p-(1-p)\kappa.
$$

取 $p=\sqrt{\log M/\kappa}$，超出区间取 1，$M=1$ 取极限，得到 $B_M\ge(\sqrt\kappa-\sqrt{\log M})_+^2$。该边界描述固定更新和有限候选的总体条件。学习效果由单独的训练实验评判。

## B · cross-fitted marginal gate

固定当前 $\theta$ 时，$\mathbb E_0[R_X\mid o,Y]=R_Y$，在可微条件下 $\mathbb E_0[R_X S_\theta(X)\mid o,Y]=R_Y S_\theta(Y)$。若 advantage 与 gate 只依赖 $(o,Y)$，oracle Y gate 乘联合比率的梯度期望等于 exact Y PPO 梯度。真实 gate 下的联合梯度仍有条件方差，并可能高于普通联合 clipped 梯度。P0 分别报告偏差、标准误和方差。

原型用两层宽 64 的 Softplus head。在每个 actor optimizer step 用当前参数重算原始 ratio 标签，以 MSE 分别拟合两折。每个样本读另一折的预测，gate 和标签断梯度。context 按独立样本分折，序列任务按完整 episode 身份分折。固定参数下的条件期望不推出整个多 epoch 自适应过程无偏。gate 恒 1、terminal 和 global_1 为对照。5/20 步学习配置受 oracle 学习收益门控。

## C · 执行选择

固定 executor 后，记录概率为 $q_\theta(k,u)=p_\theta(u)P_\theta(S=k\mid u)$。尾部或候选池影响 $K$ 时，需按未观测变量积分。依赖已记录前缀的确定性 causal stop 可从记录重建。随机 causal hazard 需要计入 survival 与 stopping。当前作确定性和独立随机长度的精确枚举。

Bernoulli 尾巴从 0.5 更新到 0.75 时，naive prefix 期望为 0.75，完整增强及精确执行记录 ratio 的期望均为 1。机制对照使用两种离散状态，比较固定、随机、prefix-causal 与 tail-dependent executor。神经任务以 $\gamma^\kappa$ bootstrap，$\lambda$ 为 primitive-time，环境终止与截断分别处理。
