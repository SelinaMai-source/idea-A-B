# CPU gate v1 理论规格

令 H 为块长度、K 为生成前指定的前缀、L 为生成步数。给定 observation，U=(U0,…,UL) 为完整前缀路径，V⁻=(V0,…,V_{L−1}) 为尚未积分的后缀路径。qθ(U,V⁻) 已解析积分最终 V_L，pθ(U)=∫qθ(U,V⁻)dV⁻。假设支持集相同、密度正，直接代入旧条件密度得到 pθ(U)/p_old(U)=E_old[qθ/q_old | U]。真实 rollout 条件于 U 后已是旧后验样本。后续核必须保持该后验平稳。old 冻结，候选、接受率及权重均 detach，new density 在固定的物理轨迹评分。guide 可以对 innovation 求输入 Jacobian。

把 joint logratio 分解为边缘 logratio 与条件 logratio 并分别求期望得到 KL(joint)=KL(prefix)+E[KL(suffix|prefix)]（两项使用同方向）。又 r_joint=r_U·pθ(V⁻|U)/p_old(V⁻|U)，条件均值 r_U，因此条件方差为 r_U²·χ²(pθ(V⁻|U)∥p_old(V⁻|U))，二阶矩有限时成立。平稳串行均值的方差为 (M·γ₀+2∑_{k=1}^{M−1}(M−k)γ_k)/M²。接受率不能替代协方差或移动诊断。

PPO surrogate 是两个斜率分段或常量截断的较小值。A≥0 时右侧斜率从 A 降为 0，A<0 时左侧斜率从 0 降为 A，因此对 ratio 凹。条件 Jensen 给出 clip 后期望 value 的顺序，不能推出梯度顺序或真实 return 顺序。有限 M 的 ratio 齐次期望恒等式不保证 clipped PPO 无偏。

A 分块 pCN 保留 Gaussian prior 可逆性，预定扫描，不按 reward 或状态选块。B 在固定零 anchor 上用旧模型 residual 的 J 构造 C=(I+JᵀJ)⁻¹、m=−CJᵀe(0)。diagonal 取 diag(C)，两种 guide 均使用带 prior 和 proposal 的完整 MH 修正。C 各分支从同一原始 draw 提议。hard 使用 Bernoulli，soft 替换为其条件均值，权重非负且和为一。由条件全方差，soft 针对配对 hard-fork 的未 clipping 估计不会增方差；没有串行 waste-recycling 的一般保证。

D 固定 Y=U_L，W=(Z0,…,Z_{L−1})。old innovation 为 (Z0,ε0,…,ε_{L−2})，从零 anchor 递推全路径，likelihood 仅为最后 Y 的 Gaussian density。guide 的输入只含 Y、obs、old 与固定设置。共同旧坐标 Jacobian 在 new/old 比中抵消，评分仍在相同物理 (W,Y) 上。M1 退化到 terminal，K=H 仍有中间路径。Y 为变换前 raw prefix；截断与 GridWorld 的取整均会形成另一层边缘化。
