# 组件分析

## 冻结策略与边缘化对象

在 nuisance-only KL 0.1 的解析设置中，terminal 评分触发额外方向性 clipping 的比例为 **32.8%**。真实执行分布和 reward 在这个位移下固定。

神经策略的真实行为变化用独立 CRN 动作样本的均值、协方差及一步更新回报测量。FPO CFM 只用于 proxy 诊断。raw-prefix 长链不提供 exact behavior KL。

[解析 nuisance 数据](../../results/cpu_gate_v2/nuisance_clipping.csv) · [标量估计器和 CFM proxy](../../results/cpu_gate_v2/nuisance_estimator_comparison.csv) · [神经诊断](../../results/cpu_gate_v2/neural_nuisance_clipping.csv)

| 组件 | 正确性 | 梯度协方差迹 | 均值梯度差 | Ratio RMSE | Clipped-gradient RMSE | 接受率 | 移动 | 权重集中度 | 总秒 | 筛选 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full_joint_exact | PASS | 31586.9062 | 4.2951 | 0.3620 | 172.0646 | — | — | — | 0.497 | 工程对照 |
| terminal_only_exact | PASS | 26048.5898 | 2.9320 | 0.3202 | 137.3924 | — | — | — | 0.518 | 工程对照 |
| global_0.15 | PASS | 25801.3535 | 3.0321 | 0.3158 | 136.5653 | 92.9% | 0.0889 | — | 0.655 | 工程对照 |
| global_1 | PASS | 20912.1230 | 3.0716 | 0.2363 | 104.3521 | 53.8% | 0.4673 | — | 0.647 | 工程对照 |
| action_1 | PASS | 21120.1719 | 2.3054 | 0.2415 | 104.7289 | 66.3% | 0.4172 | — | 0.654 | 工程对照 |
| guide_full | PASS | 19646.5762 | 2.3508 | 0.2050 | 103.4455 | 70.3% | 0.4928 | — | 1.115 | 工程对照 |
| shared_full | PASS | 20110.0332 | 2.5264 | 0.2145 | 107.1945 | 67.0% | 0.4179 | 0.2500 | 0.756 | 进入学习 |
| shared_diag | PASS | 20334.2637 | 2.5226 | 0.2124 | 109.1819 | 66.6% | 0.4157 | 0.2500 | 0.850 | 仅机制 |
| shared_rank4 | PASS | 20111.2988 | 2.5267 | 0.2145 | 107.1996 | 67.0% | 0.4179 | 0.2500 | 0.886 | 仅机制 |
| shared_rank8 | PASS | 20110.1680 | 2.5264 | 0.2145 | 107.1951 | 67.0% | 0.4179 | 0.2500 | 0.878 | 进入学习 |
| prior_pool_M4 | PASS | 19845.4590 | 1.9554 | 0.2079 | 116.3061 | — | 0.4390 | 0.3988 | 0.725 | 机制及组合对照 |
| prior_pool_M8 | PASS | 17029.9082 | 1.9017 | 0.1728 | 86.0247 | — | 0.4979 | 0.2329 | 1.023 | 进入学习 |
| terminal_effect_M1 | PASS | 26048.5898 | 2.9320 | 0.3202 | 137.3924 | — | — | — | 0.555 | 进入学习 |
| long_reference | 近似参考 | 14747.6104 | — | — | — | 69.8% | 0.5562 | — | 3.175 | 工程对照 |

- T1 的协方差迹相对 Terminal 变化为 global_0.15 下降 0.9%、global_1 下降 19.7%、guide_full 下降 24.6%、shared_full 下降 22.8%、shared_diag 下降 21.9%、shared_rank4 下降 22.8%、shared_rank8 下降 22.8%、prior_pool_M4 下降 23.8%、prior_pool_M8 下降 34.6%、terminal_effect_M1 下降 0.0%。共享形状的 guide 构建时间相对 full guide 下降 shared_full 78.1%、shared_diag 76.4%、shared_rank4 75.6%、shared_rank8 76.0%。
- T2 的协方差迹相对 Terminal 变化为 global_0.15 下降 0.4%、global_1 下降 30.8%、guide_full 下降 32.4%、shared_full 下降 31.4%、shared_diag 下降 30.5%、shared_rank4 下降 31.4%、shared_rank8 下降 31.4%、prior_pool_M4 下降 34.3%、prior_pool_M8 下降 40.9%、terminal_effect_M1 下降 11.8%。共享形状的 guide 构建时间相对 full guide 下降 shared_full 77.4%、shared_diag 77.3%、shared_rank4 77.4%、shared_rank8 77.6%。
- 56 维、耦合 1.5、M8 的解析压力设置中，F1 平均 anchor weight 为 100.0%。

## 组件边界

- E1 的共享 full covariance 通过共用与异质线性后验检查。E2 和 E3 用不同形状保持同一经 MH 校正的目标。E3 的稠密实现不自动获得低秩计算加速。
- F1 的标量及高维比率检查通过。高维强耦合下的 anchor 权重集中构成适用性边界。每个外部样本的池大小与权重诊断单列。
- G 的 T1 官方变换为 clip，T2 为 clip 后 round。两者保持早期 latent。Protocol B 的 M1 对照只替换最后评分。
- K=H 时 E/F 的 raw suffix 样本退化到 anchor。G 的末步积分仍定义良好。D 走独立的 final-prefix 判定。

| 任务 | 组合 | 单组件 A | 单组件 B | 候选数 M | 最佳单组件 AUC | 组合 AUC | 相对增益 | 时间倍数 | 配对胜出 | 判断 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | EF | shared_full | prior_pool_M4 | 4 | 0.0229 | 0.0228 | 0.4% | 1.1642 | 2 | REJECTED |
| T1 | GF | terminal_effect_M1 | prior_pool_M8 | 8 | — | — | — | — | — | GATED |
| T2 | EF | shared_full | prior_pool_M4 | 4 | 8.9075 | 8.9569 | 0.6% | 1.1557 | 2 | REJECTED |
| T2 | GF | terminal_effect_M1 | prior_pool_M8 | 8 | 8.9960 | 8.7601 | -2.6% | 1.0843 | 2 | REJECTED |

## 数据

[Guide cost breakdown](../../results/cpu_gate_v2/guide_cost_breakdown.csv) · [Pool diagnostics](../../results/cpu_gate_v2/candidate_pool_diagnostics.csv) · [Effect density](../../results/cpu_gate_v2/effect_density_diagnostics.csv) · [Gaussian oracle](../../results/cpu_gate_v2/oracle_headroom.csv) · [H/K](../../results/cpu_gate_v2/hk_sensitivity.csv)
