# A 的机制分离

用同一旧参数、采样批、M=4 IID 条件 U bank 和 posterior-averaged surrogate。F_X 逐候选计算 score 外积后再平均，F_M 先对每个样本的候选 score 平均再取外积。六维解析模型用同 damping 的直接线性求解。

LinearContext 的真实回报由均匀 context 二阶矩得出。LinearSequence 用 24 步线性 Gaussian 传播和解析价值二次型，按旧策略折扣占用分布积分 KL。更新梯度的参考为总体回报的精确导数。独立测试重新实现了 NumPy 增广二阶矩，并用多元 Normal 密度和有限差分核对 score、KL 与梯度。

raw 为原约束选出的回退步。匹配实验沿同一预条件方向事后缩放至精确 Y-KL 0.01，用于区分方向与步长。该实验使用解析回报；实际在线策略通常无法调用它。六个方法各报告三组冻结批的平均值。

- LinearContext 在执行 KL 0.01 下从 F_X 切换到 F_M 的精确回报增益差为 +0.006533。固定 Fisher 后两种约束得到同一校准方向和回报。exact Y 与 exact U 的回报增益差为 +0.000491。
- LinearSequence 在执行 KL 0.01 下从 F_X 切换到 F_M 的精确回报增益差为 +0.093975。固定 Fisher 后两种约束得到同一校准方向和回报。exact Y 与 exact U 的回报增益差为 +0.005489。

| 任务 | 比较 | 方法 | 真实回报增益 | 执行 KL | U KL | 联合 X KL | 梯度相对误差 | 方向与总体梯度 cosine | 回退 | 更新毫秒 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LinearContext | raw | F_X_mean_log | 0.094038 | 0.004796 | 0.006144 | 0.008823 | 0.2284 | 0.7535 | 0.67 | 0.33 |
| LinearContext | raw | F_X_log_mean | 0.142482 | 0.010336 | 0.013244 | 0.018968 | 0.2284 | 0.7535 | 0.00 | 0.22 |
| LinearContext | raw | F_M_mean_log | 0.108243 | 0.005808 | 0.007340 | 0.012935 | 0.2284 | 0.8215 | 0.67 | 0.25 |
| LinearContext | raw | F_M_log_mean | 0.108243 | 0.005808 | 0.007340 | 0.012935 | 0.2284 | 0.8215 | 0.67 | 0.29 |
| LinearContext | raw | exact_U | 0.146478 | 0.010313 | 0.012776 | 0.028788 | 0.2386 | 0.8617 | 0.33 | 0.17 |
| LinearContext | raw | exact_Y | 0.164117 | 0.012955 | 0.016107 | 0.034860 | 0.2057 | 0.8516 | 0.33 | 0.16 |
| LinearContext | execution_kl_matched | F_X_mean_log | 0.140837 | 0.010000 | 0.012813 | 0.018348 | 0.2284 | 0.7535 | 0.67 | 0.33 |
| LinearContext | execution_kl_matched | F_X_log_mean | 0.140837 | 0.010000 | 0.012813 | 0.018348 | 0.2284 | 0.7535 | 0.00 | 0.22 |
| LinearContext | execution_kl_matched | F_M_mean_log | 0.147370 | 0.010000 | 0.012633 | 0.022409 | 0.2284 | 0.8215 | 0.67 | 0.25 |
| LinearContext | execution_kl_matched | F_M_log_mean | 0.147370 | 0.010000 | 0.012633 | 0.022409 | 0.2284 | 0.8215 | 0.67 | 0.29 |
| LinearContext | execution_kl_matched | exact_U | 0.148256 | 0.010000 | 0.012392 | 0.027862 | 0.2386 | 0.8617 | 0.33 | 0.17 |
| LinearContext | execution_kl_matched | exact_Y | 0.148747 | 0.010000 | 0.012442 | 0.026719 | 0.2057 | 0.8516 | 0.33 | 0.16 |
| LinearSequence | raw | F_X_mean_log | 0.685216 | 0.005266 | 0.006551 | 0.014107 | 0.3175 | 0.4638 | 0.33 | 0.22 |
| LinearSequence | raw | F_X_log_mean | 0.819392 | 0.007012 | 0.008706 | 0.019140 | 0.3175 | 0.4638 | 0.00 | 0.22 |
| LinearSequence | raw | F_M_mean_log | 0.761220 | 0.005518 | 0.006639 | 0.019862 | 0.3175 | 0.6116 | 0.67 | 0.24 |
| LinearSequence | raw | F_M_log_mean | 0.918251 | 0.007946 | 0.009603 | 0.027630 | 0.3175 | 0.6116 | 0.33 | 0.26 |
| LinearSequence | raw | exact_U | 0.756658 | 0.004570 | 0.005403 | 0.018590 | 0.3369 | 0.7315 | 1.00 | 0.19 |
| LinearSequence | raw | exact_Y | 0.835484 | 0.005644 | 0.006677 | 0.022897 | 0.3137 | 0.7289 | 1.00 | 0.18 |
| LinearSequence | execution_kl_matched | F_X_mean_log | 0.958128 | 0.010000 | 0.012423 | 0.027153 | 0.3175 | 0.4638 | 0.33 | 0.22 |
| LinearSequence | execution_kl_matched | F_X_log_mean | 0.958128 | 0.010000 | 0.012423 | 0.027153 | 0.3175 | 0.4638 | 0.00 | 0.22 |
| LinearSequence | execution_kl_matched | F_M_mean_log | 1.052103 | 0.010000 | 0.012077 | 0.034950 | 0.3175 | 0.6116 | 0.67 | 0.24 |
| LinearSequence | execution_kl_matched | F_M_log_mean | 1.052103 | 0.010000 | 0.012077 | 0.034950 | 0.3175 | 0.6116 | 0.33 | 0.26 |
| LinearSequence | execution_kl_matched | exact_U | 1.067719 | 0.010000 | 0.011826 | 0.040627 | 0.3369 | 0.7315 | 1.00 | 0.19 |
| LinearSequence | execution_kl_matched | exact_Y | 1.073208 | 0.010000 | 0.011828 | 0.040569 | 0.3137 | 0.7289 | 1.00 | 0.18 |

## 神经独立样本

同一冻住的短预训练策略与 critic 产生优化批和四个独立批。真实任务交互和 posterior 生成秒数单列。梯度/ratio 的条件量为 U，独立块的标准误只刻画 Monte Carlo 不确定性。FM/FX 方向投影按 n=32、64、128、256、512 的独立样本块汇总。

- T1 joint_KL_M4 的训练批 surrogate 平均增益 0.0904，独立批为 0.0097。有 2/3 个经验训练界低于独立估计，有 0/3 个更新在独立估计中超过名义半径。
- T1 posterior_bound_M4 的训练批 surrogate 平均增益 0.0904，独立批为 0.0097。有 2/3 个经验训练界低于独立估计，有 0/3 个更新在独立估计中超过名义半径。
- T2 joint_KL_M4 的训练批 surrogate 平均增益 0.0888，独立批为 0.0014。有 2/3 个经验训练界低于独立估计，有 0/3 个更新在独立估计中超过名义半径。
- T2 posterior_bound_M4 的训练批 surrogate 平均增益 0.1279，独立批为 0.0029。有 2/3 个经验训练界低于独立估计，有 1/3 个更新在独立估计中超过名义半径。

以下偏差比较各样本块与同种子同方向的 512 样本汇总值。512 行按定义为零。

| 任务 | 方法 | 样本量 | 块数 | FX 平均绝对相对偏差 | FM 平均绝对相对偏差 |
| --- | --- | --- | --- | --- | --- |
| T1 | joint_KL_M4 | 32 | 48 | 22.4% | 28.1% |
| T1 | joint_KL_M4 | 64 | 24 | 12.7% | 15.8% |
| T1 | joint_KL_M4 | 128 | 12 | 9.3% | 10.1% |
| T1 | joint_KL_M4 | 256 | 6 | 7.2% | 4.6% |
| T1 | joint_KL_M4 | 512 | 3 | 0.0% | 0.0% |
| T1 | posterior_bound_M4 | 32 | 48 | 22.4% | 28.1% |
| T1 | posterior_bound_M4 | 64 | 24 | 12.7% | 15.8% |
| T1 | posterior_bound_M4 | 128 | 12 | 9.3% | 10.1% |
| T1 | posterior_bound_M4 | 256 | 6 | 7.2% | 4.6% |
| T1 | posterior_bound_M4 | 512 | 3 | 0.0% | 0.0% |
| T2 | joint_KL_M4 | 32 | 48 | 12.9% | 22.2% |
| T2 | joint_KL_M4 | 64 | 24 | 10.9% | 18.0% |
| T2 | joint_KL_M4 | 128 | 12 | 6.7% | 12.7% |
| T2 | joint_KL_M4 | 256 | 6 | 2.2% | 5.1% |
| T2 | joint_KL_M4 | 512 | 3 | 0.0% | 0.0% |
| T2 | posterior_bound_M4 | 32 | 48 | 12.9% | 22.2% |
| T2 | posterior_bound_M4 | 64 | 24 | 10.9% | 18.0% |
| T2 | posterior_bound_M4 | 128 | 12 | 6.7% | 12.7% |
| T2 | posterior_bound_M4 | 256 | 6 | 2.2% | 5.1% |
| T2 | posterior_bound_M4 | 512 | 3 | 0.0% | 0.0% |

## 代价和 critic 归因

v3 的 A3 Fisher/CG 占 T1/T2 总在线时间 81.2%/79.6%，posterior 与 setup 为 8.8%/8.1%，线搜索接受率均为 100%。v3.1 的对齐 critic 用两轮 64 样本 minibatch、0.5 MSE 系数、0.001 Adam 和 1.0 梯度范数裁剪。critic 消融严格限定半径 0.02。对齐方案预先确定，三个半径同三个 PPO 学习率有相同的开发候选数与种子数。

| 任务 | 方法 | 对齐减原版的开发 AUC | 配对胜场 |
| --- | --- | --- | --- |
| T1 | joint_KL_M1 | 0.00051 | 3/3 |
| T1 | joint_KL_M4 | 0.00044 | 3/3 |
| T1 | posterior_bound_M4 | 0.00041 | 2/3 |
| T2 | joint_KL_M1 | 0.18897 | 2/3 |
| T2 | joint_KL_M4 | 0.09582 | 1/3 |
| T2 | posterior_bound_M4 | -0.09472 | 1/3 |

| 任务 | 方法 | critic | 每更新 critic 步数 | Fisher/CG 占比 | posterior/setup 占比 | 线搜索接受率 |
| --- | --- | --- | --- | --- | --- | --- |
| T1 | joint_KL_M1 | original | 1.00 | 93.9% | 0.1% | 100.0% |
| T1 | joint_KL_M1 | ppo_aligned | 4.00 | 92.3% | 0.1% | 100.0% |
| T1 | joint_KL_M4 | original | 1.00 | 80.8% | 9.0% | 100.0% |
| T1 | joint_KL_M4 | ppo_aligned | 4.00 | 79.9% | 9.2% | 100.0% |
| T1 | posterior_bound_M4 | original | 1.00 | 81.0% | 9.1% | 100.0% |
| T1 | posterior_bound_M4 | ppo_aligned | 4.00 | 80.4% | 9.1% | 100.0% |
| T2 | joint_KL_M1 | original | 1.00 | 86.9% | 0.1% | 99.2% |
| T2 | joint_KL_M1 | ppo_aligned | 3.55 | 85.9% | 0.1% | 97.5% |
| T2 | joint_KL_M4 | original | 1.00 | 76.4% | 9.8% | 98.3% |
| T2 | joint_KL_M4 | ppo_aligned | 3.55 | 75.1% | 9.7% | 97.5% |
| T2 | posterior_bound_M4 | original | 1.00 | 77.4% | 9.9% | 99.2% |
| T2 | posterior_bound_M4 | ppo_aligned | 3.58 | 76.9% | 9.8% | 98.3% |

[逐批方向与数值](../../results/cpu_gate_v3_1/mechanism.json) · [独立样本及费用](../../results/cpu_gate_v3_1/independent_diagnostics.json) · [每步成本](../../results/cpu_gate_v3_1/cost_breakdown.csv) · [有限批 metric](../../results/cpu_gate_v3_1/metric_stability.csv)
