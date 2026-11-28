# CPU gate v1 审查摘要

**MECHANISM_SUPPORTED。停止把原 rho=.15/M4 作为默认方案，本轮不建议启动 GPU pilot。** 两个目标的解析比较没有触发改目标条件。保留 Gaussian full guide 和动作位置分块为后续低成本对照。

在 Apple M3 CPU 上重跑 scalar toy、6 组线性双 oracle、随机/BC 的非线性梯度筛选、两个组合和两份各 1000 步 BC。完成 108 个学习开发 run 与 110 个独立确认 run。已计量实验耗时 8.8 分钟，未计入改代码及未单独计时的启动开销。学习与机制主进程为 1 线程，复用的 toy/parity 脚本设为 4 线程。完整确认使用 91001–91010，T1 每 seed 8192 contexts、16384 个实际执行动作，T2 每 seed 8192 primitive steps。 [成本明细](../../results/cpu_gate_v1/timing.json)

## 学习结果

| 方法 | T1 regret AUC ↓ | T1 末尾 reward ↑ | T1 训练秒/seed | T2 回报 AUC ↑ | T2 末尾成功率 |
|---|---:|---:|---:|---:|---:|
| terminal_only_exact | 0.03147 | -0.01894 | 0.81961 | 9.06510 | 0.60000 |
| global_0.15 | 0.03136 | -0.01896 | 1.93602 | 8.97665 | 0.60625 |
| guide_full | 0.02951 | -0.01653 | 5.54547 | 9.02372 | 0.61250 |
| action_1 | 0.03046 | -0.01765 | 1.91938 | — | — |
| dppo_adapted | 0.04104 | -0.02774 | 2.48396 | — | — |
| reinflow_adapted | 0.03284 | -0.01917 | 1.24341 | — | — |
| fpo_adapted | 0.02948 | -0.02236 | 3.95738 | 9.49075 | 0.71562 |

Guide 对 terminal 的 T1 AUC 绝对改善为 +0.00196，相对为 6.2%。最强论文适配是 fpo_adapted，相对改善 -0.1%、绝对差 -0.00003。对 guide 有正向且通过 Holm 的基线为 terminal_only_exact, dppo_adapted, reinflow_adapted。项目门槛要求同时胜过 terminal 和三篇论文方法，并相对最强论文基线至少改善 10%。 [固定末尾结果与配对区间](RESULTS.md)

原 PSR 对 terminal 的 T1 配对 AUC 差为 +0.00011（正值有利于 PSR）。10 个 seed 条件于同一份家族 BC，初始回报因采样器而不同。特别是 FPO 初始与最终是其自己的 ODE 策略，DPPO 使用 diffusion BC。T2 从零训练且奖励只由上游环境给出。T1 最优环境回报为 0，固定探索噪声限制了随机策略能达到的值。

Guide 的 T1 训练时间约为 terminal 的 6.77 倍。正式等时追加训练为 NOT_RUN。共同时间覆盖区间只用已观测曲线内插，因此即便固定交互下占优，也没有足够证据宣称 wall-clock 更优。 [时间与交互曲线](learning.png)

## 组件和改善空间

| 组件 | 随机网络方差改善 | BC 网络方差改善 | BC 接受率 | BC RMS 移动 |
|---|---:|---:|---:|---:|
| global_0.15 | -0.34% | -0.00% | 91.84% | 0.0846 |
| global_1 | 37.47% | 21.00% | 52.78% | 0.4696 |
| action_1 | 26.31% | 15.18% | 64.06% | 0.4019 |
| guide_full | 41.00% | 27.24% | 70.49% | 0.5076 |
| guide_diag | 40.58% | 26.60% | 69.44% | 0.5021 |
| global_hard | 7.12% | 7.44% | 76.22% | 0.1909 |
| global_soft | 7.98% | 6.94% | 76.22% | 0.1907 |

原 PSR 在 scalar toy 的 M4 方差 2.96382，M1 为 2.99098。非线性 BC 上接受率仍高但移动小，梯度方差几乎不变。更大位移的 global rho=1、action-block 与 guide 均改善了方差，主要信号指向短链混合。高接受率和小移动可以同时出现，因此也不能用 acceptance 单独作为筛选指标。

在四个非零耦合设定，partial oracle 改善 73.8%–99.4%，final oracle 改善 97.3%–100.0%。D 有 0 个设置命中触发线，低于所需的 2 个，保留解析 probe 与桥正确性结果。本结论只适用于登记的生成链和两个漂移方向。线性 full guide 接受率最大误差 5.2e-14，非线性接受率和成本均更差。

![双 oracle 和非线性机制结果](mechanism.png)

Soft-fork 只在配对 hard-fork 的 Bernoulli 随机性上有条件方差保证。BC 实测这对方法的总方差有轻微反转，192 个独立外层 draw 的有限样本无法据此否定条件恒等式。两组组合的开发 AUC 都未达到与最佳组成组件的 1% 收益要求。有限 clipped surrogate 的 value 与 gradient gap 已分别报告，协方差改善本身不能推出学习改善。

BC 网络的 M2/M8 协方差 trace，guide 为 34.40/26.25，action-block 为 35.73/29.25。M4 保持为学习配置，M2/M8 仅做机制检查。全局 rho=1 有独立机制收益，限于三个不同组件路线的名额，本轮没有把它加入学习筛选。

在线性 c=.2/shared、joint KL=.1 时，terminal 的 clip 激活率 64.1%，guide 为 44.9%。guide 对 partial oracle 的 clipped-gradient 均差为 -1.825（MC SE 0.141），说明近乎准确的 posterior 仍不会消除有限 M 的 clipping 偏差。

- A_C_soft 淘汰，开发 AUC 0.04443，对应 hard 为 0.04419，最佳组成 action_1 为 0.04442。
- B_C_soft 淘汰，开发 AUC 0.04312，对应 hard 为 0.04312，最佳组成 guide_full 为 0.04277。

## 正确性、边界和研究决策

回归在 255 步、完成 4 个 optimizer updates 后中断。后续 minibatch 最大 |log ratio| 为 0.162。actor、critic、两套 Adam、RNG、环境状态均与连续运行逐项一致，rollout old snapshot 指纹逐个不同。逐动作成功累计、FPO 诊断标签、density 缓存和官方 core parity 均已验证。

按预设 2 个绝对回报 AUC 的 margin，T2 guide 非劣判断为 {'terminal_only_exact': True, 'global_0.15': True, 'fpo_adapted': True}。配对区间用 10 个训练 seed 计算。

改进混合确实减少梯度噪声，但实际训练收益、算力成本和不同采样器的初始化差异都影响结果。已有实现问题已修复，仍无法排除小任务超参数、训练预算或其他环境因素影响。CPU gate 提供的是小任务比较，机器人 baseline 优越性为 NOT_TESTED。

Gaussian guidance、block pCN 和接受权重都属于已知方法。最接近的工作已明确讨论条件路径估计和真实 rollout anchor。可继续探索的具体问题是执行结构何时允许按实际成本缩减 latent nuisance，以及它能否在独立任务上改善学习。当前组合只提供已知方法迁移的证据。后续优先设计持平计算的小任务检验，并保留 terminal-only 作为主要对照。 [新颖性审计](NOVELTY_AUDIT.md)

[完整表与评估曲线](RESULTS.md) · [冻结协议](../../results/cpu_gate_v1/protocol_lock.json) · [运行及跳过状态](../../results/cpu_gate_v1/failed_and_skipped_runs.csv)
