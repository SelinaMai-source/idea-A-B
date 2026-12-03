# PSR 实验进展

每次新增调查追加一行，历史条目引用对应版本的冻结结果。

| 版本 | 假设 | 文献依据 | 代码变化 | 任务 | Baseline | 指标 | 结果 | 下一步 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v2 | 重用未执行 suffix 可减少 path score 噪声并提高学习效率 | marginal policy gradients、likelihood-informed MCMC、BR-SNIS | 共享 guide、posterior anchor pool、执行效果密度 | T1、T2 | terminal、global_1、DPPO、ReinFlow、FPO | AUC、末尾成功率、固定时间 AUC | 独立确认支持 T1 的有限收益，计算和跨任务门槛未过 | 检验精确目标与代价更低的可归因更新 |
| v3 | 多候选执行前缀 KL 界能改善相同候选 score 的更新，边缘 gate 可能改善 terminal PPO | IWAE、TruDi、边缘策略梯度、ROLR/RASCAL、PPO hinge | 精确 U/Y 评分、CG 与回退、cross-fitted head、执行记录枚举、两个 pinned adapter | LinearContext、LinearSequence、T1、T2、Pendulum-v1 | terminal、global_1、A1/A2、shared rank8、DPPO、ReinFlow、FPO、PolicyFlow、Flow-DPPO | 固定交互和 30 秒学习 AUC、末值、执行 KL、计时 | T1 A3 对 A2 的 AUC 差 +0.00159，30 秒 A3 对 terminal 差 −0.01813。B 的 oracle 门槛未过。C 的精确执行记录比率均值为 1。 [正式结果](cpu_gate_v3/RESULTS.md) | 暂停机器人晋级和 learned gate，保留精确校准与选择诊断 |
| v3.1 | 分开检验 A 的 Fisher、约束、critic 和半径，独立确认 E，校准 Pendulum | TruDi、RFM、DBPO、CAPG、SB3 Gaussian PPO | 同执行 KL 析因、共享 BC 文件锁、critic 对齐、严格 60 秒截止 | LinearContext、LinearSequence、T1、T2、Pendulum-v1 | A1/A2、terminal、global_1、FPO、Flow-DPPO、SB3 | 真执行 KL 与期望回报、等交互及严格等时间 AUC、末值和成功率 | 同执行 KL 下 F_M 相对 F_X 在两任务改善。校准后 A3 仍输给便宜对照。E 等交互对 terminal +1.226，时间优势未获支持。Pendulum 正对照平均 +850.11。 [正式结果](cpu_gate_v3_1/RESULTS.md) | STOP_CURRENT_A、COMPONENT_ONLY、GPU NO_GO |
| core_v4 | 分别检验固定执行前缀搬运、付费 reactive stopping 探针和互补 replay 预算 | OHR、GenPO++、DR、off-policy termination、SEAR、DQC、DataMIL、SIEVE | 固定 U 三角运输、边际承诺 propensity、带费用的克隆曲线与 DP | T1/T2 开发，留出耦合、H16 contact、入口偏移及恢复支路 | terminal/global/FPO adapted、固定 K/一步 TD/Retrace、结构覆盖/均衡/最弱阶段/局部进步 | 固定交互或总成本与真实时间 AUC、末值、生成调用与 clone/reset | R1 5 秒只对 global 确认收益。R2 两种优化学习器均未超过一步 TD 或固定 K。R3 恢复支路等成本对局部进步 +0.092，3 秒优势未获支持。 [结果](core_v4/RESULTS.md) | 保留局部证据，三路 STOP，GPU NO_GO |
| core_v5 | 付费有限更新能否修正代理排序并增加固定总时间成功 | Aioli、DataMIL、CUPID、TUCO、CCDS、Multi-Fidelity BAI、ILID | 共享 BC-RNN、配对 reset、按需计费的 probe、分组 metagrad 适配 | 历史 R3 回放与三个 LIBERO-Goal 任务 | 均匀、质量筛选均匀、局部进步、Aioli-success adapted、DataMIL-group-meta adapted | 排序一致性、真实成功、固定总时间 AUC | 历史均衡移除 DP 后两场景 AUC +0.03894 / +0.09585。CPU 共享模型到 1,500 步成功率 3/12。独立训练重复与同总时间结果缺失。 [数据与分析](core_v5/DECISION.md) | GPU_NOT_RUN、H1–H3 未确认 |
