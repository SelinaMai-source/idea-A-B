# PSR CPU gate v3 结果

已完成 **603** 个有指纹运行。backend 2, confirm 260, develop 171, p1 126, throughput 4, time 40。 流水线累计实测墙钟 80.55 分钟，含中止与重跑。

旧快照诊断修复后，已配对 370 个修复前的完成运行。每个所比运行的固定交互学习曲线逐点相同。

AUC 为各任务的原始 return 曲线按预设交互或秒数归一化的积分。曲线阴影为种子均值的一个标准误。

## P0 数学与选择诊断

- c=3 时，M1 到 IID M8 在相同执行 KL 0.01 下的真实期望回报增益从 0.2896 增至 0.3564。IID M8 的 Fisher 第一坐标为 2.125，AR(1) .9 时为 7.959。
- 执行分布固定且 nuisance KL 为 64 时，IID M8 的 B_M 估计为 49.885（MC SE 0.019），总体下界仍为 43.007。
- Oracle gate + joint gradient 对精确 Y 梯度的配对均值差为 0.0050（MC SE 0.0184）。该联合梯度方差 141.121，普通 joint gate 方差 66.412，两者 gate 分歧率 37.28%。
- 解析 log density 与 log ratio 对独立 Gaussian 实现的最大绝对误差为 1.07e-14。固定 U 的 IID ratio RMSE 在 M1/M4/M8 分别为 0.6963、0.3672、0.2434。
- 选择反例的 naive prefix 比率均值为 0.75，完整增强和精确执行记录为 1。

## 精确目标与算法门槛

- LinearContext 的 terminal、exact U、exact Y、oracle gate 的 AUC 分别为 -0.7366、-0.6555、-0.6489、-0.6760。路线 A 相对最强 joint 约束的差值为 0.1110。Oracle gate 相对 unclipped 的差值为 -0.0136。
- LinearSequence 的 terminal、exact U、exact Y、oracle gate 的 AUC 分别为 -8.4300、-7.9076、-7.8940、-8.7296。路线 A 相对最强 joint 约束的差值为 0.1761。Oracle gate 相对 global_1 的差值为 -0.5275。
- T1 的 posterior_bound_M4 相对 joint_KL_M4 为 0.0007，2/3 个种子改善。开发晋级条件 通过。
- T2 的 posterior_bound_M4 相对 joint_KL_M4 为 0.1549，1/3 个种子改善。开发晋级条件 未通过。
- Pendulum-v1 的 posterior_bound_M4 相对 joint_KL_M4 为 1.1011，2/3 个种子改善。开发晋级条件 未通过。
- Pendulum 开发阶段最大平均首尾回报提升为 32.99，基础学习门槛为 50。正式阶段给所有入选方法同样的 32,768 次交互。

- LinearContext 半径 0.02 下，A2 和 A3 的平均真实执行 KL 为 0.003731 和 0.005447。A3 的有限批界有 24.0% 的更新低于精确 U-KL（先逐种子计算再平均）。
- LinearSequence 半径 0.02 下，A2 和 A3 的平均真实执行 KL 为 0.002655 和 0.004330。A3 的有限批界有 11.5% 的更新低于精确 U-KL（先逐种子计算再平均）。

## 正式交互与时间发现

- T1 等交互的最高均值来自 shared_rank8，Return-AUC -0.0146。 A3 为 -0.0237，terminal 为 -0.0150。 A3 与 terminal 的每种子平均训练时间为 88.71 秒和 5.79 秒。
- T2 等交互的最高均值来自 fpo_adapted，Return-AUC 17.2079。 A3 为 9.3043，terminal 为 10.8640。 A3 与 terminal 的每种子平均训练时间为 51.15 秒和 4.32 秒。
- Pendulum-v1 等交互的最高均值来自 terminal_only_exact，Return-AUC -1266.9379。 A3 为 -1272.7574，terminal 为 -1266.9379。 A3 与 terminal 的每种子平均训练时间为 47.39 秒和 4.49 秒。
- confirm Pendulum-v1 的 A3 对 global_1 配对差为 -0.0989，95% CI [-49.1582, 48.9603]，Holm p 1。
- confirm Pendulum-v1 的 A3 对 joint_KL_M1 配对差为 -0.7042，95% CI [-9.0302, 7.6217]，Holm p 1。
- confirm Pendulum-v1 的 A3 对 joint_KL_M4 配对差为 -4.2137，95% CI [-14.2378, 5.8104]，Holm p 1。
- confirm Pendulum-v1 的 A3 对 terminal_only_exact 配对差为 -5.8195，95% CI [-29.3257, 17.6867]，Holm p 1。
- confirm T1 的 A3 对 global_1 配对差为 -0.0090，95% CI [-0.0094, -0.0085]，Holm p 8.406e-11。
- confirm T1 的 A3 对 joint_KL_M1 配对差为 0.0021，95% CI [0.0017, 0.0025]，Holm p 4.397e-06。
- confirm T1 的 A3 对 joint_KL_M4 配对差为 0.0016，95% CI [0.0015, 0.0017]，Holm p 2.59e-09。
- confirm T1 的 A3 对 terminal_only_exact 配对差为 -0.0087，95% CI [-0.0092, -0.0082]，Holm p 1.173e-10。
- confirm T2 的 A3 对 global_1 配对差为 -1.6587，95% CI [-2.3335, -0.9839]，Holm p 0.001406。
- confirm T2 的 A3 对 joint_KL_M1 配对差为 0.1510，95% CI [-0.1253, 0.4273]，Holm p 0.495。
- confirm T2 的 A3 对 joint_KL_M4 配对差为 -0.0570，95% CI [-0.3721, 0.2582]，Holm p 0.6922。
- confirm T2 的 A3 对 terminal_only_exact 配对差为 -1.5597，95% CI [-2.4875, -0.6320]，Holm p 0.01259。
- time T1 的 A3 对 fpo_adapted 配对差为 -0.0095，95% CI [-0.0223, 0.0034]，Holm p 0.1304。
- time T1 的 A3 对 global_1 配对差为 -0.0179，95% CI [-0.0186, -0.0172]，Holm p 1.636e-12。
- time T1 的 A3 对 terminal_only_exact 配对差为 -0.0181，95% CI [-0.0188, -0.0175]，Holm p 1.368e-12。
- T1 实际 30 秒预算的最高 AUC 均值来自 terminal_only_exact。尾点来自预算后首个已完成 update，积分在共有截止点取已观测值的插值。

## 正式等交互

| 组 | 任务 | 方法 | LR | 半径 | n | Return AUC ↑ | 末值 | 初值 | 末值 success | 训练秒 | 交互 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| confirm | Pendulum-v1 | fpo_adapted | 0.0003 | 0.01 | 10 | -1284.6231 | -1301.6313 | -1256.7745 | — | 16.15 | 32768 |
| confirm | Pendulum-v1 | global_1 | 0.001 | 0.01 | 10 | -1272.6584 | -1287.4104 | -1272.3237 | — | 8.63 | 32768 |
| confirm | Pendulum-v1 | joint_KL_M1 | 0.001 | 0.02 | 10 | -1272.0531 | -1267.7390 | -1272.3237 | — | 18.86 | 32768 |
| confirm | Pendulum-v1 | joint_KL_M4 | 0.001 | 0.02 | 10 | -1268.5436 | -1266.2573 | -1272.3237 | — | 46.86 | 32768 |
| confirm | Pendulum-v1 | policyflow_adapted | 0.0003 | 0.01 | 10 | -1269.0940 | -1266.3517 | -1262.1909 | — | 5.08 | 32768 |
| confirm | Pendulum-v1 | posterior_bound_M4 | 0.001 | 0.02 | 10 | -1272.7574 | -1266.5634 | -1272.3237 | — | 47.39 | 32768 |
| confirm | Pendulum-v1 | shared_rank8 | 0.001 | 0.01 | 10 | -1272.7601 | -1295.0201 | -1272.3237 | — | 10.42 | 32768 |
| confirm | Pendulum-v1 | terminal_only_exact | 0.001 | 0.01 | 10 | -1266.9379 | -1283.7113 | -1272.3237 | — | 4.49 | 32768 |
| confirm | T1 | dppo_adapted | 0.001 | 0.01 | 10 | -0.0261 | -0.0202 | -0.0651 | — | 16.62 | 32768 |
| confirm | T1 | flowdppo_adapted | 0.001 | 0.01 | 10 | -0.0150 | -0.0120 | -0.0453 | — | 4.97 | 32768 |
| confirm | T1 | fpo_adapted | 0.0003 | 0.01 | 10 | -0.0255 | -0.0320 | -0.0502 | — | 26.42 | 32768 |
| confirm | T1 | global_1 | 0.001 | 0.01 | 10 | -0.0147 | -0.0119 | -0.0453 | — | 13.09 | 32768 |
| confirm | T1 | joint_KL_M1 | 0.001 | 0.02 | 10 | -0.0258 | -0.0126 | -0.0453 | — | 35.57 | 32768 |
| confirm | T1 | joint_KL_M4 | 0.001 | 0.02 | 10 | -0.0253 | -0.0124 | -0.0453 | — | 89.12 | 32768 |
| confirm | T1 | policyflow_adapted | 0.001 | 0.01 | 10 | -0.0215 | -0.0173 | -0.0652 | — | 4.82 | 32768 |
| confirm | T1 | posterior_bound_M4 | 0.001 | 0.02 | 10 | -0.0237 | -0.0115 | -0.0453 | — | 88.71 | 32768 |
| confirm | T1 | reinflow_adapted | 0.001 | 0.01 | 10 | -0.0219 | -0.0187 | -0.0665 | — | 8.03 | 32768 |
| confirm | T1 | shared_rank8 | 0.001 | 0.01 | 10 | -0.0146 | -0.0118 | -0.0453 | — | 18.69 | 32768 |
| confirm | T1 | terminal_only_exact | 0.001 | 0.01 | 10 | -0.0150 | -0.0118 | -0.0453 | — | 5.79 | 32768 |
| confirm | T2 | fpo_adapted | 0.001 | 0.01 | 10 | 17.2079 | 18.1181 | 8.4486 | 1.0000 | 17.09 | 32768 |
| confirm | T2 | global_1 | 0.001 | 0.01 | 10 | 10.9630 | 13.9274 | 8.8908 | 0.9352 | 8.46 | 32768 |
| confirm | T2 | joint_KL_M1 | 0.001 | 0.02 | 10 | 9.1532 | 9.5458 | 8.8908 | 0.6562 | 19.57 | 32768 |
| confirm | T2 | joint_KL_M4 | 0.001 | 0.02 | 10 | 9.3612 | 9.4866 | 8.8908 | 0.6547 | 50.66 | 32768 |
| confirm | T2 | posterior_bound_M4 | 0.001 | 0.02 | 10 | 9.3043 | 9.8806 | 8.8908 | 0.6797 | 51.15 | 32768 |
| confirm | T2 | shared_rank8 | 0.001 | 0.01 | 10 | 12.2207 | 15.7753 | 8.8908 | 0.9844 | 11.50 | 32768 |
| confirm | T2 | terminal_only_exact | 0.001 | 0.01 | 10 | 10.8640 | 13.2927 | 8.8908 | 0.8984 | 4.32 | 32768 |

## 等时间重训

| 组 | 任务 | 方法 | LR | 半径 | n | Return AUC ↑ | 末值 | 初值 | 末值 success | 训练秒 | 交互 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| time | T1 | fpo_adapted | 0.0003 | 0.01 | 10 | -0.0223 | -0.0255 | -0.0502 | — | 30.03 | 55910 |
| time | T1 | global_1 | 0.001 | 0.01 | 10 | -0.0138 | -0.0115 | -0.0453 | — | 30.02 | 117696 |
| time | T1 | posterior_bound_M4 | 0.001 | 0.02 | 10 | -0.0317 | -0.0196 | -0.0453 | — | 30.11 | 17459 |
| time | T1 | terminal_only_exact | 0.001 | 0.01 | 10 | -0.0136 | -0.0113 | -0.0453 | — | 30.01 | 298624 |

等时间范围为预注册 T1。所有方法独占单 worker。逐种子随机顺序、预热和评估分列。

T1 的 BC 训练耗时按共享 checkpoint 记在逐种子表，与初始化和 online update 分列。均值表中的训练秒数只含 online 部分。

## 预注册配对比较

以训练种子作配对，95% 区间为未做多重校正的配对 t 区间。双侧配对 t 检验的 p 值在每个任务和预算族内使用 Holm 校正。正差值有利于候选。末值和 success 配对区间见 JSON。

| 阶段 | 任务 | 候选 | 对照 | n | 配对 AUC 差 ↑ | 95% CI | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| confirm | Pendulum-v1 | posterior_bound_M4 | fpo_adapted | 10 | 11.8657 | [-24.1338, 47.8652] | 1 |
| confirm | Pendulum-v1 | posterior_bound_M4 | global_1 | 10 | -0.0989 | [-49.1582, 48.9603] | 1 |
| confirm | Pendulum-v1 | posterior_bound_M4 | joint_KL_M1 | 10 | -0.7042 | [-9.0302, 7.6217] | 1 |
| confirm | Pendulum-v1 | posterior_bound_M4 | joint_KL_M4 | 10 | -4.2137 | [-14.2378, 5.8104] | 1 |
| confirm | Pendulum-v1 | posterior_bound_M4 | policyflow_adapted | 10 | -3.6634 | [-39.6256, 32.2988] | 1 |
| confirm | Pendulum-v1 | posterior_bound_M4 | shared_rank8 | 10 | 0.0028 | [-33.6390, 33.6445] | 1 |
| confirm | Pendulum-v1 | posterior_bound_M4 | terminal_only_exact | 10 | -5.8195 | [-29.3257, 17.6867] | 1 |
| confirm | T1 | posterior_bound_M4 | dppo_adapted | 10 | 0.0025 | [0.0018, 0.0032] | 6.903e-05 |
| confirm | T1 | posterior_bound_M4 | flowdppo_adapted | 10 | -0.0087 | [-0.0091, -0.0083] | 2.605e-11 |
| confirm | T1 | posterior_bound_M4 | fpo_adapted | 10 | 0.0018 | [-0.0129, 0.0166] | 0.7861 |
| confirm | T1 | posterior_bound_M4 | global_1 | 10 | -0.0090 | [-0.0094, -0.0085] | 8.406e-11 |
| confirm | T1 | posterior_bound_M4 | joint_KL_M1 | 10 | 0.0021 | [0.0017, 0.0025] | 4.397e-06 |
| confirm | T1 | posterior_bound_M4 | joint_KL_M4 | 10 | 0.0016 | [0.0015, 0.0017] | 2.59e-09 |
| confirm | T1 | posterior_bound_M4 | policyflow_adapted | 10 | -0.0021 | [-0.0029, -0.0014] | 0.0001986 |
| confirm | T1 | posterior_bound_M4 | reinflow_adapted | 10 | -0.0018 | [-0.0023, -0.0013] | 6.903e-05 |
| confirm | T1 | posterior_bound_M4 | shared_rank8 | 10 | -0.0091 | [-0.0096, -0.0086] | 8.676e-11 |
| confirm | T1 | posterior_bound_M4 | terminal_only_exact | 10 | -0.0087 | [-0.0092, -0.0082] | 1.173e-10 |
| confirm | T2 | posterior_bound_M4 | fpo_adapted | 10 | -7.9037 | [-8.2572, -7.5501] | 1.393e-11 |
| confirm | T2 | posterior_bound_M4 | global_1 | 10 | -1.6587 | [-2.3335, -0.9839] | 0.001406 |
| confirm | T2 | posterior_bound_M4 | joint_KL_M1 | 10 | 0.1510 | [-0.1253, 0.4273] | 0.495 |
| confirm | T2 | posterior_bound_M4 | joint_KL_M4 | 10 | -0.0570 | [-0.3721, 0.2582] | 0.6922 |
| confirm | T2 | posterior_bound_M4 | shared_rank8 | 10 | -2.9164 | [-3.7608, -2.0721] | 0.0001335 |
| confirm | T2 | posterior_bound_M4 | terminal_only_exact | 10 | -1.5597 | [-2.4875, -0.6320] | 0.01259 |
| time | T1 | posterior_bound_M4 | fpo_adapted | 10 | -0.0095 | [-0.0223, 0.0034] | 0.1304 |
| time | T1 | posterior_bound_M4 | global_1 | 10 | -0.0179 | [-0.0186, -0.0172] | 1.636e-12 |
| time | T1 | posterior_bound_M4 | terminal_only_exact | 10 | -0.0181 | [-0.0188, -0.0175] | 1.368e-12 |

[逐种子](../../results/cpu_gate_v3/per_seed_results.csv) · [曲线原始值](../../results/cpu_gate_v3/learning_curves.csv) · [精确 KL 与线搜索](../../results/cpu_gate_v3/trust_calibration.csv) · [配对统计](../../results/cpu_gate_v3/paired_comparisons.json) · [计时](../../results/cpu_gate_v3/timing.json)

- [confirm_curves](confirm_curves.png)
- [p1_curves](p1_curves.png)
- [time_curves](time_curves.png)
