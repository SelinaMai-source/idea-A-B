# 研究决策

GPU pilot **NO_GO**。暂停本版 A3 的机器人晋级和 B 的 learned-gate 学习。保留精确 U/Y 对照及 C 的独立概率诊断。

| 判断 | 状态 |
| --- | --- |
| mathematical_correctness | PASS |
| mechanism_supported | SUPPORTED_IN_EXACT_TASKS |
| learning_advantage | NOT_SUPPORTED |
| compute_advantage | NOT_SUPPORTED |
| novelty_status | NOT_ESTABLISHED |
| robot_validation_status | NOT_RUN |
| gpu_pilot | NO_GO |
| route_B_gate | ORACLE_GATE_NOT_PRACTICAL |
| route_C | EXACT_SELECTION_BIAS_DIAGNOSTIC_ONLY |

## 路线 A、B 和 C

- LinearContext 的 terminal、exact U、exact Y、oracle gate 的 AUC 分别为 -0.7366、-0.6555、-0.6489、-0.6760。路线 A 相对最强 joint 约束的差值为 0.1110。Oracle gate 相对 unclipped 的差值为 -0.0136。
- LinearSequence 的 terminal、exact U、exact Y、oracle gate 的 AUC 分别为 -8.4300、-7.9076、-7.8940、-8.7296。路线 A 相对最强 joint 约束的差值为 0.1761。Oracle gate 相对 global_1 的差值为 -0.5275。
- T1 的 posterior_bound_M4 相对 joint_KL_M4 为 0.0007，2/3 个种子改善。开发晋级条件 通过。
- T2 的 posterior_bound_M4 相对 joint_KL_M4 为 0.1549，1/3 个种子改善。开发晋级条件 未通过。
- Pendulum-v1 的 posterior_bound_M4 相对 joint_KL_M4 为 1.1011，2/3 个种子改善。开发晋级条件 未通过。
- Pendulum 开发阶段最大平均首尾回报提升为 32.99，基础学习门槛为 50。正式阶段给所有入选方法同样的 32,768 次交互。

精确 Gaussian 任务中可度量实际执行 KL。神经实验的候选固定完整生成前缀 U，有限批 bound 没有提供逐次更新的严格 KL 保证。选择诊断中使用同一回报及选择器比较评分公式。

路线 B 的 oracle 对照决定 learned head 的使用范围。路线 C 保留为执行记录的概率诊断。

## 独立确认的证据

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

晋级要求在至少两类任务超过最接近的便宜对照。等时间成本、已有工作与机器人可验证性分别审查。

[状态和门控](../../results/cpu_gate_v3/decision.json) · [失败与未运行](../../results/cpu_gate_v3/failed_or_not_run.csv) · [结果](RESULTS.md)
