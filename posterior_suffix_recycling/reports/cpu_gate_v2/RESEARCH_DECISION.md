# 研究决策

**REDESIGN_ESTIMATOR**

- T1 候选 `shared_rank8` 相对 FPO 的等交互 AUC 改善为 0.0079，95% CI [0.0010, 0.0149]，Holm p 0.1507。
- T1 候选 `shared_rank8` 相对 FPO 的等时间 AUC 改善为 0.0115，95% CI [0.0094, 0.0136]，Holm p 0.0000。
- T2 候选 `guide_full` 相对 FPO 的等交互 AUC 改善为 -6.1888，95% CI [-7.2566, -5.1211]，Holm p 0.0000。
- T2 候选 `guide_full` 相对 FPO 的等时间 AUC 改善为 -6.3247，95% CI [-6.8945, -5.7549]，Holm p 0.0000。

- T1 在 5 秒内，Terminal 平均执行 50918 个计价交互，shared_rank8 平均执行 14554 个。
- T2 在 3 秒内，Terminal 平均执行 38888 个计价交互，guide_full 平均执行 8100 个。

- T1 协议 A 中，shared_rank8 相对 Terminal 的 Regret-AUC 改善为 2.6%（Holm p 0.0013）。相对 global_1 与 full guide 的配对差分别为 0.000161 和 0.000004，Holm p 分别为 0.1507 和 0.9577。
- T1 协议 B 中，shared_rank8 相对 Terminal 的 Regret-AUC 改善为 2.4%（Holm p 0.0055）。相对 global_1 与 full guide 的配对差分别为 0.000124 和 -0.000044，Holm p 分别为 0.2879 和 0.2926。
- T1 等时间相对 Terminal 的 Regret-AUC 配对改善为 -0.003429，95% CI [-0.0039, -0.0030]。低成本控制的优势约束了共享 guide 的投入价值。
- T2 中，G 的等交互 Return-AUC 差在论文协议为 1.787，95% CI [1.1784, 2.3948]。共同 LR 的机制协议差值为 0.192，95% CI [-0.2568, 0.6416]。可归因于评分变更的证据仍不确定。
- T1 等时间 global_1 相对 full guide 的 AUC 改善为 0.0070，95% CI [0.0060, 0.0081]，Holm p 0.0000。
- T2 等时间 global_1 相对 full guide 的 AUC 改善为 0.6671，95% CI [0.1520, 1.1822]，Holm p 0.0335。

正式门槛为 T1 相对最强论文 baseline 至少 10.0% 的 Regret-AUC 改善，同时胜过 terminal/global_1，并要求 T2 配对非劣和真实等时间证据。

| 主张 | 证据 | 反证或限制 | 统计 | 判断 | 位置 |
| --- | --- | --- | --- | --- | --- |
| implementation_correctness | 解析 identities、端到端 parity、bitwise resume 与缓存拒绝 | 当前覆盖两种 CPU 任务 | 工程断言 | SUPPORTED | [数据](../../results/cpu_gate_v2/correctness.json) |
| mechanism_evidence | BC 策略 full-gradient covariance 与独立 outer draws | 有限状态 raw 参考有 MC 不确定性 | H/K 对照与配对 SE | SUPPORTED | [数据](../../results/cpu_gate_v2/component_screen.csv) |
| execution_specific_evidence | K=H 时 raw suffix 估计器退化 | 中间生成路径与动作效果可能仍有影响 | K1、K2、K4 | SUPPORTED | [数据](../../results/cpu_gate_v2/component_screen.csv) |
| robot_baseline_superiority | CPU 工作范围 | 缺少机器人完整训练 | 未测试 | NOT_TESTED | [数据](../../results/cpu_gate_v2/manifest.json) |
| learning_superiority_over_terminal | 独立确认 AUC | 主差值可能很小或反向 | 配对区间与 Holm | SUPPORTED | [数据](../../results/cpu_gate_v2/paired_comparisons.json) |
| learning_superiority_over_global_1 | 独立确认 AUC | 主差值可能很小或反向 | 配对区间与 Holm | INCONCLUSIVE | [数据](../../results/cpu_gate_v2/paired_comparisons.json) |
| learning_superiority_over_DPPO | 独立确认 AUC | 主差值可能很小或反向 | 配对区间与 Holm | SUPPORTED | [数据](../../results/cpu_gate_v2/paired_comparisons.json) |
| learning_superiority_over_ReinFlow | 独立确认 AUC | 主差值可能很小或反向 | 配对区间与 Holm | SUPPORTED | [数据](../../results/cpu_gate_v2/paired_comparisons.json) |
| learning_superiority_over_FPO | 独立确认 AUC | 主差值可能很小或反向 | 配对区间与 Holm | INCONCLUSIVE | [数据](../../results/cpu_gate_v2/paired_comparisons.json) |
| interaction_efficiency | 真实 32768 交互 AUC | 需要同时超过最强论文 baseline 和便宜严格对照 | 配对区间与 Holm | INCONCLUSIVE | [数据](../../results/cpu_gate_v2/paired_comparisons.json) |
| cross_task_generalization | T2 FPO 对照 | 样本区间可能跨越非劣界 | 0.5 AUC 和 5pp margin | NOT_SUPPORTED | [数据](../../results/cpu_gate_v2/paired_comparisons.json) |
| compute_efficiency | 真实固定秒数重复训练 | 慢方法通过更少 updates 消耗相同时间 | 配对区间与 Holm | NOT_SUPPORTED | [数据](../../results/cpu_gate_v2/time_matched_results.csv) |
| novelty_and_research_value | 执行前缀的 nuisance 假设 | E/F/G 核心工具均有文献先例 | 既有工作与实际性能 | NOT_SUPPORTED | [数据](../../reports/cpu_gate_v2/NOVELTY_AUDIT.md) |

Novelty 状态为 **NOT_ESTABLISHED**，机器人 baseline 状态为 **NOT_TESTED**。解析反例确立了 nuisance clipping 的可能性。是否存在稳定且有实用价值的训练改善由正式种子判断。

[完整判断证据](../../results/cpu_gate_v2/decision.json) · [统计表](RESULTS.md) · [近邻工作](NOVELTY_AUDIT.md)
