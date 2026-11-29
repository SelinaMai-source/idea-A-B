# PSR CPU gate v2 审查摘要

完成 **1186/1186** 个已尝试 run。累计训练 **102.95 分钟**。 主流程计时 **44.95 分钟**。 早期协议审计保留 86 条预备记录。协议状态为 **COMPLETE**。

研究决策 **REDESIGN_ESTIMATOR**。各阶段完成数为 combo 25, confirm 280, develop 620, hk 150, single 1, throughput 10, time 100。

- T1 候选 `shared_rank8` 相对 FPO 的等交互 AUC 改善为 0.0079，95% CI [0.0010, 0.0149]，Holm p 0.1507。
- T1 候选 `shared_rank8` 相对 FPO 的等时间 AUC 改善为 0.0115，95% CI [0.0094, 0.0136]，Holm p 0.0000。
- T2 候选 `guide_full` 相对 FPO 的等交互 AUC 改善为 -6.1888，95% CI [-7.2566, -5.1211]，Holm p 0.0000。
- T2 候选 `guide_full` 相对 FPO 的等时间 AUC 改善为 -6.3247，95% CI [-6.8945, -5.7549]，Holm p 0.0000。

| 任务 | 组合 | 单组件 A | 单组件 B | 候选数 M | 最佳单组件 AUC | 组合 AUC | 相对增益 | 时间倍数 | 配对胜出 | 判断 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1 | EF | shared_full | prior_pool_M4 | 4 | 0.0229 | 0.0228 | 0.4% | 1.1642 | 2 | REJECTED |
| T1 | GF | terminal_effect_M1 | prior_pool_M8 | 8 | — | — | — | — | — | GATED |
| T2 | EF | shared_full | prior_pool_M4 | 4 | 8.9075 | 8.9569 | 0.6% | 1.1557 | 2 | REJECTED |
| T2 | GF | terminal_effect_M1 | prior_pool_M8 | 8 | 8.9960 | 8.7601 | -2.6% | 1.0843 | 2 | REJECTED |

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

## 复现和复核

在子项目目录执行 `bash scripts/run_cpu_gate_v2.sh resume` 可继续锁定队列。执行 `bash scripts/run_cpu_gate_v2.sh report` 可从已保存的逐运行数据重建结果。

[结果](RESULTS.md) · [组件分析](COMPONENT_ANALYSIS.md) · [研究决策](RESEARCH_DECISION.md) · [Novelty audit](NOVELTY_AUDIT.md) · [运行清单](../../results/cpu_gate_v2/manifest.json) · [完整原始结果](../../results/cpu_gate_v2/)
