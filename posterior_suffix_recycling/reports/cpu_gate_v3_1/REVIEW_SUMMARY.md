# CPU gate v3.1 审查摘要

当前完成 223 个训练运行，含 14 个吞吐探针、126 个 A 开发运行、3 个 Pendulum 正对照、40 个 E 等交互、40 个 E 60 秒和 0 个 A 确认。 实测流水线墙钟 49.72 分钟。先验全计划估计 68.99 分钟。

| 判断 | 状态 |
| --- | --- |
| A | STOP_CURRENT_A |
| E | COMPONENT_ONLY |
| Pendulum | PASS_MINIMUM |
| novelty | NOT_ESTABLISHED |
| GPU | NO_GO |

- LinearContext 在执行 KL 0.01 下从 F_X 切换到 F_M 的精确回报增益差为 +0.006533。固定 Fisher 后两种约束得到同一校准方向和回报。exact Y 与 exact U 的回报增益差为 +0.000491。
- LinearSequence 在执行 KL 0.01 下从 F_X 切换到 F_M 的精确回报增益差为 +0.093975。固定 Fisher 后两种约束得到同一校准方向和回报。exact Y 与 exact U 的回报增益差为 +0.005489。

SB3 Gaussian PPO 的冻结最低门槛为首尾平均回报提升 50。在 131,072 交互下，三种子的平均提升为 850.11。 判据仅用于校准标准管线，v3.1 未开展 Pendulum 生成策略正式排名。

## 独立确认的 AUC

| 阶段 | 任务 | 指标 | 对照 | 候选均值 | 对照均值 | 配对差 | 95% CI | 胜场 | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| confirm_e | T2 | return_auc | terminal_only_exact | 11.3184 | 10.0920 | 1.2264 | [0.5497, 1.9030] | 10/10 | 0.01606 |
| confirm_e | T2 | return_auc | global_1 | 11.3184 | 10.4778 | 0.8406 | [-0.3121, 1.9933] | 6/10 | 0.1334 |
| confirm_e | T2 | return_auc | fpo_adapted | 11.3184 | 17.1579 | -5.8395 | [-7.2111, -4.4679] | 0/10 | 4.4e-05 |
| time_e | T2 | strict_causal_return_auc | terminal_only_exact | 16.5878 | 16.9452 | -0.3575 | [-0.7777, 0.0627] | 2/10 | 0.6049 |
| time_e | T2 | strict_causal_return_auc | global_1 | 16.5878 | 15.9252 | 0.6626 | [-0.6631, 1.9883] | 6/10 | 1 |
| time_e | T2 | strict_causal_return_auc | fpo_adapted | 16.5878 | 17.2583 | -0.6706 | [-0.9201, -0.4211] | 0/10 | 0.001653 |

## 审查入口

[机制分离](MECHANISM_SEPARATION.md) · [实测结果](RESULTS.md) · [新颖性](NOVELTY_AUDIT.md) · [研究决策](RESEARCH_DECISION.md)

[冻结协议](../../results/cpu_gate_v3_1/protocol_lock.json) · [逐种子数据](../../results/cpu_gate_v3_1/per_seed_results.csv) · [配对统计](../../results/cpu_gate_v3_1/paired_comparisons.json) · [失败及未运行](../../results/cpu_gate_v3_1/failed_or_not_run.csv)
