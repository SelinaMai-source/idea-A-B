# v3.1 研究决策

| 判断 | 状态 |
| --- | --- |
| A | STOP_CURRENT_A |
| E | COMPONENT_ONLY |
| Pendulum | PASS_MINIMUM |
| novelty | NOT_ESTABLISHED |
| GPU | NO_GO |

## 局部机制

- LinearContext 在执行 KL 0.01 下从 F_X 切换到 F_M 的精确回报增益差为 +0.006533。固定 Fisher 后两种约束得到同一校准方向和回报。exact Y 与 exact U 的回报增益差为 +0.000491。
- LinearSequence 在执行 KL 0.01 下从 F_X 切换到 F_M 的精确回报增益差为 +0.093975。固定 Fisher 后两种约束得到同一校准方向和回报。exact Y 与 exact U 的回报增益差为 +0.005489。

## A 的学习证据

开发筛选只确定是否允许确认。未越过便宜对照门槛时，停止当前 A 的扩展。阶段内用同候选 A2 控制约束形式，并保留 A1 和任务相关强论文对照。

- T1 半径 0.005 的 A3 配对 AUC 差为 terminal_only_exact -0.01978（0/3）、global_1 -0.01996（0/3）、flowdppo_adapted -0.01975（0/3）。
- T1 半径 0.02 的 A3 配对 AUC 差为 terminal_only_exact -0.01633（0/3）、global_1 -0.01651（0/3）、flowdppo_adapted -0.01630（0/3）。
- T1 半径 0.08 的 A3 配对 AUC 差为 terminal_only_exact -0.01090（0/3）、global_1 -0.01108（0/3）、flowdppo_adapted -0.01087（0/3）。
- T2 半径 0.005 的 A3 配对 AUC 差为 terminal_only_exact -0.93273（0/3）、global_1 -1.61526（0/3）、fpo_adapted -9.35242（0/3）。
- T2 半径 0.02 的 A3 配对 AUC 差为 terminal_only_exact -0.77208（1/3）、global_1 -1.45460（0/3）、fpo_adapted -9.19176（0/3）。
- T2 半径 0.08 的 A3 配对 AUC 差为 terminal_only_exact -0.32240（1/3）、global_1 -1.00492（0/3）、fpo_adapted -8.74208（0/3）。

## E 独立复核

等交互与严格时间是两个独立预注册比较族。只有在原协议下获得的配对证据才支持学习与计算优势。

| 阶段 | 任务 | 指标 | 对照 | 候选均值 | 对照均值 | 配对差 | 95% CI | 胜场 | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| confirm_e | T2 | return_auc | terminal_only_exact | 11.3184 | 10.0920 | 1.2264 | [0.5497, 1.9030] | 10/10 | 0.01606 |
| confirm_e | T2 | final_return | terminal_only_exact | 14.8956 | 13.1216 | 1.7740 | [0.9950, 2.5529] | 9/10 | 0.004211 |
| confirm_e | T2 | final_success | terminal_only_exact | 0.9672 | 0.8938 | 0.0734 | [0.0129, 0.1340] | 7/10 | 0.1136 |
| confirm_e | T2 | return_auc | global_1 | 11.3184 | 10.4778 | 0.8406 | [-0.3121, 1.9933] | 6/10 | 0.1334 |
| confirm_e | T2 | final_return | global_1 | 14.8956 | 13.2492 | 1.6464 | [0.2547, 3.0381] | 8/10 | 0.1136 |
| confirm_e | T2 | final_success | global_1 | 0.9672 | 0.8828 | 0.0844 | [0.0120, 0.1568] | 6/10 | 0.1136 |
| confirm_e | T2 | return_auc | fpo_adapted | 11.3184 | 17.1579 | -5.8395 | [-7.2111, -4.4679] | 0/10 | 4.4e-05 |
| confirm_e | T2 | final_return | fpo_adapted | 14.8956 | 18.1227 | -3.2271 | [-4.4934, -1.9608] | 0/10 | 0.002169 |
| confirm_e | T2 | final_success | fpo_adapted | 0.9672 | 1.0000 | -0.0328 | [-0.0663, 0.0007] | 0/10 | 0.1136 |
| time_e | T2 | strict_causal_return_auc | terminal_only_exact | 16.5878 | 16.9452 | -0.3575 | [-0.7777, 0.0627] | 2/10 | 0.6049 |
| time_e | T2 | deadline_return | terminal_only_exact | 18.1036 | 18.1144 | -0.0108 | [-0.0272, 0.0057] | 2/10 | 1 |
| time_e | T2 | deadline_success | terminal_only_exact | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] | 0/10 | 1 |
| time_e | T2 | strict_causal_return_auc | global_1 | 16.5878 | 15.9252 | 0.6626 | [-0.6631, 1.9883] | 6/10 | 1 |
| time_e | T2 | deadline_return | global_1 | 18.1036 | 17.7895 | 0.3141 | [-0.4255, 1.0537] | 2/10 | 1 |
| time_e | T2 | deadline_success | global_1 | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] | 0/10 | 1 |
| time_e | T2 | strict_causal_return_auc | fpo_adapted | 16.5878 | 17.2583 | -0.6706 | [-0.9201, -0.4211] | 0/10 | 0.001653 |
| time_e | T2 | deadline_return | fpo_adapted | 18.1036 | 18.1239 | -0.0203 | [-0.0389, -0.0017] | 0/10 | 0.2859 |
| time_e | T2 | deadline_success | fpo_adapted | 1.0000 | 1.0000 | 0.0000 | [0.0000, 0.0000] | 0/10 | 1 |

## Pendulum

SB3 Gaussian PPO 的冻结最低门槛为首尾平均回报提升 50。在 131,072 交互下，三种子的平均提升为 850.11。 判据仅用于校准标准管线，v3.1 未开展 Pendulum 生成策略正式排名。

## 晋级

GPU 保持 NO_GO。停止增加当前 A 的后验候选和半径搜索。若重设计 A，先在同执行 KL 下比较更低成本的 score 几何近似，再以终端 PPO 的实际训练秒数复核。E 保留为可独立评估的组件。Pendulum 的标准 Gaussian PPO 继续作为低成本正对照。

[冻结协议](../../results/cpu_gate_v3_1/protocol_lock.json) · [逐种子数据](../../results/cpu_gate_v3_1/per_seed_results.csv) · [配对统计](../../results/cpu_gate_v3_1/paired_comparisons.json) · [失败及未运行](../../results/cpu_gate_v3_1/failed_or_not_run.csv)
