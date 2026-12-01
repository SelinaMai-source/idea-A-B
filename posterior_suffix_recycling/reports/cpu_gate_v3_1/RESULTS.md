# v3.1 实际结果

当前完成 223 个训练运行，含 14 个吞吐探针、126 个 A 开发运行、3 个 Pendulum 正对照、40 个 E 等交互、40 个 E 60 秒和 0 个 A 确认。 实测流水线墙钟 49.72 分钟。先验全计划估计 68.99 分钟。

v3 的 T2 上 E 对 terminal、global_1、FPO 的探索性 AUC 差分别为 +1.357、+1.258、-4.987。v3.1 使用全新 seed、状态 RNG 和评价池独立复核。

## 正式配对统计

训练种子为配对单位。95% CI 为边际配对 t 区间。Holm 在每个冻结阶段的端点和对照中校正。胜场严格大于零。不同任务的回报各自报告。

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

## 等时间定义

60 秒主 AUC 在上一次可用评价结果到下一次完成评价之间使用左端值。最终回报和成功率使用截止前最后已完成更新的 actor 和较大的固定评价池。越过截止点的更新被回退。预热恢复初始训练状态，初始化、BC、评估和端到端时间各自记录。

| 阶段 | 任务 | 方法 | critic | LR | 半径 | n | AUC | 初始回报 | 最终回报 | 成功率 | 训练秒 | 交互 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| confirm_e | T2 | fpo_adapted | native | 0.001 | 0.02 | 10 | 17.1579 | 7.8818 | 18.1227 | 1.0000 | 13.76 | 32768 |
| confirm_e | T2 | global_1 | native | 0.001 | 0.02 | 10 | 10.4778 | 7.7170 | 13.2492 | 0.8828 | 7.28 | 32768 |
| confirm_e | T2 | shared_rank8 | native | 0.001 | 0.02 | 10 | 11.3184 | 7.7170 | 14.8956 | 0.9672 | 9.91 | 32768 |
| confirm_e | T2 | terminal_only_exact | native | 0.001 | 0.02 | 10 | 10.0920 | 7.7170 | 13.1216 | 0.8938 | 3.92 | 32768 |
| pendulum | Pendulum-v1 | sb3_gaussian_ppo | native | 0.001 | 0.02 | 3 | -448.5344 | -1138.5807 | -288.4712 | — | 33.64 | 131072 |
| time_e | T2 | fpo_adapted | native | 0.001 | 0.02 | 10 | 17.2583 | 7.8818 | 18.1239 | 1.0000 | 59.95 | 163180 |
| time_e | T2 | global_1 | native | 0.001 | 0.02 | 10 | 15.9252 | 7.7170 | 17.7895 | 1.0000 | 59.86 | 323300 |
| time_e | T2 | shared_rank8 | native | 0.001 | 0.02 | 10 | 16.5878 | 7.7170 | 18.1036 | 1.0000 | 59.98 | 261177 |
| time_e | T2 | terminal_only_exact | native | 0.001 | 0.02 | 10 | 16.9452 | 7.7170 | 18.1144 | 1.0000 | 59.99 | 615810 |

## A 开发信号

- T1 半径 0.005 的 A3 配对 AUC 差为 terminal_only_exact -0.01978（0/3）、global_1 -0.01996（0/3）、flowdppo_adapted -0.01975（0/3）。
- T1 半径 0.02 的 A3 配对 AUC 差为 terminal_only_exact -0.01633（0/3）、global_1 -0.01651（0/3）、flowdppo_adapted -0.01630（0/3）。
- T1 半径 0.08 的 A3 配对 AUC 差为 terminal_only_exact -0.01090（0/3）、global_1 -0.01108（0/3）、flowdppo_adapted -0.01087（0/3）。
- T2 半径 0.005 的 A3 配对 AUC 差为 terminal_only_exact -0.93273（0/3）、global_1 -1.61526（0/3）、fpo_adapted -9.35242（0/3）。
- T2 半径 0.02 的 A3 配对 AUC 差为 terminal_only_exact -0.77208（1/3）、global_1 -1.45460（0/3）、fpo_adapted -9.19176（0/3）。
- T2 半径 0.08 的 A3 配对 AUC 差为 terminal_only_exact -0.32240（1/3）、global_1 -1.00492（0/3）、fpo_adapted -8.74208（0/3）。

| 阶段 | 任务 | 方法 | critic | LR | 半径 | n | AUC | 初始回报 | 最终回报 | 成功率 | 训练秒 | 交互 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| critic | T1 | joint_KL_M1 | original | 0.001 | 0.02 | 3 | -0.0402 | -0.0463 | -0.0342 | — | 6.31 | 8192 |
| critic | T1 | joint_KL_M1 | ppo_aligned | 0.001 | 0.02 | 3 | -0.0397 | -0.0463 | -0.0334 | — | 6.43 | 8192 |
| critic | T1 | joint_KL_M4 | original | 0.001 | 0.02 | 3 | -0.0403 | -0.0463 | -0.0340 | — | 15.72 | 8192 |
| critic | T1 | joint_KL_M4 | ppo_aligned | 0.001 | 0.02 | 3 | -0.0398 | -0.0463 | -0.0334 | — | 15.67 | 8192 |
| critic | T1 | posterior_bound_M4 | original | 0.001 | 0.02 | 3 | -0.0392 | -0.0463 | -0.0319 | — | 16.48 | 8192 |
| critic | T1 | posterior_bound_M4 | ppo_aligned | 0.001 | 0.02 | 3 | -0.0388 | -0.0463 | -0.0314 | — | 16.48 | 8192 |
| critic | T2 | joint_KL_M1 | original | 0.001 | 0.02 | 3 | 7.7248 | 8.2404 | 7.8918 | 0.5547 | 4.10 | 8192 |
| critic | T2 | joint_KL_M1 | ppo_aligned | 0.001 | 0.02 | 3 | 7.9137 | 8.2404 | 8.2546 | 0.5755 | 4.22 | 8192 |
| critic | T2 | joint_KL_M4 | original | 0.001 | 0.02 | 3 | 7.8180 | 8.2404 | 8.9398 | 0.6224 | 9.98 | 8192 |
| critic | T2 | joint_KL_M4 | ppo_aligned | 0.001 | 0.02 | 3 | 7.9139 | 8.2404 | 8.7159 | 0.6146 | 10.29 | 8192 |
| critic | T2 | posterior_bound_M4 | original | 0.001 | 0.02 | 3 | 7.7285 | 8.2404 | 8.1995 | 0.5651 | 10.80 | 8192 |
| critic | T2 | posterior_bound_M4 | ppo_aligned | 0.001 | 0.02 | 3 | 7.6338 | 8.2404 | 9.0112 | 0.6302 | 10.82 | 8192 |
| radius | T1 | flowdppo_adapted | native | 0.0003 | 0.02 | 3 | -0.0282 | -0.0463 | -0.0168 | — | 1.11 | 8192 |
| radius | T1 | flowdppo_adapted | native | 0.001 | 0.02 | 3 | -0.0225 | -0.0463 | -0.0128 | — | 1.14 | 8192 |
| radius | T1 | flowdppo_adapted | native | 0.003 | 0.02 | 3 | -0.0257 | -0.0463 | -0.0161 | — | 1.13 | 8192 |
| radius | T1 | global_1 | native | 0.0003 | 0.02 | 3 | -0.0296 | -0.0463 | -0.0166 | — | 2.81 | 8192 |
| radius | T1 | global_1 | native | 0.001 | 0.02 | 3 | -0.0223 | -0.0463 | -0.0120 | — | 2.84 | 8192 |
| radius | T1 | global_1 | native | 0.003 | 0.02 | 3 | -0.0311 | -0.0463 | -0.0203 | — | 2.85 | 8192 |
| radius | T1 | joint_KL_M1 | ppo_aligned | 0.001 | 0.005 | 3 | -0.0427 | -0.0463 | -0.0392 | — | 9.17 | 8192 |
| radius | T1 | joint_KL_M1 | ppo_aligned | 0.001 | 0.08 | 3 | -0.0346 | -0.0463 | -0.0242 | — | 9.26 | 8192 |
| radius | T1 | joint_KL_M4 | ppo_aligned | 0.001 | 0.005 | 3 | -0.0430 | -0.0463 | -0.0395 | — | 20.23 | 8192 |
| radius | T1 | joint_KL_M4 | ppo_aligned | 0.001 | 0.08 | 3 | -0.0345 | -0.0463 | -0.0237 | — | 19.82 | 8192 |
| radius | T1 | posterior_bound_M4 | ppo_aligned | 0.001 | 0.005 | 3 | -0.0423 | -0.0463 | -0.0381 | — | 19.03 | 8192 |
| radius | T1 | posterior_bound_M4 | ppo_aligned | 0.001 | 0.08 | 3 | -0.0334 | -0.0463 | -0.0221 | — | 18.91 | 8192 |
| radius | T1 | terminal_only_exact | native | 0.0003 | 0.02 | 3 | -0.0304 | -0.0463 | -0.0179 | — | 1.32 | 8192 |
| radius | T1 | terminal_only_exact | native | 0.001 | 0.02 | 3 | -0.0225 | -0.0463 | -0.0124 | — | 1.30 | 8192 |
| radius | T1 | terminal_only_exact | native | 0.003 | 0.02 | 3 | -0.0309 | -0.0463 | -0.0213 | — | 1.29 | 8192 |
| radius | T2 | fpo_adapted | native | 0.0003 | 0.02 | 3 | 8.4885 | 7.8184 | 9.4366 | 0.6615 | 3.15 | 8192 |
| radius | T2 | fpo_adapted | native | 0.001 | 0.02 | 3 | 13.8119 | 7.8184 | 17.5142 | 1.0000 | 3.20 | 8192 |
| radius | T2 | fpo_adapted | native | 0.003 | 0.02 | 3 | 16.8256 | 7.8184 | 18.1396 | 1.0000 | 3.32 | 8192 |
| radius | T2 | global_1 | native | 0.0003 | 0.02 | 3 | 7.9124 | 8.2404 | 9.2317 | 0.6510 | 1.76 | 8192 |
| radius | T2 | global_1 | native | 0.001 | 0.02 | 3 | 8.0554 | 8.2404 | 9.3372 | 0.6510 | 1.77 | 8192 |
| radius | T2 | global_1 | native | 0.003 | 0.02 | 3 | 9.0884 | 8.2404 | 9.7467 | 0.6875 | 1.74 | 8192 |
| radius | T2 | joint_KL_M1 | ppo_aligned | 0.001 | 0.005 | 3 | 7.6710 | 8.2404 | 7.8166 | 0.5391 | 5.03 | 8192 |
| radius | T2 | joint_KL_M1 | ppo_aligned | 0.001 | 0.08 | 3 | 8.0114 | 8.2404 | 9.3455 | 0.6406 | 4.83 | 8192 |
| radius | T2 | joint_KL_M4 | ppo_aligned | 0.001 | 0.005 | 3 | 7.4309 | 8.2404 | 8.1835 | 0.5755 | 10.25 | 8192 |
| radius | T2 | joint_KL_M4 | ppo_aligned | 0.001 | 0.08 | 3 | 8.0250 | 8.2404 | 9.8011 | 0.6901 | 10.25 | 8192 |
| radius | T2 | posterior_bound_M4 | ppo_aligned | 0.001 | 0.005 | 3 | 7.4732 | 8.2404 | 8.5456 | 0.6016 | 10.75 | 8192 |
| radius | T2 | posterior_bound_M4 | ppo_aligned | 0.001 | 0.08 | 3 | 8.0835 | 8.2404 | 8.9059 | 0.6224 | 10.65 | 8192 |
| radius | T2 | terminal_only_exact | native | 0.0003 | 0.02 | 3 | 7.5671 | 8.2404 | 8.4901 | 0.5990 | 1.05 | 8192 |
| radius | T2 | terminal_only_exact | native | 0.001 | 0.02 | 3 | 8.1202 | 8.2404 | 8.3947 | 0.5938 | 1.05 | 8192 |
| radius | T2 | terminal_only_exact | native | 0.003 | 0.02 | 3 | 8.4059 | 8.2404 | 10.1901 | 0.7135 | 1.03 | 8192 |

## Pendulum 参照

SB3 Gaussian PPO 的冻结最低门槛为首尾平均回报提升 50。在 131,072 交互下，三种子的平均提升为 850.11。 判据仅用于校准标准管线，v3.1 未开展 Pendulum 生成策略正式排名。

[曲线](learning_curves.png) · [曲线数据](../../results/cpu_gate_v3_1/learning_curves.csv) · [耗时](../../results/cpu_gate_v3_1/timing.json)

[冻结协议](../../results/cpu_gate_v3_1/protocol_lock.json) · [逐种子数据](../../results/cpu_gate_v3_1/per_seed_results.csv) · [配对统计](../../results/cpu_gate_v3_1/paired_comparisons.json) · [失败及未运行](../../results/cpu_gate_v3_1/failed_or_not_run.csv)
