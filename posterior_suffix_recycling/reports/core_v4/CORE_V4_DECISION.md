# Core v4 决策

累计 CPU 流水线实测 23.93 分钟，先验投影 35.55 分钟。共完成 819 个有指纹的配置。历史 v3.1 仍指向 4d9118845d3dff7da16949c41ee2d71e33f70924。

| 路线 | 证据 | 决定 |
| --- | --- | --- |
| transport_ratio | LEARNING_SIGNAL | STOP |
| interruption_probe | MECHANISM_ONLY | STOP |
| bundle_replay | LEARNING_SIGNAL | STOP |

GPU 状态为 **NO_GO**。完整 GPU 和机器人试验均为 NOT_RUN。

R1 的耦合反例使 full transport 的方差升到 53.5982。不可忽略非线性耦合下的路径反向传播。R2 反例 completion-only 为 +0.6，整个 episode 的正确目标和序列 DR 均为 −1。R3 的 K=2/B=4 实际 SGD 在 (2,2) 成功，uniform 同样可成功。独立 256 条非线性路径上的 partial 比率方差由 0.0351 降至 0.0127，裁剪梯度方差由 0.4112 降至 0.2065。 [诊断](../../results/core_v4/independent_transport_mc.json)

开发选择得到 R1 partial、R2 固定 K=1、R3 简单对照 structural_coverage。T1/T2 只在开发中使用。留出结构的吞吐探针使用独立 profile seed，只用于成本估计。确认 seed 与评价池不进入选择。

## 独立 AUC 对照

| 路线 | 结构 | 预算 | 候选 | 对照 | 指标 | 候选均值 | 对照均值 | 配对差 | 95% CI | 胜场 | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| transport_ratio | heldout_coupling | confirm | partial | identity | auc | -1.0945 | -1.0943 | -0.0003 | [-0.0008, 0.0003] | 3/10 | 1 |
| transport_ratio | heldout_coupling | confirm | partial | fpo_adapted | auc | -1.0945 | -0.7473 | -0.3473 | [-0.3705, -0.3240] | 0/10 | 6.093e-10 |
| transport_ratio | heldout_coupling | timed | partial | identity | auc | -1.0758 | -1.0740 | -0.0018 | [-0.0047, 0.0011] | 3/10 | 0.3825 |
| transport_ratio | heldout_coupling | timed | partial | fpo_adapted | auc | -1.0758 | -0.6854 | -0.3904 | [-0.4267, -0.3542] | 0/10 | 1.111e-08 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | one_step | auc | 11.3745 | 13.8294 | -2.4549 | [-2.6364, -2.2734] | 0/10 | 3.125e-09 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | optimized_q | auc | 11.3745 | 13.1794 | -1.8049 | [-2.0323, -1.5775] | 0/10 | 2.582e-07 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | best_fixed | auc | 11.3745 | 14.5130 | -3.1385 | [-3.3305, -2.9466] | 0/10 | 6.126e-10 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | one_step | auc | 10.9424 | 14.3068 | -3.3645 | [-3.6641, -3.0648] | 0/10 | 1.532e-08 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | optimized_q | auc | 10.9424 | 13.7533 | -2.8109 | [-3.1227, -2.4991] | 0/10 | 8.412e-08 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | best_fixed | auc | 10.9424 | 14.5130 | -3.5707 | [-3.8591, -3.2822] | 0/10 | 6.889e-09 |
| bundle_replay | unseen_recovery | confirm | bundle | structural_coverage | auc | 0.6616 | 0.3566 | 0.3050 | [0.2185, 0.3916] | 10/10 | 0.0003417 |
| bundle_replay | unseen_recovery | confirm | bundle | probe_balanced | auc | 0.6616 | 0.3425 | 0.3191 | [0.2051, 0.4330] | 10/10 | 0.001895 |
| bundle_replay | unseen_recovery | confirm | bundle | lowest_success | auc | 0.6616 | 0.4569 | 0.2047 | [0.1044, 0.3050] | 10/10 | 0.01512 |
| bundle_replay | unseen_recovery | confirm | bundle | local_progress | auc | 0.6616 | 0.5694 | 0.0922 | [0.0428, 0.1417] | 8/10 | 0.02475 |
| bundle_replay | unseen_shift | confirm | bundle | structural_coverage | auc | 0.4659 | 0.3351 | 0.1308 | [0.0237, 0.2379] | 8/10 | 0.1102 |
| bundle_replay | unseen_shift | confirm | bundle | probe_balanced | auc | 0.4659 | 0.3192 | 0.1467 | [0.0105, 0.2828] | 8/10 | 0.1501 |
| bundle_replay | unseen_shift | confirm | bundle | lowest_success | auc | 0.4659 | 0.6343 | -0.1684 | [-0.2433, -0.0936] | 0/10 | 0.0085 |
| bundle_replay | unseen_shift | confirm | bundle | local_progress | auc | 0.4659 | 0.5744 | -0.1085 | [-0.1702, -0.0468] | 1/10 | 0.02885 |
| bundle_replay | unseen_recovery | timed | bundle | structural_coverage | auc | 0.7774 | 0.2523 | 0.5252 | [0.4473, 0.6030] | 10/10 | 1.46e-06 |
| bundle_replay | unseen_recovery | timed | bundle | probe_balanced | auc | 0.7774 | 0.2627 | 0.5147 | [0.4380, 0.5914] | 10/10 | 1.46e-06 |
| bundle_replay | unseen_recovery | timed | bundle | lowest_success | auc | 0.7774 | 0.7006 | 0.0768 | [0.0204, 0.1332] | 8/10 | 0.105 |
| bundle_replay | unseen_recovery | timed | bundle | local_progress | auc | 0.7774 | 0.7777 | -0.0003 | [-0.0009, 0.0004] | 3/10 | 0.8187 |
| bundle_replay | unseen_shift | timed | bundle | structural_coverage | auc | 0.7360 | 0.2691 | 0.4668 | [0.3732, 0.5605] | 10/10 | 1.694e-05 |
| bundle_replay | unseen_shift | timed | bundle | probe_balanced | auc | 0.7360 | 0.2389 | 0.4971 | [0.4333, 0.5608] | 10/10 | 4.398e-07 |
| bundle_replay | unseen_shift | timed | bundle | lowest_success | auc | 0.7360 | 0.7116 | 0.0244 | [-0.0095, 0.0584] | 8/10 | 0.6231 |
| bundle_replay | unseen_shift | timed | bundle | local_progress | auc | 0.7360 | 0.7312 | 0.0048 | [-0.0009, 0.0105] | 7/10 | 0.6231 |

## 解释与停止条件

R1 晋级要求在同一留出结构和两个预算超过 identity、terminal、global 与 FPO。R2 要求包含采集开销后胜过一步 Q、适用的 Retrace 及选出的固定 K。R3 要求在同一留出结构和两个预算胜过同 probe 预算均衡、最弱阶段优先、局部进步及强简单对照。局部机制、通过的学习对照与机器人验证各自记录。未通过的当前方案停止扩展。

[假设登记](hypothesis_registry.md) · [文献与代码](literature_and_code_audit.md) · [GPU 准备](GPU_PILOT.md) · [全文结果](RESULTS.md)

[预注册](../../results/core_v4/protocol_lock.json) · [确认锁](../../results/core_v4/confirmation_lock.json) · [逐种子](../../results/core_v4/per_seed_results.csv) · [配对数据](../../results/core_v4/paired_comparisons.json) · [曲线](core_v4_curves.png) · [未运行与失败](../../results/core_v4/failed_or_not_run.csv)
