# Core v4 实测结果

累计 CPU 流水线实测 23.93 分钟，先验投影 35.55 分钟。共完成 819 个有指纹的配置。历史 v3.1 仍指向 4d9118845d3dff7da16949c41ee2d71e33f70924。

| 阶段 | 完成 |
| --- | --- |
| confirm | 230 |
| develop | 345 |
| profile | 14 |
| timed | 230 |

开发选择得到 R1 partial、R2 固定 K=1、R3 简单对照 structural_coverage。T1/T2 只在开发中使用。留出结构的吞吐探针使用独立 profile seed，只用于成本估计。确认 seed 与评价池不进入选择。

配对单位为完整的 10 个训练种子。95% CI 为边际配对 t 区间，同路线与同预算族中跨结构、对照和端点用 Holm 校正。严格时间 AUC 左端保持，越过截止的更新回退。评估、预热、初始化和端到端耗时分别提供。R1/R2 的成本为实际任务交互。R3 的横轴为 SGD 更新、clone 更新、实际 probe 步和重置次数的等单位和，不足一轮的预算保留未花。不同路线和不同任务的回报独立报告。

## 正式配对

| 路线 | 结构 | 预算 | 候选 | 对照 | 指标 | 候选均值 | 对照均值 | 配对差 | 95% CI | 胜场 | Holm p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| transport_ratio | heldout_coupling | confirm | partial | terminal_only_exact | auc | -1.0945 | -1.0943 | -0.0003 | [-0.0008, 0.0003] | 3/10 | 1 |
| transport_ratio | heldout_coupling | confirm | partial | terminal_only_exact | final_return | -1.0901 | -1.0896 | -0.0004 | [-0.0011, 0.0002] | 2/10 | 1 |
| transport_ratio | heldout_coupling | confirm | partial | global_1 | auc | -1.0945 | -1.0943 | -0.0003 | [-0.0008, 0.0003] | 3/10 | 1 |
| transport_ratio | heldout_coupling | confirm | partial | global_1 | final_return | -1.0901 | -1.0896 | -0.0004 | [-0.0011, 0.0002] | 2/10 | 1 |
| transport_ratio | heldout_coupling | confirm | partial | identity | auc | -1.0945 | -1.0943 | -0.0003 | [-0.0008, 0.0003] | 3/10 | 1 |
| transport_ratio | heldout_coupling | confirm | partial | identity | final_return | -1.0901 | -1.0896 | -0.0004 | [-0.0011, 0.0002] | 2/10 | 1 |
| transport_ratio | heldout_coupling | confirm | partial | fpo_adapted | auc | -1.0945 | -0.7473 | -0.3473 | [-0.3705, -0.3240] | 0/10 | 6.093e-10 |
| transport_ratio | heldout_coupling | confirm | partial | fpo_adapted | final_return | -1.0901 | -0.4426 | -0.6474 | [-0.6776, -0.6173] | 0/10 | 2.664e-11 |
| transport_ratio | heldout_coupling | timed | partial | terminal_only_exact | auc | -1.0758 | -1.0748 | -0.0010 | [-0.0045, 0.0025] | 3/10 | 0.5404 |
| transport_ratio | heldout_coupling | timed | partial | terminal_only_exact | final_return | -1.0270 | -1.0210 | -0.0060 | [-0.0138, 0.0019] | 4/10 | 0.3649 |
| transport_ratio | heldout_coupling | timed | partial | global_1 | auc | -1.0758 | -1.0900 | 0.0142 | [0.0082, 0.0203] | 10/10 | 0.002464 |
| transport_ratio | heldout_coupling | timed | partial | global_1 | final_return | -1.0270 | -1.0747 | 0.0477 | [0.0289, 0.0665] | 10/10 | 0.001655 |
| transport_ratio | heldout_coupling | timed | partial | identity | auc | -1.0758 | -1.0740 | -0.0018 | [-0.0047, 0.0011] | 3/10 | 0.3825 |
| transport_ratio | heldout_coupling | timed | partial | identity | final_return | -1.0270 | -1.0204 | -0.0066 | [-0.0145, 0.0013] | 3/10 | 0.3649 |
| transport_ratio | heldout_coupling | timed | partial | fpo_adapted | auc | -1.0758 | -0.6854 | -0.3904 | [-0.4267, -0.3542] | 0/10 | 1.111e-08 |
| transport_ratio | heldout_coupling | timed | partial | fpo_adapted | final_return | -1.0270 | -0.3451 | -0.6819 | [-0.7262, -0.6376] | 0/10 | 5.259e-10 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | one_step | auc | 11.3745 | 13.8294 | -2.4549 | [-2.6364, -2.2734] | 0/10 | 3.125e-09 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | one_step | final_return | 11.7872 | 15.5096 | -3.7224 | [-4.2134, -3.2314] | 0/10 | 3.507e-07 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | retrace | auc | 11.3745 | 13.2441 | -1.8696 | [-2.0793, -1.6598] | 0/10 | 1.098e-07 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | retrace | final_return | 11.7872 | 14.7021 | -2.9149 | [-3.3999, -2.4299] | 0/10 | 2.295e-06 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | uniform_commit_dr | auc | 11.3745 | 11.4502 | -0.0757 | [-0.4138, 0.2624] | 4/10 | 0.6494 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | uniform_commit_dr | final_return | 11.7872 | 12.1747 | -0.3875 | [-1.0647, 0.2897] | 3/10 | 0.6494 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | optimized_q | auc | 11.3745 | 13.1794 | -1.8049 | [-2.0323, -1.5775] | 0/10 | 2.582e-07 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | optimized_q | final_return | 11.7872 | 15.4206 | -3.6334 | [-4.2355, -3.0313] | 0/10 | 2.295e-06 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | best_fixed | auc | 11.3745 | 14.5130 | -3.1385 | [-3.3305, -2.9466] | 0/10 | 6.126e-10 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | best_fixed | final_return | 11.7872 | 14.5130 | -2.7258 | [-3.2703, -2.1814] | 0/10 | 6.293e-06 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | coin_dr | auc | 11.3745 | 13.1053 | -1.7308 | [-2.0275, -1.4342] | 0/10 | 2.295e-06 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | coin_dr | final_return | 11.7872 | 14.4545 | -2.6673 | [-3.4247, -1.9099] | 0/10 | 9.153e-05 |
| interruption_probe | unseen_contact16 | confirm | optimized_q | one_step | auc | 13.1794 | 13.8294 | -0.6500 | [-0.7601, -0.5400] | 0/10 | 2.295e-06 |
| interruption_probe | unseen_contact16 | confirm | optimized_q | one_step | final_return | 15.4206 | 15.5096 | -0.0889 | [-0.2403, 0.0624] | 4/10 | 0.6494 |
| interruption_probe | unseen_contact16 | confirm | optimized_q | best_fixed | auc | 13.1794 | 14.5130 | -1.3336 | [-1.4484, -1.2188] | 0/10 | 1.131e-08 |
| interruption_probe | unseen_contact16 | confirm | optimized_q | best_fixed | final_return | 15.4206 | 14.5130 | 0.9076 | [0.8055, 1.0097] | 10/10 | 1.098e-07 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | one_step | auc | 10.9424 | 14.3068 | -3.3645 | [-3.6641, -3.0648] | 0/10 | 1.532e-08 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | one_step | final_return | 11.8101 | 15.6532 | -3.8431 | [-4.3911, -3.2950] | 0/10 | 4.853e-07 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | retrace | auc | 10.9424 | 14.1435 | -3.2011 | [-3.5071, -2.8952] | 0/10 | 2.459e-08 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | retrace | final_return | 11.8101 | 15.6115 | -3.8014 | [-4.3301, -3.2727] | 0/10 | 4.459e-07 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | uniform_commit_dr | auc | 10.9424 | 11.8396 | -0.8973 | [-1.1663, -0.6282] | 0/10 | 0.0001059 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | uniform_commit_dr | final_return | 11.8101 | 12.7157 | -0.9056 | [-1.6179, -0.1933] | 2/10 | 0.0183 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | optimized_q | auc | 10.9424 | 13.7533 | -2.8109 | [-3.1227, -2.4991] | 0/10 | 8.412e-08 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | optimized_q | final_return | 11.8101 | 14.8863 | -3.0762 | [-3.5672, -2.5851] | 0/10 | 1.107e-06 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | best_fixed | auc | 10.9424 | 14.5130 | -3.5707 | [-3.8591, -3.2822] | 0/10 | 6.889e-09 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | best_fixed | final_return | 11.8101 | 14.5130 | -2.7029 | [-3.2317, -2.1741] | 0/10 | 5.276e-06 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | coin_dr | auc | 10.9424 | 13.4800 | -2.5376 | [-2.8321, -2.2432] | 0/10 | 1.137e-07 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | coin_dr | final_return | 11.8101 | 14.3457 | -2.5356 | [-3.3453, -1.7259] | 0/10 | 0.0001153 |
| interruption_probe | unseen_contact16 | timed | optimized_q | one_step | auc | 13.7533 | 14.3068 | -0.5535 | [-0.6059, -0.5012] | 0/10 | 2.425e-08 |
| interruption_probe | unseen_contact16 | timed | optimized_q | one_step | final_return | 14.8863 | 15.6532 | -0.7669 | [-0.8606, -0.6732] | 0/10 | 1.617e-07 |
| interruption_probe | unseen_contact16 | timed | optimized_q | best_fixed | auc | 13.7533 | 14.5130 | -0.7597 | [-0.8118, -0.7077] | 0/10 | 1.689e-09 |
| interruption_probe | unseen_contact16 | timed | optimized_q | best_fixed | final_return | 14.8863 | 14.5130 | 0.3733 | [0.2990, 0.4475] | 10/10 | 5.276e-06 |
| bundle_replay | unseen_recovery | confirm | bundle | structural_coverage | auc | 0.6616 | 0.3566 | 0.3050 | [0.2185, 0.3916] | 10/10 | 0.0003417 |
| bundle_replay | unseen_recovery | confirm | bundle | structural_coverage | final_return | 0.8613 | 0.4527 | 0.4086 | [0.1650, 0.6522] | 10/10 | 0.034 |
| bundle_replay | unseen_recovery | confirm | bundle | probe_balanced | auc | 0.6616 | 0.3425 | 0.3191 | [0.2051, 0.4330] | 10/10 | 0.001895 |
| bundle_replay | unseen_recovery | confirm | bundle | probe_balanced | final_return | 0.8613 | 0.6148 | 0.2465 | [0.1778, 0.3151] | 10/10 | 0.0003139 |
| bundle_replay | unseen_recovery | confirm | bundle | lowest_success | auc | 0.6616 | 0.4569 | 0.2047 | [0.1044, 0.3050] | 10/10 | 0.01512 |
| bundle_replay | unseen_recovery | confirm | bundle | lowest_success | final_return | 0.8613 | 0.8930 | -0.0316 | [-0.0658, 0.0025] | 3/10 | 0.1501 |
| bundle_replay | unseen_recovery | confirm | bundle | local_progress | auc | 0.6616 | 0.5694 | 0.0922 | [0.0428, 0.1417] | 8/10 | 0.02475 |
| bundle_replay | unseen_recovery | confirm | bundle | local_progress | final_return | 0.8613 | 0.8824 | -0.0211 | [-0.0533, 0.0111] | 2/10 | 0.1721 |
| bundle_replay | unseen_shift | confirm | bundle | structural_coverage | auc | 0.4659 | 0.3351 | 0.1308 | [0.0237, 0.2379] | 8/10 | 0.1102 |
| bundle_replay | unseen_shift | confirm | bundle | structural_coverage | final_return | 0.7148 | 0.4047 | 0.3102 | [0.0985, 0.5219] | 9/10 | 0.06316 |
| bundle_replay | unseen_shift | confirm | bundle | probe_balanced | auc | 0.4659 | 0.3192 | 0.1467 | [0.0105, 0.2828] | 8/10 | 0.1501 |
| bundle_replay | unseen_shift | confirm | bundle | probe_balanced | final_return | 0.7148 | 0.5734 | 0.1414 | [0.0639, 0.2189] | 10/10 | 0.02574 |
| bundle_replay | unseen_shift | confirm | bundle | lowest_success | auc | 0.4659 | 0.6343 | -0.1684 | [-0.2433, -0.0936] | 0/10 | 0.0085 |
| bundle_replay | unseen_shift | confirm | bundle | lowest_success | final_return | 0.7148 | 0.7980 | -0.0832 | [-0.1469, -0.0195] | 1/10 | 0.09654 |
| bundle_replay | unseen_shift | confirm | bundle | local_progress | auc | 0.4659 | 0.5744 | -0.1085 | [-0.1702, -0.0468] | 1/10 | 0.02885 |
| bundle_replay | unseen_shift | confirm | bundle | local_progress | final_return | 0.7148 | 0.7836 | -0.0688 | [-0.1358, -0.0017] | 2/10 | 0.1501 |
| bundle_replay | unseen_recovery | timed | bundle | structural_coverage | auc | 0.7774 | 0.2523 | 0.5252 | [0.4473, 0.6030] | 10/10 | 1.46e-06 |
| bundle_replay | unseen_recovery | timed | bundle | structural_coverage | final_return | 0.9328 | 0.4027 | 0.5301 | [0.2754, 0.7848] | 10/10 | 0.009963 |
| bundle_replay | unseen_recovery | timed | bundle | probe_balanced | auc | 0.7774 | 0.2627 | 0.5147 | [0.4380, 0.5914] | 10/10 | 1.46e-06 |
| bundle_replay | unseen_recovery | timed | bundle | probe_balanced | final_return | 0.9328 | 0.2812 | 0.6516 | [0.4368, 0.8664] | 10/10 | 0.0008112 |
| bundle_replay | unseen_recovery | timed | bundle | lowest_success | auc | 0.7774 | 0.7006 | 0.0768 | [0.0204, 0.1332] | 8/10 | 0.105 |
| bundle_replay | unseen_recovery | timed | bundle | lowest_success | final_return | 0.9328 | 0.9309 | 0.0020 | [-0.0018, 0.0057] | 3/10 | 0.8187 |
| bundle_replay | unseen_recovery | timed | bundle | local_progress | auc | 0.7774 | 0.7777 | -0.0003 | [-0.0009, 0.0004] | 3/10 | 0.8187 |
| bundle_replay | unseen_recovery | timed | bundle | local_progress | final_return | 0.9328 | 0.9324 | 0.0004 | [-0.0021, 0.0028] | 2/10 | 0.8187 |
| bundle_replay | unseen_shift | timed | bundle | structural_coverage | auc | 0.7360 | 0.2691 | 0.4668 | [0.3732, 0.5605] | 10/10 | 1.694e-05 |
| bundle_replay | unseen_shift | timed | bundle | structural_coverage | final_return | 0.8828 | 0.3840 | 0.4988 | [0.2871, 0.7105] | 10/10 | 0.004744 |
| bundle_replay | unseen_shift | timed | bundle | probe_balanced | auc | 0.7360 | 0.2389 | 0.4971 | [0.4333, 0.5608] | 10/10 | 4.398e-07 |
| bundle_replay | unseen_shift | timed | bundle | probe_balanced | final_return | 0.8828 | 0.1484 | 0.7344 | [0.5594, 0.9093] | 10/10 | 6.596e-05 |
| bundle_replay | unseen_shift | timed | bundle | lowest_success | auc | 0.7360 | 0.7116 | 0.0244 | [-0.0095, 0.0584] | 8/10 | 0.6231 |
| bundle_replay | unseen_shift | timed | bundle | lowest_success | final_return | 0.8828 | 0.8672 | 0.0156 | [-0.0031, 0.0343] | 8/10 | 0.6231 |
| bundle_replay | unseen_shift | timed | bundle | local_progress | auc | 0.7360 | 0.7312 | 0.0048 | [-0.0009, 0.0105] | 7/10 | 0.6231 |
| bundle_replay | unseen_shift | timed | bundle | local_progress | final_return | 0.8828 | 0.8781 | 0.0047 | [-0.0015, 0.0108] | 6/10 | 0.6231 |

## 各方法均值

| 路线 | 结构 | 预算 | 方法 | n | AUC | 初始 | 末值 | success | 在线秒 | charged units |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| bundle_replay | unseen_recovery | confirm | bundle | 10 | 0.6616 | 0.0000 | 0.8613 | 0.8613 | 0.02 | 4290.0 |
| bundle_replay | unseen_recovery | confirm | local_progress | 10 | 0.5694 | 0.0000 | 0.8824 | 0.8824 | 0.03 | 4290.0 |
| bundle_replay | unseen_recovery | confirm | lowest_success | 10 | 0.4569 | 0.0000 | 0.8930 | 0.8930 | 0.02 | 4290.0 |
| bundle_replay | unseen_recovery | confirm | probe_balanced | 10 | 0.3425 | 0.0000 | 0.6148 | 0.6148 | 0.02 | 4290.0 |
| bundle_replay | unseen_recovery | confirm | structural_coverage | 10 | 0.3566 | 0.0000 | 0.4527 | 0.4527 | 0.07 | 4350.0 |
| bundle_replay | unseen_shift | confirm | bundle | 10 | 0.4659 | 0.0000 | 0.7148 | 0.7148 | 0.02 | 4290.0 |
| bundle_replay | unseen_shift | confirm | local_progress | 10 | 0.5744 | 0.0000 | 0.7836 | 0.7836 | 0.02 | 4290.0 |
| bundle_replay | unseen_shift | confirm | lowest_success | 10 | 0.6343 | 0.0000 | 0.7980 | 0.7980 | 0.02 | 4290.0 |
| bundle_replay | unseen_shift | confirm | probe_balanced | 10 | 0.3192 | 0.0000 | 0.5734 | 0.5734 | 0.02 | 4290.0 |
| bundle_replay | unseen_shift | confirm | structural_coverage | 10 | 0.3351 | 0.0000 | 0.4047 | 0.4047 | 0.05 | 4350.0 |
| bundle_replay | unseen_recovery | timed | bundle | 10 | 0.7774 | 0.0000 | 0.9328 | 0.9328 | 3.00 | 913308.0 |
| bundle_replay | unseen_recovery | timed | local_progress | 10 | 0.7777 | 0.0000 | 0.9324 | 0.9324 | 3.00 | 938256.0 |
| bundle_replay | unseen_recovery | timed | lowest_success | 10 | 0.7006 | 0.0000 | 0.9309 | 0.9309 | 3.00 | 934197.0 |
| bundle_replay | unseen_recovery | timed | probe_balanced | 10 | 0.2627 | 0.0000 | 0.2812 | 0.2812 | 3.00 | 918192.0 |
| bundle_replay | unseen_recovery | timed | structural_coverage | 10 | 0.2523 | 0.0000 | 0.4027 | 0.4027 | 3.00 | 166235.4 |
| bundle_replay | unseen_shift | timed | bundle | 10 | 0.7360 | 0.0000 | 0.8828 | 0.8828 | 3.00 | 893772.0 |
| bundle_replay | unseen_shift | timed | local_progress | 10 | 0.7312 | 0.0000 | 0.8781 | 0.8781 | 3.00 | 934197.0 |
| bundle_replay | unseen_shift | timed | lowest_success | 10 | 0.7116 | 0.0000 | 0.8672 | 0.8672 | 3.00 | 927201.0 |
| bundle_replay | unseen_shift | timed | probe_balanced | 10 | 0.2389 | 0.0000 | 0.1484 | 0.1484 | 3.00 | 920238.0 |
| bundle_replay | unseen_shift | timed | structural_coverage | 10 | 0.2691 | 0.0000 | 0.3840 | 0.3840 | 3.00 | 161479.2 |
| interruption_probe | unseen_contact16 | confirm | best_fixed | 10 | 14.5130 | 14.5130 | 14.5130 | 0.9844 | 0.03 | 4608.0 |
| interruption_probe | unseen_contact16 | confirm | coin_dr | 10 | 13.1053 | 8.1889 | 14.4545 | 0.9781 | 0.09 | 4608.0 |
| interruption_probe | unseen_contact16 | confirm | one_step | 10 | 13.8294 | 8.1889 | 15.5096 | 0.9938 | 0.07 | 4608.0 |
| interruption_probe | unseen_contact16 | confirm | optimized_dr | 10 | 11.3745 | 8.1889 | 11.7872 | 0.8578 | 0.07 | 4608.0 |
| interruption_probe | unseen_contact16 | confirm | optimized_q | 10 | 13.1794 | 8.1889 | 15.4206 | 0.9922 | 0.07 | 4608.0 |
| interruption_probe | unseen_contact16 | confirm | random_prefix | 10 | -0.2132 | -0.2132 | -0.2132 | 0.0781 | 0.03 | 4608.0 |
| interruption_probe | unseen_contact16 | confirm | retrace | 10 | 13.2441 | 8.1889 | 14.7021 | 0.9875 | 0.07 | 4608.0 |
| interruption_probe | unseen_contact16 | confirm | uniform_commit_dr | 10 | 11.4502 | 8.1889 | 12.1747 | 0.8766 | 0.08 | 4608.0 |
| interruption_probe | unseen_contact16 | timed | best_fixed | 10 | 14.5130 | 14.5130 | 14.5130 | 0.9844 | 3.00 | 702489.6 |
| interruption_probe | unseen_contact16 | timed | coin_dr | 10 | 13.4800 | 8.1889 | 14.3457 | 0.9875 | 3.00 | 202694.4 |
| interruption_probe | unseen_contact16 | timed | one_step | 10 | 14.3068 | 8.1889 | 15.6532 | 1.0000 | 2.99 | 240748.8 |
| interruption_probe | unseen_contact16 | timed | optimized_dr | 10 | 10.9424 | 8.1889 | 11.8101 | 0.8562 | 2.99 | 238041.6 |
| interruption_probe | unseen_contact16 | timed | optimized_q | 10 | 13.7533 | 8.1889 | 14.8863 | 0.9969 | 3.00 | 238982.4 |
| interruption_probe | unseen_contact16 | timed | random_prefix | 10 | -0.2132 | -0.2132 | -0.2132 | 0.0781 | 3.00 | 692025.6 |
| interruption_probe | unseen_contact16 | timed | retrace | 10 | 14.1435 | 8.1889 | 15.6115 | 1.0000 | 2.99 | 236716.8 |
| interruption_probe | unseen_contact16 | timed | uniform_commit_dr | 10 | 11.8396 | 8.1889 | 12.7157 | 0.9156 | 3.00 | 237753.6 |
| transport_ratio | heldout_coupling | confirm | fpo_adapted | 10 | -0.7473 | -1.0983 | -0.4426 | — | 4.44 | 8192.0 |
| transport_ratio | heldout_coupling | confirm | global_1 | 10 | -1.0943 | -1.0998 | -1.0896 | — | 2.29 | 8192.0 |
| transport_ratio | heldout_coupling | confirm | identity | 10 | -1.0943 | -1.0998 | -1.0896 | — | 1.06 | 8192.0 |
| transport_ratio | heldout_coupling | confirm | partial | 10 | -1.0945 | -1.0998 | -1.0901 | — | 1.25 | 8192.0 |
| transport_ratio | heldout_coupling | confirm | terminal_only_exact | 10 | -1.0943 | -1.0998 | -1.0896 | — | 1.09 | 8192.0 |
| transport_ratio | heldout_coupling | timed | fpo_adapted | 10 | -0.6854 | -1.0983 | -0.3451 | — | 4.97 | 10419.2 |
| transport_ratio | heldout_coupling | timed | global_1 | 10 | -1.0900 | -1.0998 | -1.0747 | — | 4.99 | 19660.8 |
| transport_ratio | heldout_coupling | timed | identity | 10 | -1.0740 | -1.0998 | -1.0204 | — | 4.99 | 43161.6 |
| transport_ratio | heldout_coupling | timed | partial | 10 | -1.0758 | -1.0998 | -1.0270 | — | 4.99 | 37286.4 |
| transport_ratio | heldout_coupling | timed | terminal_only_exact | 10 | -1.0748 | -1.0998 | -1.0210 | — | 4.99 | 42585.6 |

开发的完整均值含负对照和各预算的调用、重置及 clone 消耗。探索性配对用于诊断，保留小样本原始差与区间。 [均值表](../../results/core_v4/means.csv) · [开发配对](../../results/core_v4/exploratory_development_pairs.json) · [原始轨迹](../../results/core_v4/runs/) · [训练曲线](../../results/core_v4/learning_curves.csv)

[预注册](../../results/core_v4/protocol_lock.json) · [确认锁](../../results/core_v4/confirmation_lock.json) · [逐种子](../../results/core_v4/per_seed_results.csv) · [配对数据](../../results/core_v4/paired_comparisons.json) · [曲线](core_v4_curves.png) · [未运行与失败](../../results/core_v4/failed_or_not_run.csv)
