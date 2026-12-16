# 04_BASC · 复现及优化记录

在官方模拟器上检查联合动作。对照 COLE 训练和评测分支，缺失伙伴标识时没有随机填补。隔离旧版 TensorFlow 依赖，独立运行 LOLA 的 IPD 训练。

## 原任务核验

| 方法 | 状态 | 证据或限制 |
|---|---|---|
| COLE-SV 1:3 | BLOCKED | 官方交叉评测的 SP/PBT/MEP/FCP 专家种子为 TBD。公开 Web 模型未给出表中完整伙伴映射。 |
| MEP | BLOCKED | COLE 实现为第三方版本，缺原论文同版 HProxy、完整种群和数值验收区间。 |
| FCP | BLOCKED | COLE 移植缺原始独立训练伙伴群与真人实验条件。 |
| LOLA-Ex | REPRODUCED | [实测](../../reproduction/lola.json) |
| PPO | BLOCKED | Overcooked SP 与 Safety Gym 版本均为迁移，未锁定原论文环境和策略。 |

## 自研方法

未调参，未评估独立测试集。预定消融与压力条件分别见 [组件清单](ablations_v1.json) 和 [条件清单](stress_test_v1.json)。

## 后续工作

取得专家池标识与对应参数，复核交叉对局矩阵。随后对相同预算下的在线惯性估计和响应误设分别评估。
