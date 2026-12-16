# 10_LC_NBA · 复现及优化记录

分开审阅 Tulu 训练和 GPT-4 评审、GPT-2 偏好生成与 PRISM 数据入口。没有把 PRISM 迁移当作原任务结果。

## 原任务核验

| 方法 | 状态 | 证据或限制 |
|---|---|---|
| MaxMin-RLHF | BLOCKED | 官方脚本指定 gpu80 并要求 GPT-4 评审，未调用。PRISM 迁移不替代 P3。 |
| Single-RM RLHF 1:1 | BLOCKED | 官方脚本指定 gpu80 并要求 GPT-4 评审，未调用。PRISM 迁移不替代 P3。 |
| Online DPO | BLOCKED | 缺论文 PaLM 系列训练和反馈模型。 |
| MaxMin-RLHF GPT-2 | BLOCKED | 官方仓库提供 Tulu 训练脚本，未发现论文小模型的原始数据生成和评测入口。 |

## 自研方法

未调参，未评估独立测试集。预定消融与压力条件分别见 [组件清单](ablations_v1.json) 和 [条件清单](stress_test_v1.json)。

## 后续工作

确认原始小模型偏好生成代码和可复算的评审。单独分析评分放大后的参考点与归一化尺度。
