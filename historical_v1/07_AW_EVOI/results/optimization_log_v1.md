# 07_AW_EVOI · 复现及优化记录

检查原始 CSV 的任务划分，分别探测 Questioner 和 Performer 的下载端点。复核旧代码的两步收益、费用归一化与停止动作。

## 原任务核验

| 方法 | 状态 | 证据或限制 |
|---|---|---|
| RL anytime | BLOCKED | Questioner 对象和 Performer 目录均返回 S3 AccessDenied，E.T. 链接超时。 |
| KnowNo | BLOCKED | 未提供论文设备与 PaLM 2-L。作者 Colab 的模型不同。 |
| Max-Entropy | BLOCKED | 计划未给出独立论文锚点，移植需同一 Performer 权重，S3 返回 403。 |

## 自研方法

未调参，未评估独立测试集。预定消融与压力条件分别见 [组件清单](ablations_v1.json) 和 [条件清单](stress_test_v1.json)。

## 后续工作

恢复原始 Performer 和 Questioner。先用穷举小树核验停止值和预算递推，再让所有方法共用训练集学得的费用。
