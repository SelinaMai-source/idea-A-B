# 03_NG_CVaR_SI · 复现及优化记录

对照 Safety Gym 与官方优化程序，保留旧实验中未见预期基线退化的结论。没有预设噪声一定导致显著退化。

## 原任务核验

| 方法 | 状态 | 证据或限制 |
|---|---|---|
| Online DPO | BLOCKED | 缺论文 PaLM 系列训练和反馈模型。 |
| Reflexion | BLOCKED | 作者日志仅作复算。缺原始闭源推理服务。 |
| PPO-Lagrangian | BLOCKED | 缺同版 MuJoCo / mujoco_py 运行环境和完整任务对照。 |

## 自研方法

未调参，未评估独立测试集。预定消融与压力条件分别见 [组件清单](ablations_v1.json) 和 [条件清单](stress_test_v1.json)。

## 后续工作

恢复原版运行环境与完整任务集合。先报告基线诊断及置信区间，再检查真实低回报是否被异常值门控错误滤除。
