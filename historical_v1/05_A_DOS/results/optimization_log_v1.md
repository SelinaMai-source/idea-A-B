# 05_A_DOS · 复现及优化记录

分别验证官方模拟器、模型包和演示数据入口。保留 v0 单帧分类器饱和问题，没有人为调高任务难度制造收益。

## 原任务核验

| 方法 | 状态 | 证据或限制 |
|---|---|---|
| Hybrid | BLOCKED | 官方 Linux 模拟器、Watch 数据和模型压缩包均返回 HTTP 403。 |
| Hierarchical Planner | BLOCKED | 官方 Linux 模拟器、Watch 数据和模型压缩包均返回 HTTP 403。 |
| ReAct | BLOCKED | 原版 PaLM 不可用，公开 GPT-3 脚本也需收费调用。 |

## 自研方法

未调参，未评估独立测试集。预定消融与压力条件分别见 [组件清单](ablations_v1.json) 和 [条件清单](stress_test_v1.json)。

## 后续工作

恢复同版模拟器与数据。将同一轨迹的各帧放在同一划分中，先报告单帧辨识，再检查对偶过程的鞅残差。
