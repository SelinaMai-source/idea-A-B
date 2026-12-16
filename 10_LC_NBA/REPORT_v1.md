# 10_LC_NBA · 12.12_v1

**BLOCKED**　缺少通过验收的必要基线。自研训练、锁定测试、消融和压力实验均未启动。

[总清单](../REPRODUCTION_REPORT.md) · [本方向记录](results/metrics_v1.json) · [v0 报告](REPORT.md) · [优化记录](results/optimization_log_v1.md) · [设计](config_v1.json)

| 原任务基线 | 状态 | 本机指标 | 范围或缺口 |
|---|---|---|---|
| MaxMin-RLHF | BLOCKED | — | 官方脚本指定 gpu80 并要求 GPT-4 评审，未调用。PRISM 迁移不替代 P3。 |
| Single-RM RLHF 1:1 | BLOCKED | — | 官方脚本指定 gpu80 并要求 GPT-4 评审，未调用。PRISM 迁移不替代 P3。 |
| Online DPO | BLOCKED | — | 缺论文 PaLM 系列训练和反馈模型。 |
| MaxMin-RLHF GPT-2 | BLOCKED | — | 官方仓库提供 Tulu 训练脚本，未发现论文小模型的原始数据生成和评测入口。 |

## B1 · 10_LC_NBA

两人对称设置难区分最大最小值与 Nash 目标。

**待验证的设计**

用 3、4、5 名成员和不均衡反馈，分别放大某一成员评分 5 倍与 10 倍。独立审计参考点、逆频率、对数目标和安全投影，报告策略变化是否低于 1%。

**理论范围**

正仿射变换下，参考点和尺度同时变换才能保持归一化差值。固定原尺度平滑项可破坏不变性。

**下一步**

确认原始小模型偏好生成代码和可复算的评审。单独分析评分放大后的参考点与归一化尺度。
