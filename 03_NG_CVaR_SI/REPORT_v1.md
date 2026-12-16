# 03_NG_CVaR_SI · 12.12_v1

**BLOCKED**　缺少通过验收的必要基线。自研训练、锁定测试、消融和压力实验均未启动。

[总清单](../REPRODUCTION_REPORT.md) · [本方向记录](results/metrics_v1.json) · [v0 报告](REPORT.md) · [优化记录](results/optimization_log_v1.md) · [设计](config_v1.json)

| 原任务基线 | 状态 | 本机指标 | 范围或缺口 |
|---|---|---|---|
| Online DPO | BLOCKED | — | 缺论文 PaLM 系列训练和反馈模型。 |
| Reflexion | BLOCKED | — | 作者日志仅作复算。缺原始闭源推理服务。 |
| PPO-Lagrangian | BLOCKED | — | 缺同版 MuJoCo / mujoco_py 运行环境和完整任务对照。 |

## B4 · 03_NG_CVaR_SI

旧版诊断未观察到预期退化，不能预设失败方向。

**待验证的设计**

固定 30% 和 40% 反馈噪声与 5% 尾部状态。先报告基线保持率和下尾表现，再检查五个分位数 Critic、Huber 门控及去门控消融。

**理论范围**

离散下尾 CVaR 在分位点原子处只取补足 α 的质量。有限分位数近似没有精确尾均值保证，门控可能滤除真实灾难。

**下一步**

恢复原版运行环境与完整任务集合。先报告基线诊断及置信区间，再检查真实低回报是否被异常值门控错误滤除。
