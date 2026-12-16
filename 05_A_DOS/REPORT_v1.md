# 05_A_DOS · 12.12_v1

**BLOCKED**　缺少通过验收的必要基线。自研训练、锁定测试、消融和压力实验均未启动。

[总清单](../REPRODUCTION_REPORT.md) · [本方向记录](results/metrics_v1.json) · [v0 报告](REPORT.md) · [优化记录](results/optimization_log_v1.md) · [设计](config_v1.json)

| 原任务基线 | 状态 | 本机指标 | 范围或缺口 |
|---|---|---|---|
| Hybrid | BLOCKED | — | 官方 Linux 模拟器、Watch 数据和模型压缩包均返回 HTTP 403。 |
| Hierarchical Planner | BLOCKED | — | 官方 Linux 模拟器、Watch 数据和模型压缩包均返回 HTTP 403。 |
| ReAct | BLOCKED | — | 原版 PaLM 不可用，公开 GPT-3 脚本也需收费调用。 |

## B2 · 05_A_DOS

单帧风险泄漏长期故障，分类器在旧测试中已饱和。

**待验证的设计**

轨迹级隔离，独立测单帧可辨性。随后比较阈值、滑窗、GRU 和 ReAct，报告等待代价、时机遗憾、过早打断和对偶间隙。

**理论范围**

有限时域收益可积时 Snell 包络由立即收益和条件续期价值的最大值递推。Rogers 上界要求对偶过程为真鞅，估计残差需独立验证。

**下一步**

恢复同版模拟器与数据。将同一轨迹的各帧放在同一划分中，先报告单帧辨识，再检查对偶过程的鞅残差。
