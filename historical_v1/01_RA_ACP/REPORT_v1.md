# 01_RA_ACP · 12.12_v1

**BLOCKED**　缺少通过验收的必要基线。自研训练、锁定测试、消融和压力实验均未启动。

[总清单](../REPRODUCTION_REPORT.md) · [本方向记录](results/metrics_v1.json) · [v0 报告](REPORT.md) · [优化记录](results/optimization_log_v1.md) · [设计](config_v1.json)

| 原任务基线 | 状态 | 本机指标 | 范围或缺口 |
|---|---|---|---|
| KnowNo | BLOCKED | — | 未提供论文设备与 PaLM 2-L。作者 Colab 的模型不同。 |
| ACI | BLOCKED | — | 仓库只含函数和说明，未附原始有序输入和划分。 |
| IntroPlan Conformal | BLOCKED | — | 缺原始 GPT-4 及当时的 logit_bias 行为，作者 Llama 版单列。 |

## C2 · 01_RA_ACP

保留 v0 HARD STOP。平均偏差掩盖突变窗口和预测集膨胀。

**待验证的设计**

预先锁定变点与窗口，比较 ACI、折扣专家和自适应重启的最差区间覆盖率与平均集合大小，保留未改善结果。

**理论范围**

固定步长且无投影时，误覆盖偏差和由起末状态差除以步长给出。投影需加入残差，该恒等式不推出最差窗口覆盖。

**下一步**

补齐原始时序与模型条件。保留一次突变检验，同时锁定窗口宽度和预测集大小评价。
