# 06_WHI_MEM · 12.12_v1

**BLOCKED**　缺少通过验收的必要基线。自研训练、锁定测试、消融和压力实验均未启动。

[总清单](../REPRODUCTION_REPORT.md) · [本方向记录](results/metrics_v1.json) · [v0 报告](REPORT.md) · [优化记录](results/optimization_log_v1.md) · [设计](config_v1.json)

| 原任务基线 | 状态 | 本机指标 | 范围或缺口 |
|---|---|---|---|
| BM25 | MISMATCH | 0.568019 | 当前作者脚本的 419 题口径未达论文精度。不同分母见下表。 |
| Contriever | MISMATCH | 0.689737 | 当前作者脚本的 419 题口径未达论文精度。不同分母见下表。 |
| Stella V5 | MISMATCH | 0.670644 | 当前作者脚本的 419 题口径未达论文精度。不同分母见下表。 |
| MemoryBank | BLOCKED | — | 中英文问题可读，缺原始人工评分协议所需评审与完整评测程序。 |
| Generative Agents | BLOCKED | — | 原始模型服务及真人排序评审不可用。 |

## A3 · 06_WHI_MEM

旧版在选择探测后立即刷新并计分。基线没有探测。共享漂移率消融同时影响方差递推和排序，无法单独归因给分母。

**待验证的设计**

先校正检索汇总口径。再用冻结语义流分别比较零探测与每回合 0.2、0.5、1 次探测，容量 3、5、10、20。分离近似指数、补贴交点和正则化漂移估计。

**理论范围**

单臂状态可指数化需要被动集合随补贴单调扩张。网格求交不保证双预算下的联合最优性。应检测交点缺失和非单调。

**下一步**

确认作者表格分母和日志版本。在开发集上逐一固定漂移估计、后验方差和排序公式，分离探测刷新带来的收益。

### 历史复核

以下仅复算 v0 已保存的三种子均值。

| 数据划分与方法 | long_recall | probes |
|---|---|---|
| dev/hard/Generative-Agents | 0.268000 | 0.000000 |
| dev/hard/MemoryBank | 0.098476 | 0.000000 |
| dev/hard/RAG-Recency | 0.076698 | 0.000000 |
| dev/hard/corrected_ablation | 0.605143 | 1.000000 |
| dev/hard/corrected_v0 | 0.595429 | 1.000000 |
| dev/hard/original_ablation | 0.608952 | 1.000000 |
| dev/hard/original_v0 | 0.602540 | 1.000000 |
| test/hard/Generative-Agents | 0.250349 | 0.000000 |
| test/hard/MemoryBank | 0.098476 | 0.000000 |
| test/hard/RAG-Recency | 0.079302 | 0.000000 |
| test/hard/corrected_v0 | 0.596063 | 1.000000 |
| test/hard/original_v0 | 0.601968 | 1.000000 |
