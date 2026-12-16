# 06_WHI_MEM · 复现及优化记录

分开核查官方两版汇总脚本与全量诊断。复核 v0 的探测次数，保留消融超过完整方法的结果。没有选择能提高命中率的过滤条件。

## 原任务核验

| 方法 | 状态 | 证据或限制 |
|---|---|---|
| BM25 | MISMATCH | [实测](../../reproduction/long_bm25.json) |
| Contriever | MISMATCH | [实测](../../reproduction/long_contriever.json) |
| Stella V5 | MISMATCH | [实测](../../reproduction/long_stella.json) |
| MemoryBank | BLOCKED | 中英文问题可读，缺原始人工评分协议所需评审与完整评测程序。 |
| Generative Agents | BLOCKED | 原始模型服务及真人排序评审不可用。 |

## 自研方法

未调参，未评估独立测试集。预定消融与压力条件分别见 [组件清单](ablations_v1.json) 和 [条件清单](stress_test_v1.json)。

## 后续工作

确认作者表格分母和日志版本。在开发集上逐一固定漂移估计、后验方差和排序公式，分离探测刷新带来的收益。
