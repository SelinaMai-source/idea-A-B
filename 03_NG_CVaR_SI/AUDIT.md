# 03_NG_CVaR_SI 运行审计

输入签名为 `86d8b371cc78ea6670fc8661bc68193c00bbbc8c7cd31e57a33dfc73ce3b1759`。配置、数据、代码和冻结输出摘要见 [运行清单](results/run_manifest.json)。

证据级别为 C，3 个工程基线，共 18 条逐种子记录。正常和困难条件共享任务划分及种子。三次同向退化条件未成立。

## 决策记录

**original** · STOP (ABORTED) · 优化 0 轮 · 留出配置 缺失。Online-DPO 仅有 0 个种子符合预期，无法确认失效，未运行方法和测试。

**corrected** · STOP (ABORTED) · 优化 0 轮 · 留出配置 缺失。Online-DPO 仅有 0 个种子符合预期，无法确认失效，未运行方法和测试。

## 复核路径

从 [种子日志](results/seeds.json) 逐组重算均值和样本标准差。按 [配置锁](results/lock.json) 筛选留出记录并复核同种子差值、双侧区间、硬约束与状态。所有缺失比较均不参与排序。

[机制分析与全表](REPORT.md) · [数学条件](THEORY.md) · [基线实现范围](README.md)
