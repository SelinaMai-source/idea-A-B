# 04_BASC 运行审计

输入签名为 `12f461239652c9f632a2ef51dea150f76d9e2166884a23abaff7d62f0e31dd47`。配置、数据、代码和冻结输出摘要见 [运行清单](results/run_manifest.json)。

证据级别为 C，4 个工程基线，共 63 条逐种子记录。正常和困难条件共享任务划分及种子。三次同向退化条件成立。

## 决策记录

**original** · STOP (ABORTED) · 优化 2 轮 · 留出配置 缺失。original_v2 在 dev 未满足硬约束，不能据主指标判优。

**corrected** · PASS (SOTA) · 优化 2 轮 · 留出配置 corrected_v2。corrected_v2 在留出集通过全部门槛，最小区间下界对应 FCP。

## 复核路径

从 [种子日志](results/seeds.json) 逐组重算均值和样本标准差。按 [配置锁](results/lock.json) 筛选留出记录并复核同种子差值、双侧区间、硬约束与状态。所有缺失比较均不参与排序。

[机制分析与全表](REPORT.md) · [数学条件](THEORY.md) · [基线实现范围](README.md)
