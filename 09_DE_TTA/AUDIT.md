# 09_DE_TTA 运行审计

输入签名为 `c0555f9b1a0f493904d4cf0f35f3b645d96c57fcb69e232f6aa03214f01609ea`。配置、数据、代码和冻结输出摘要见 [运行清单](results/run_manifest.json)。

证据级别为 B，5 个工程基线，共 54 条逐种子记录。正常和困难条件共享任务划分及种子。三次同向退化条件成立。

## 决策记录

**original** · STOP (ABORTED) · 优化 2 轮 · 留出配置 缺失。original_v2 在 dev 对 Source-Only 存在持平或落后的种子，配对区间 [-0.07695, -0.00492]。

**corrected** · STOP (ABORTED) · 优化 2 轮 · 留出配置 缺失。corrected_v2 在 dev 对 Source-Only 存在持平或落后的种子，配对区间 [-0.07392, -0.00548]。

## 复核路径

从 [种子日志](results/seeds.json) 逐组重算均值和样本标准差。按 [配置锁](results/lock.json) 筛选留出记录并复核同种子差值、双侧区间、硬约束与状态。所有缺失比较均不参与排序。

[机制分析与全表](REPORT.md) · [数学条件](THEORY.md) · [基线实现范围](README.md)
