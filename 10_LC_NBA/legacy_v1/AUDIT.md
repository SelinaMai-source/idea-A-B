# 10_LC_NBA 运行审计

输入签名为 `fcfa876e6063abc78d5d65ab45b6dfa4aecaf0e37f839d5a2654e7d6253458f3`。配置、数据、代码和冻结输出摘要见 [运行清单](results/run_manifest.json)。

证据级别为 C，3 个工程基线，共 42 条逐种子记录。正常和困难条件共享任务划分及种子。三次同向退化条件成立。

## 决策记录

**original** · STOP (ABORTED) · 优化 2 轮 · 留出配置 缺失。original_v2 在 dev 对 MaxMin-RLHF 存在持平或落后的种子，配对区间 [-0.00272, -0.00266]。

**corrected** · STOP (ABORTED) · 优化 2 轮 · 留出配置 缺失。corrected_v2 在 dev 对 MaxMin-RLHF 存在持平或落后的种子，配对区间 [-0.00325, -0.00318]。

## 复核路径

从 [种子日志](results/seeds.json) 逐组重算均值和样本标准差。按 [配置锁](results/lock.json) 筛选留出记录并复核同种子差值、双侧区间、硬约束与状态。所有缺失比较均不参与排序。

[机制分析与全表](REPORT.md) · [数学条件](THEORY.md) · [基线实现范围](README.md)
