# 02_CS_BToM 运行审计

输入签名为 `bb5dee3321e3e9ef01c80d5f48fac805e2352c6a8aeb735ad5bdccd0cdce4506`。配置、数据、代码和冻结输出摘要见 [运行清单](results/run_manifest.json)。

证据级别为 B，3 个工程基线，共 45 条逐种子记录。正常和困难条件共享任务划分及种子。三次同向退化条件成立。

## 决策记录

**original** · PASS (SOTA) · 优化 0 轮 · 留出配置 original_v0。original_v0 在留出集通过全部门槛，最小区间下界对应 Naive-Fusion。

**corrected** · PASS (SOTA) · 优化 0 轮 · 留出配置 corrected_v0。corrected_v0 在留出集通过全部门槛，最小区间下界对应 Naive-Fusion。

## 复核路径

从 [种子日志](results/seeds.json) 逐组重算均值和样本标准差。按 [配置锁](results/lock.json) 筛选留出记录并复核同种子差值、双侧区间、硬约束与状态。所有缺失比较均不参与排序。

[机制分析与全表](REPORT.md) · [数学条件](THEORY.md) · [基线实现范围](README.md)
