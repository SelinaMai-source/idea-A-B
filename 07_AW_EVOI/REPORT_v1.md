# 07_AW_EVOI · 12.12_v1

**BLOCKED**　缺少通过验收的必要基线。自研训练、锁定测试、消融和压力实验均未启动。

[总清单](../REPRODUCTION_REPORT.md) · [本方向记录](results/metrics_v1.json) · [v0 报告](REPORT.md) · [优化记录](results/optimization_log_v1.md) · [设计](config_v1.json)

| 原任务基线 | 状态 | 本机指标 | 范围或缺口 |
|---|---|---|---|
| RL anytime | BLOCKED | — | Questioner 对象和 Performer 目录均返回 S3 AccessDenied，E.T. 链接超时。 |
| KnowNo | BLOCKED | — | 未提供论文设备与 PaLM 2-L。作者 Colab 的模型不同。 |
| Max-Entropy | BLOCKED | — | 计划未给出独立论文锚点，移植需同一 Performer 权重，S3 返回 403。 |

## A4 · 07_AW_EVOI

旧树按第一问成本归一化两步总收益，第二步只筛可负担动作，未复用实际执行的阈值和退出规则。

**待验证的设计**

训练集学成本，给 KnowNo 和最大熵同一预测与预算。在 ±20%、±40% 误差下逐节点对比树搜索和穷举策略。

**理论范围**

固定观测核和终端收益下用剩余预算、后验与深度递推。条件独立仍需证明边际收益递减，删除无条件次模性主张。

**下一步**

恢复原始 Performer 和 Questioner。先用穷举小树核验停止值和预算递推，再让所有方法共用训练集学得的费用。

### 历史复核

以下仅复算 v0 已保存的三种子均值。

| 数据划分与方法 | success | questions | friction |
|---|---|---|---|
| dev/hard/DialFRED | 0.381944 | 0.937500 | 2.173611 |
| dev/hard/KnowNo-Ask | 0.625000 | 1.629167 | 0.839931 |
| dev/hard/Max-Entropy | 0.377778 | 0.941667 | 2.186111 |
| dev/hard/corrected_ablation | 0.406944 | 1.384722 | 2.287361 |
| dev/hard/corrected_v0 | 0.677778 | 1.866667 | 0.875694 |
| dev/hard/original_ablation | 0.377778 | 0.941667 | 2.186111 |
| dev/hard/original_v0 | 0.759722 | 1.493056 | 0.868472 |
| test/hard/DialFRED | 0.386111 | 0.929167 | 2.148611 |
| test/hard/KnowNo-Ask | 0.616667 | 1.504167 | 0.774653 |
| test/hard/Max-Entropy | 0.370833 | 0.954167 | 2.212500 |
| test/hard/corrected_v0 | 0.677778 | 1.904167 | 0.888194 |
| test/hard/original_v0 | 0.744444 | 1.418056 | 0.831944 |
