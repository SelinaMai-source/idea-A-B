# 十方向同骨干评测 · 12.12_v1

已核验 10/10 个方向。每个方向使用五个种子，最强公平基线按开发集选择。差值为完整方法减该基线。各方向量纲不同，不按差值跨任务排名。

| 阶段 | 方向 | 指标 | 测试均值 ± 标准差 | 基线 | 差值 | 95% 区间 | Holm p | 均值更好的消融 |
|---|---|---|---:|---|---:|---:|---:|---|
| A | [02_CS_BToM](02_CS_BToM/REPORT.md) | welfare | 0.4820 ± 0.0122 | Naive-Fusion | 0.0053 | [-0.0029, 0.0135] | 0.4472 | No-Debias |
| A | [04_BASC](04_BASC/REPORT.md) | return | 1.0297 ± 0.0100 | LOLA-Ex-Lag | 0.0706 | [0.0626, 0.0786] | 0.000212 | No-Inertia |
| A | [06_WHI_MEM](06_WHI_MEM/REPORT.md) | recall | 0.7597 ± 0.0586 | RAG-Rank | 0.0164 | [0.0102, 0.0226] | 0.0092 | No-Index、Approximate-Index |
| A | [07_AW_EVOI](07_AW_EVOI/REPORT.md) | net_success | 0.7277 ± 0.0073 | DialFRED Uniform-Cost | -0.0019 | [-0.0035, -0.000376] | 0.0525 | Uniform-Cost EVOI、Depth-1 |
| B | [10_LC_NBA](10_LC_NBA/REPORT.md) | nsw | 0.7213 ± 0.0069 | Linear-RLHF | 0.0095 | [0.0078, 0.0112] | 0.000277 | 无 |
| B | [05_A_DOS](05_A_DOS/REPORT.md) | utility | 0.1177 ± 0.0503 | Sliding-Window | 0.1097 | [0.0912, 0.1282] | 0.00032 | Exact-Belief |
| B | [08_DR_CR](08_DR_CR/REPORT.md) | attribution | 0.9104 ± 0.0158 | Monte-Carlo | 0.0917 | [0.0438, 0.1395] | 0.0241 | Outcome-Only、IPW-Only、No-Cross-Fit |
| B | [03_NG_CVaR_SI](03_NG_CVaR_SI/REPORT.md) | tail_utility | -0.2612 ± 0.0569 | PPO-Lagrangian | 0.7155 | [0.4646, 0.9665] | 0.0041 | CVaR-no-Huber-Gate、Single-Critic |
| C | [09_DE_TTA](09_DE_TTA/REPORT.md) | accuracy | 0.5678 ± 0.0000 | CoTTA | -0.0589 | [-0.0612, -0.0565] | 1.65e-06 | No-Temporal、No-Aleatoric |
| C | [01_RA_ACP](01_RA_ACP/REPORT.md) | worst_coverage | 0.8200 ± 0.0183 | Standard ACI | -2.22e-17 | [-0.0146, 0.0146] | 1.0000 | 无 |

[原任务复现](REPRODUCTION_REPORT.md) · [证据与限制](NEXT_STEP_AUDIT.md) · [执行与恢复](controlled/README.md)
