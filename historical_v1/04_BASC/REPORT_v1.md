# 04_BASC · 12.12_v1

**BLOCKED**　缺少通过验收的必要基线。自研训练、锁定测试、消融和压力实验均未启动。

[总清单](../REPRODUCTION_REPORT.md) · [本方向记录](results/metrics_v1.json) · [v0 报告](REPORT.md) · [优化记录](results/optimization_log_v1.md) · [设计](config_v1.json)

| 原任务基线 | 状态 | 本机指标 | 范围或缺口 |
|---|---|---|---|
| COLE-SV 1:3 | BLOCKED | — | 官方交叉评测的 SP/PBT/MEP/FCP 专家种子为 TBD。公开 Web 模型未给出表中完整伙伴映射。 |
| MEP | BLOCKED | — | COLE 实现为第三方版本，缺原论文同版 HProxy、完整种群和数值验收区间。 |
| FCP | BLOCKED | — | COLE 移植缺原始独立训练伙伴群与真人实验条件。 |
| LOLA-Ex | REPRODUCED | -1.019678 | 只验收 IPD 的 R 列，不外推到 TFT、IMP 或 Overcooked。 |
| PPO | BLOCKED | — | Overcooked SP 与 Safety Gym 版本均为迁移，未锁定原论文环境和策略。 |

## A2 · 04_BASC

旧实验近端响应与内部求导模型同构。COLE 交叉评测未提供完整专家种子。

**待验证的设计**

五个官方布局先验证状态转移，再做近端响应、Q 学习、动量虚拟博弈和冻结 Qwen 的交叉实验。全部基线共享约束，在线估计惯性，扫描 Neumann 深度 0、1、2、3、5 以及对偶步长。

**理论范围**

若响应雅可比范数至多 q<1，则从零阶到 K 阶的逆矩阵级数余项至多 q^(K+1)/(1−q)。尚需独立验证收缩和响应误设误差。

**下一步**

取得专家池标识与对应参数，复核交叉对局矩阵。随后对相同预算下的在线惯性估计和响应误设分别评估。
