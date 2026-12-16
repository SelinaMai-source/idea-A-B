# 09_DE_TTA · 12.12_v1

**BLOCKED**　缺少通过验收的必要基线。自研训练、锁定测试、消融和压力实验均未启动。

[总清单](../REPRODUCTION_REPORT.md) · [本方向记录](results/metrics_v1.json) · [v0 报告](REPORT.md) · [优化记录](results/optimization_log_v1.md) · [设计](config_v1.json)

| 原任务基线 | 状态 | 本机指标 | 范围或缺口 |
|---|---|---|---|
| Tent | BLOCKED | — | 缺 ResNet-26 同版训练权重。作者示例为 WRN-28-10，单列为 ADAPTED。 |
| CoTTA | CHECKPOINT_VERIFIED | 16.282000 | 仅检验最高强度的标准顺序。未进行情绪任务迁移。 |
| EATA | BLOCKED | — | 缺 ImageNet 验证集及完整 ImageNet-C。 |
| SAR | BLOCKED | — | 缺完整 ImageNet-C 及论文权重。 |

## C1 · 09_DE_TTA

保留 v0 HARD STOP。MELD 聚合标签无法提供逐人投票熵。

**待验证的设计**

对齐 CREMA-D 原始投票与音视频，分说话人分组并在边界重置。只做一次真实分布变更，和冻结源模型比较。

**理论范围**

投票熵同时反映项目难度与评审差异。未识别独立噪声模型前，不能把总熵视为纯偶然不确定性。

**下一步**

补齐 Tent 原始 R-26、ImageNet-C 与相应预训练网络。保留一次说话人变化检验的上限。
