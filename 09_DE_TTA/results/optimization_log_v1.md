# 09_DE_TTA · 复现及优化记录

区分原论文与示例网络。核对 CREMA-D 三种呈现条件的多人投票，保留逐行票数检查。尚未以情绪标签替代原视觉评测。

## 原任务核验

| 方法 | 状态 | 证据或限制 |
|---|---|---|
| Tent | BLOCKED | 缺 ResNet-26 同版训练权重。作者示例为 WRN-28-10，单列为 ADAPTED。 |
| CoTTA | CHECKPOINT_VERIFIED | [实测](../../reproduction/cifar_cotta.json) |
| EATA | BLOCKED | 缺 ImageNet 验证集及完整 ImageNet-C。 |
| SAR | BLOCKED | 缺完整 ImageNet-C 及论文权重。 |

## 自研方法

未调参，未评估独立测试集。预定消融与压力条件分别见 [组件清单](ablations_v1.json) 和 [条件清单](stress_test_v1.json)。

## 后续工作

补齐 Tent 原始 R-26、ImageNet-C 与相应预训练网络。保留一次说话人变化检验的上限。
