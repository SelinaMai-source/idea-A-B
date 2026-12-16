# 05_A_DOS

配对同一任务的平稳前缀与暂时停顿前缀，比较恢复前的干预率。

## 数据与配对

基于 ALFRED 指令后验合成八步可观测进度、挫败和风险信号。给定同一任务，控制是否出现暂时停顿。潜在持续困难在两个时刻之一开始，训练可见完整轨迹。

## 方法

GRU 从当步及历史观测拟合三维信念。逆序训练各时刻的光滑停止头，前向首次超过阈值即停。另用可见事件的中心化增量估计鞅对偶上界。

原始光滑目标沿用未来实现值。修正版显式计入折扣与等待成本。

## 基线适配

Fixed-Threshold 只看挫败程度。Binary-Classifier 逐帧监督持续困难。ReAct-Proactive 用停顿、风险和模型置信度执行观测与行动规则。

## 指标与局限

Timing Regret 使用路径先知收益减实际折扣净收益。每条轨迹恰有一个目标和一次干预，精确时刻的微平均 F1 等于命中率。阈值扫描得到自主性与及时率的前沿面积。过早率为早于目标的比例。未使用 Watch-And-Help 视频。

## 运行

按 [统一环境说明](../EMBODIED.md) 准备数据和模型。单方向恢复命令如下。

```bash
cd /root/autodl-tmp/workdir
source embodied_env.sh
./launch_embodied.sh --only 05_A_DOS
```

[理论审计](THEORY.md) · [实验报告](REPORT.md) · [运行清单](results/run_manifest.json)
