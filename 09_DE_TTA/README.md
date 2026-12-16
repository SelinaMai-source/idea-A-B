# 09_DE_TTA

MELD 原始话轮与相同话轮交替遮词。困难流中 TENT 相对 Source-Only 的 Macro-F1 损失是否扩大。

## 数据与配对

MELD 文本流。把连续话轮分为长度为 64 的段，在交替段中用省略号替换偶数位置词。每个标签只供训练或最终评分，任一在线批次均在更新前记录预测。同一对话内才允许时序滤波。

## 方法

对最后隐藏态分组池化，并拼接候选情绪的对数概率。证据头用 Dirichlet 期望负对数似然训练，在线仅优化 LayerNorm。训练样本估计 Fisher 对角元和两个门限。放行样本使用最大证据类别的伪标签。

原式对浓度做指数平滑。修正版只累积折扣后的证据增量并保留单位先验。

## 基线适配

Source-Only 固定参数。[TENT](https://arxiv.org/abs/2006.10726) 更新归一化层。[CoTTA](https://github.com/qinenergy/cotta) 使用均值教师、特征丢弃增强和随机恢复。[EATA](https://github.com/mr-eggplant/EATA) 筛掉不可靠和相似样本并使用锚定。[SAR](https://github.com/mr-eggplant/SAR) 对可靠样本做锐度扰动和恢复。所有方法共享证据头和批次，未复用论文图像训练权重。

## 指标与局限

Macro-F1 固定七类，ECE 用十个等宽置信区间，坍塌率为单类占比至少九成的段比例。诊断使用 TENT 相对冻结头的差中差。遮词衡量信息缺失，无法独立证实人类混合情绪。

## 运行

按 [统一环境说明](../EMBODIED.md) 准备数据和模型。单方向恢复命令如下。

```bash
cd /root/autodl-tmp/workdir
source embodied_env.sh
./launch_embodied.sh --only 09_DE_TTA
```

[理论审计](THEORY.md) · [实验报告](REPORT.md) · [运行清单](results/run_manifest.json)
