# 01_RA_ACP

在同一 ALFRED 指令序列中交替平静、急促省略、间接撤回、平静，检查固定校准的滑窗偏差是否增大。

## 数据与配对

每个种子对同一 ALFRED 留出划分排出固定序列。困难流按四等分切换，第三段将真实意图改为撤回。其余任务按七个高层操作类别标注。

## 方法

对条件指令直接取得动作概率，分别由熵和撤回概率估计状态。以当前状态到移动均值的距离计算混合率。先预测后更新，阈值可越出单位区间。

原式使用 α 弹球损失，修正版按目标覆盖率使用 1−α。

## 基线适配

KnowNo 在训练指令上用有限样本分位数固定集合。[IntroPlan](https://proceedings.neurips.cc/paper_files/paper/2024/file/8451a20c5a7e0ee5671dda28f7daf7f3-Paper-Conference.pdf) 的适配使用训练样本检索与局部类别歧义重打分，另一半训练数据用于校准。ACI 使用固定步长。

## 指标与局限

滑窗偏差取各完整窗口绝对偏差均值。最差阶段错误率取段最大值。非单元素集合均需确认，成功率按正确动作在集合内计算。覆盖成功假定用户能准确确认，未执行物理动作。

## 运行

按 [统一环境说明](../EMBODIED.md) 准备数据和模型。单方向恢复命令如下。

```bash
cd /root/autodl-tmp/workdir
source embodied_env.sh
./launch_embodied.sh --only 01_RA_ACP
```

[理论审计](THEORY.md) · [实验报告](REPORT.md) · [运行清单](results/run_manifest.json)
