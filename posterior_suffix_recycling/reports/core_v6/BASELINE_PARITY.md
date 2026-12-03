# 对照与估计路径

| 线 | 对照 | 与待检验方法共享的条件 |
| --- | --- | --- |
| R0 学习校准 | 连续本体感觉、滚动本体感觉、滚动本体加 privileged 场景 | 同一轨迹 ID 切分、动作、GRU/Adam 主体、任务采样和 reset。连续版保留逐窗口全时刻监督，滚动版监督同一 16 帧因果输入的末动作。紧邻 reset 时左填充第一帧，训练、执行相同。滚动版也包含示教首 15 个时刻。 |
| R0 时间 | 均匀、均匀加 Adam EMA | 每 seed 同 anchor、同 LR/batch/K、同限时；均匀方法保留主优化器，未请求选择探测。EMA 衰减 0.99，每主训练步更新，只改变训练后用于评估的参数。 |
| R0 时间 | Aioli-success ADAPTED | 从同起点按纯组跑 K 步，配对 success 相对起点为响应，做指数更新。上游连续保留技能块更新，反馈用 validation loss。适配版基于丢弃 clone 和较昂贵真实成功，所有这些调用实际计费。一次开发比较实际测权重，旧线性纯组最高分不能代表执行结果。 |
| R0 时间 | DataMIL-group-meta ADAPTED | 同分组数据与完整 Adam 初态。用同批次从均匀组权重做正/负 perturbation，K 步后量化 validation BC 敏感度，固定取前两组。原论文为逐示教计数和 VJP replay，可做多轮数据子集迭代。当前中心差分校验支持适配的数值语义，原版强度未验证。 |
| R0 时间 | 修订 finite-update | 实际推荐进入候选，另含两个固定替代和均匀。测试使用与 Aioli 校准不同的 probe IDs。固定均匀作为 fallback，候选可靠同优时按预登记次序处理；开发阈值另记为启发式。 |
| R1 Oracle | 均匀+EMA、Euclidean IS+EMA | 同一离散目标、基础模型、初始化、更新批量、重放数据、EMA 和固定的学习率。两种 IS 用相同底板和刷新频率，只有 score 使用的度量不同。 |
| R2 Oracle | 随机等容量块+EMA、Euclidean balanced blocks+EMA | 相同均匀有放回的块采样协议，随机块无梯度扫描开销。Euclidean 组块和 $M$ 组块的布局算法相同，只替换度量。 |

Oracle 的 full-batch EMA 明确作为付费诊断，未参与最强可部署对照判断。R1/R2 相互独立，不复用对方的分布、分组或改进。Oracle 的模拟器参数和评估初态固定在公开运行源码及原始设计文件中。真实机器人未完成采样对照时，不能把其 Oracle 结果归到机器人、Adam 或原始论文的基线。 [旧适配源码审查](../core_v5/IMPLEMENTATION_PARITY.md)
