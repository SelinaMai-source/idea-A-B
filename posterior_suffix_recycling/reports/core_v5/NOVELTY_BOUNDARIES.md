# 文献边界

七项原始来源及其官方代码按 [提交与压缩包校验和](../../configs/core_v5/upstreams.json) 锁定。本文列出的实现差异是研发选择。其研究价值仍依赖独立复现与同总时间净收益。

| 工作 | 已覆盖问题 | 本地差异与证据缺口 |
| --- | --- | --- |
| Aioli，ICLR 2025 | 将数据配比方法写成 mixing-law 优化，在线估计组间线性响应，指数更新数据混合。 | 本地替换为短期真实任务成功反馈，并从同一 optimizer 状态克隆独立纯组响应。用真实混合更新检查线性外推属于适配和实验问题。还需配对重放验证排序差异可跨训练 seed 重现。 [论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/71cc3acb2578bdd1e52bf9f85bbb1af0-Abstract-Conference.html) · [实现](https://github.com/HazyResearch/aioli/tree/a2361123335cb91d68f5ad86a6c85de7a79e6d5e) |
| DataMIL，ICLR 2026 | 用 datamodel 估计数据对目标策略的影响，以不同子集回归或 replay metagradient 做数据选择。DM-rollouts 已将真实 rollout 成功率作为回归目标。附录 C.1 在 MetaWorld 四个任务中从专家与次优先验中挑前 10%，报告代理相对真实 rollout 的小幅下降。正文个案与完整附录应分别理解。 | 本地用共享 BC-RNN、任务组粒度和验证动作 MSE 做有限 Adam replay 的权重敏感度，再比较实时有限更新的候选排序与付费总时间。任务级中心差分和 probe 策略属于适配。它们对原轨迹级方法的可比强度仍待验证。 [论文](https://proceedings.iclr.cc/paper_files/paper/2026/hash/033d9e8dbbbc0ad90e59222cf1db0fc2-Abstract-Conference.html) · [附录 C.1](https://arxiv.org/html/2505.09603v2) · [实现](https://github.com/UT-Austin-RobIn/datamil/tree/f8fc4abccacd1e2b070e68128a7f2bce98f4b303) |
| CUPID，CoRL 2025 | 用真实评估 rollouts 的回报与 influence functions，估计单条示教对闭环性能的作用并过滤或加入示教。 | 本地干预单位是任务混合和有限个共享 Adam 更新，检验在相同起点及配对 reset 下的实测差异。闭环反馈与数据影响已经被覆盖。是否值得花费重训和 probe 仍待等时实验。 [作者项目](https://cupid-curation.github.io/) · [实现](https://github.com/agiachris/cupid/tree/2941eba9427a3398d3cbe26b10c01e3ece56bd18) |
| TUCO，2026 preprint | 给每条训练示教构造对多个闭环 rollout 的 influence profile，结合目标域回报刻画轨迹 utility，以体积型覆盖优化挑选互补集合。公开了选择器及实验。 | 本地用同环境的现时共享 optimizer 直接训练有限混合，选择成本按算法付费。投影 attribution、性能对齐和互补覆盖均已有先例，现有实验也未比较 TUCO。 [论文](https://arxiv.org/html/2610.05407v1) · [实现](https://github.com/Z-yiwei/tuco/tree/a2e35c0afd9e5233fc8ffe16c7f398ec09ceb1c2) |
| Compute-Constrained Data Selection，ICLR 2025 | 建模数据筛选和微调共同耗费预算时的效用，并给出便宜和昂贵选择方法的计算最优区间。 | 将该预算问题放到机器人在线局部选择中属于适配。是否能在状态随训练改变、probe 需要反复付费的情况下赢得净收益是本地待检验问题。 [论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/5acb720a361eecb34ee62d356859d246-Abstract-Conference.html) · [实现](https://github.com/oseyosey/ccds/tree/deb28a30c9c10892137ff5dc0e8c484f46e4d999) |
| Optimal Multi-Fidelity Best-Arm Identification，NeurIPS 2024 | 在固定臂、给定保真度成本和近似偏差界下建立复杂度下界，提出梯度型渐近最优识别算法。官方补充包有 `nips2024code/algorithms/gradient.py` 与 `envs/multi_fidelity_env.py`。 | 同一 checkpoint 内少量追加 probe 是标准决策手段。训练推进会改变每个臂的目标和便宜评分偏差，原模型的最优性结论不能直接移植。 [论文及官方补充包](https://proceedings.neurips.cc/paper_files/paper/2024/hash/dc9e095f668044e7a0909a4ea3926beb-Abstract-Conference.html) |
| ILID，ICML 2024 | 利用后继状态判别行为结果，提取有益多样示教，再用轻量 BC 训练。 | 当前下载的是三组官方专家示教，未构造专家/非专家标注，因此未运行 ILID。若研究进入混合质量示教，应按其真实输入条件比较。 [论文](https://proceedings.mlr.press/v235/yue24c.html) · [实现](https://github.com/HansenHua/ILID-ICML24/tree/4bb02c95dd698faa2f7f38c38b24eec4c07924ca) |

删除将响应矩阵、在线权重更新、真实成功反馈、互补性、总成本核算、置信区间或二阶展开单独当作创新的表述。保留一个待检验的联合问题，即共享策略每次只允许有限更新时，何时能通过成对的闭环干预修正近似响应排序，且修正足以偿付选择成本。当前证据无法确定该联合问题的 novelty。
