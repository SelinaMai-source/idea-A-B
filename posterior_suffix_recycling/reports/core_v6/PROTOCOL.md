# Core v6 开发协议

基准 `857443a851ea7e1cca891cf5f5c070e7238ece59`。三条线独立执行，历史包和固定评估池保留。本轮固定 CPU 7200 秒上限，执行顺序为 profile、规则与数学检查、R0 学习校准、Oracle 筛查、R0 固定总时间比较。单 GPU 上限 14400 秒，需 CUDA 可用且对应 Oracle gate 通过。源码内容通过确定性压缩快照归档，启动时一并保存 CLI、依赖、输入数据哈希、配置、硬件和预算。完全独立的研究确认未登记。 [冻结配置](../../configs/core_v6/protocol.json) · [执行顺序](../../results/core_v6/execution_order.json)

## R0

三项官方 LIBERO-Goal 子任务沿用 v5 整轨迹 split。用归档 pre-action MuJoCo `states[t]` 重建策略面对 `actions[t]` 时的 15 维本体感觉。Privileged 诊断另加入碗和盘子的 free-joint pose 共 14 维，在线同字段由模拟器当前 qpos 读取。它不属于标准 RGB LIBERO，目标物体掩码、未来状态、成功指示和 reset ID 均不输入模型。增加场景信息前单独检查历史长度。连续控制训练 16 步零 hidden、执行连续 hidden；滚动控制训练与执行同一 16 步上下文，前 15 步因果左填充。校准训练 seeds 661031/661032，每任务 reset 2/5，均执行到 1,500、4,500、9,000。按两个 seed/三个任务平均成功选固定学习器与步数，平局优先更早 checkpoint，其次固定条件顺序。

R0 比较的训练 seed 顺序为 661031、661032、661033。探索性比较用每任务 reset 8/11，与校准池和 probe 池分离。五个方法各有独立 90 秒，记录设置、真实成功、主更新、clone 更新、评分、probe、reset、恢复和切换。所有方法的计时训练完成后，在共同开发比较 reset 上评估。公开评估不占用方法配额，单列耗时。主要固定时间网格为预算的 0、1/2、1，取该时刻已可用模型，对三点以梯形积分。另报告按实际 checkpoint 可用时间的阶梯积分、终值和首个完整 100 步块的等更新对照。配对描述以训练 seed 为重复单位，单 seed 的 task-reset 回合相互配对。末尾超时训练块未计入可用策略。预留最后一个主更新块的估算时间。

探测入账、候选分隔、候选数均受预算约束。开发使用与均匀净胜至少两回合、均值差超过 5pp 的预定启发式做候选切换；候选并列按提案顺序处理。单独保留 Bonferroni baseline bound 的人工校验，未将开发启发式描述为安全改进。1,332 个枚举组合覆盖 n=6/12/24 与 3/4/5 个候选。n=6 时两种界即使对战 uniform 六连胜也不能超过 5pp 门槛，三种 n 中旧规则均无法认证一个完全并列的优胜对手。每个方法可以用自己的剩余预算继续主训练。当前测试回合有限，需真实估计配对 seed 差异后再预注册 +5pp 的检验样本量、主要对照和多重比较处理。未使用 core_v5 最终评价组。 [旧与新规则测试](../../results/core_v6/decision_rule_checks.json) · [区间枚举](../../results/core_v6/bounded_interval_enumeration.csv)

## R1/R2

Oracle 固定同一 256 条状态动作记录、初始零线性策略、三种已知动力学、H=32、batch=16、EMA=0.99。在各条件共用 12 个从未参加学习率挑选的优化 seeds，按配对随机种子对比。谱半径 0.36 是各向同性负对照，0.84 是普通动力学，0.995 加非正则耦合是临界动力学。12 个度量初态与 24 个独立评价初态分开。选择 0.04/0.10/0.20 中在两个开发 seed 的均匀 EMA 下闭环 cost AUC 最小的同一学习率，随后冻结。每 32 更新刷新采样或组块。精确矩检验离线单列成本。固定更新数 256，另独立比较每法 0.10 秒总算法时间；计时次序按 seed 循环。报告闭环 cost、AUC、失败率、更新次数、样本覆盖、评分和有效协方差。

Oracle gate 要求至少一个正常或近不稳定条件中，同更新数的 cost AUC 相对均匀 EMA 和对应 Euclidean 对照都平均改善至少 0.5%，且探索性配对区间下界大于零。负对照平均退化需小于 5%。候选通过的同一条件上，两项等时对照的平均表现也须至少持平。筛查区间未视为多重比较校正后的确认。若原型只赢方差，停止其昂贵机器人估计器。即使通过，也先在开发 reset 上做低秩闭环扰动校准和 Adam+EMA 对照。

## 运行

```bash
bash scripts/run_core_v6_cpu.sh cpu
.venv/bin/python -m psr.core_v6.audit
bash scripts/run_core_v6_single_gpu.sh
bash scripts/run_core_v6_cpu.sh summarize
```

LIBERO 使用原有隔离环境和 core_v5 锁定资源。三个 profile 准备尝试在正式实验前分别发现浮点位姿归一化的机器精度差、旧 XML 的绝对资产路径和 JSON NumPy 整型序列化错误。归档三份尝试的源码与失败摘要。准备修复没有改变动作或成功标签。 [准备尝试](../../results/core_v6/preflight_attempts.json)

交付代码补了非整除块在实际训练入口的零权重填充处理及回归测试。本轮 Oracle 扫描使用可整除的 256/16，分析绑定启动时的源码压缩快照。合成输入的预运行 SHA-256 由固定生成器在试验前写入，并与原始设计文件逐字段核对。 [Oracle 输入指纹](../../results/core_v6/oracle_pre_run_data_manifest.json)
