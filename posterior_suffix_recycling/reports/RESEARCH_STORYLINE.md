# PSR 研究叙事

## 已复核的基础

项目研究的是生成策略中执行等价类能否用于降低训练成本或提高学习效率。完整路径 X、每步的执行前缀 U 和最终效果 Y 必须区分。当前后验实现固定 U。以前的结果显示，真实执行 KL 匹配后平均 score Fisher 在小解析任务上仍可改善方向。固定 Fisher 后改变经验约束主要改变步长。v3.1 在独立种子的 T2 等交互下确认 E 对 terminal 的收益，60 秒结果没有显示稳定时间优势。校准后的 A 停止，标准 Gaussian PPO 为 Pendulum 建立了可学习正对照。 [v3.1 决策](cpu_gate_v3_1/RESEARCH_DECISION.md)

## Core v4 的检验对象

R1 直接改变比率估计中的 nuisance 路径坐标。R2 学习何时停止同一个冻结生成器的计划。R3 研究固定数据池下的互补学习预算。三者的条件和成本不同，分别独立运行。改进条件比率、发现 OPE 偏差或求解组合最优都需要通过各自的真实学习与同成本对照，才能支持进一步应用。 [假设登记](core_v4/hypothesis_registry.md) · [结果](core_v4/RESULTS.md)

## Core v4 独立结果

- **R1** 将中间后缀完整搬运可降低纯 nuisance 方差。强耦合时方差也可从 0.0408 增至 53.5982。partial 在强耦合确认的 5 秒实验胜过 global_1，等交互与等时间均落后于 FPO adapted。当前优先停止这条 ratio-PPO 搬运版本。
- **R2** 的边际 propensity 恒等式和两步 DR 反例通过。真实 H16 learner 的优化承诺与 DR 组合在等交互和 3 秒两种预算都落后于一步 TD 和固定 K=1。保留序列估计校验，用成本更低的一步学习作为后续诊断基线。
- **R3** 的恢复支路在固定总成本下有真实学习信号，bundle 对同探针预算的局部进步 AUC 差 +0.092。3 秒时相对局部进步的优势未获支持，入口偏移场景的等成本 AUC 比最弱阶段优先低 0.168。可研究何时局部组合代理足够准确，当前版本停止扩展。
- **下一步** GPU 仍为 NO_GO。只有跨结构并且在等成本和实际时间上超过强简单对照的假设才需要接入机器人。OHR/GenPO++、off-policy termination/SEAR/DQC 和 DataMIL/SIEVE 仍约束广义 novelty 主张。 [独立决策](core_v4/CORE_V4_DECISION.md) · [近邻与代码](core_v4/literature_and_code_audit.md)

## Core v5 的独立检验

历史 R3 在相同探测与费用下保留组筛选，将 DP 改为均匀交错后，恢复与偏移两场景在既见种子上的 AUC 都提高。新原型在 LIBERO-Goal 三任务训练一个共享 BC-RNN，先检验局部排序，再检验选择后成功和等总时间净收益。CPU 起点有部分闭环成功。该阶段只支持环境与训练管线及单 seed 的机制描述。 [历史审查](core_v5/AUDIT_087e417.md) · [文献边界](core_v5/NOVELTY_BOUNDARIES.md) · [研究决策](core_v5/DECISION.md)

## Core v6 的独立决策

官方 LIBERO 数据的执行前状态可重建因果本体感觉和场景输入。三个任务上，加入 privileged 物体位姿的共享滚动模型在 1,500 步达到 11/12，继续普通训练后闭环表现会回落。三种子真实等时比较中，均匀训练的时间 AUC 领先，DataMIL 适配终值与冻结起点相同。修正的有限更新 selector 绝大多数训练块回退均匀。Oracle 中 M-IS 的方差降低未带来稳定收益，M 分组在近不稳定条件的等时信号未通过 Euclidean 对照门槛。两条固定目标采样原型分开保存，当前均未推进到机器人。 [实验决策](core_v6/DECISION.md) · [文献边界](core_v6/NOVELTY_MATRIX.md)
