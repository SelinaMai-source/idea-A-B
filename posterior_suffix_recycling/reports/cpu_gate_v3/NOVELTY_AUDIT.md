# v3 近邻工作与实现审计

复核日期 2026-12-01。Novelty 为 **NOT_ESTABLISHED**。v2 的 shared rank8 在 T1 Protocol B 超过 FPO，相对 global_1 的优势未获可靠支持。v2 固定时间证据来自 Protocol A 的短预算。T2 的 FPO 领先 v2 PSR。历史 E sampler 固定的是 $U$。

| 来源 | 已处理的问题 | 对 v3 主张的限制 |
| --- | --- | --- |
| [IWAE](https://arxiv.org/abs/1509.00519) | IID importance weights 的 log 均值形成更紧变分界。 | A 的 Jensen、删一论证和多样本 log-mean 有直接先例。可检验区别是旧后验下的执行前缀 KL。 |
| [TruDi](https://arxiv.org/abs/2606.15260) | 对生成轨迹整体约束，给出成本可控的 trust region。 | A 需在同目标、同候选的 mean-log 约束与便宜联合 KL 下证明收益。 |
| [Marginal Policy Gradients](https://arxiv.org/abs/1806.05134) · [CAPG](https://proceedings.mlr.press/v80/fujita18a.html) | 积分执行等价类以降低 score 方差。 | 多阶段路径的 $U$ 条件需要证明实际有限更新优势。 |
| [ROLR / RASCAL](https://arxiv.org/abs/1805.12244) | 以联合 ratio 与 score 回归边缘量。 | B 的 raw-ratio MSE 总体目标是这一思路的应用，cross-fitting 提供指定折之间的标签隔离。 |
| [PPO hinge 理论](https://arxiv.org/abs/2312.12065) | 带符号优势与比率的 hinge 视角。 | B 需由执行 marginal gate 的实证优势和误差边界支撑。 |
| [PolicyFlow](https://arxiv.org/abs/2602.01156) | 用连续流 variation 构造 policy update。 | v3 保留 midpoint ODE、冻结 old flow 的速度差、可学习 Gaussian 增量及 PPO clipping，关闭可选 Brownian 正则，初始增量标准差 0.10。 |
| [Flow-DPPO](https://arxiv.org/abs/2606.11025) | transition KL 和 advantage 方向共同决定 mask。 | v3 采用 strict Gaussian 转移及 .01 的 per-coordinate KL 阈值，保留上游 mask、ratio 与归约，可选 reference 惩罚为 0。 |
| [DoobPO](https://arxiv.org/abs/2610.28990) | Doob transform 漂移匹配与 RoboMimic 实现。 | JAX 路线学习 ratio 后做归一化和加权 velocity matching。已核对 RoboMimic Can/Square 配置，native DoobPPO 用于后续机器人对照。 |
| [Fisher Decorator](https://arxiv.org/abs/2604.17919) · [TRQAM](https://github.com/yonghdong/trqam) | 局部 transport 和 trust-region Q adjoint 改善 flow actor。 | Fisher 几何已有先例。审查了 fidec.py 和 trqam.py。 |
| [AAC](https://openaccess.thecvf.com/content/CVPR2026/papers/Liang_Adaptive_Action_Chunking_at_Inference-time_for_Vision-Language-Action_Models_CVPR_2026_paper.pdf) | 推理时根据动作不确定性改变分块长度。 | C 针对固定 executor 的训练 likelihood。当前证据来自可解析选择。 |
| [DBPO](https://arxiv.org/abs/2604.03540) · [RoMAN-Flow](https://arxiv.org/abs/2608.20208) | 一步策略的条件 rollout likelihood 与自回归可计算动作似然。 | 既有方案从部署成本和密度可计算性出发，要求实际比较成本。 |
| [Unified Path-Space View](https://arxiv.org/html/2608.14430v3) · [BR-SNIS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/04bd683d5428d91c5fbb5a7d2c27064d-Abstract.html) | 后验 anchor 和条件平均提供已有方差缩减。 | 路径重用的研究证据应来自执行专属目标与真实学习。 |

PolicyFlow 和 Flow-DPPO 的 loss/梯度通过固定上游函数的共同输入 parity，最大误差为 0。PolicyFlow midpoint endpoint 最大差为 $2.98\times10^{-8}$。适配的 sampler 和任务设置与原文大规模训练分别归档。DPPO、ReinFlow 和 FPO 复用已有核心。T2 和 Pendulum 的 DPPO/ReinFlow 为从头训练的小任务诊断。 [v2 baseline audit](../../docs/CPU_GATE_V2_BASELINES.md) · [固定代码与哈希](../../configs/cpu_gate_v3/upstreams.json) · [许可](../../licenses/cpu_gate_v3/) · [parity](../../results/cpu_gate_v3/upstream_parity.json)
