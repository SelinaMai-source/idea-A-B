# PSR 新颖性审计

审计日期为 2026-11-29。已有工作的重叠足以排除「首次通过边缘化降低生成策略梯度方差」和「首次在扩散强化学习中估计边缘策略比」两类宽泛主张。最接近的区别是动作块执行产生的结构化条件变量，以及哪些潜变量值得按实际计算成本积分。

| 一手来源 | 与本项目的关系 |
|---|---|
| [Marginal Policy Gradients](https://arxiv.org/abs/1806.05134) | 用作用于环境的动作变换诱导边缘策略，建立梯度条件平均与方差控制。PSR 的执行前缀是相关实例，路径坐标只改变被积分的变量。 |
| [Rethinking the Design Space …](https://proceedings.mlr.press/v306/choi26o.html) | ICML 2026 将 rollout、估计器、目标分开，比较由最终样本构造的 ELBO 似然估计。支持把估计器与训练对象独立进行消融，应用任务、目标与估计方法不同。 |
| [Unified Path-Space View v3](https://arxiv.org/html/2608.14430v3) | 最接近的理论重叠。从路径重要性采样出发，推导条件价值梯度，并比较单样本与带旧后验 anchor 的核估计。PSR 则对完整动作块前缀路径的密度比做条件平均，并以 MH 更新被积分的 latent。共同点是路径采样、条件平均与真实 rollout anchor，估计对象与计算方式不同。 |
| [FEROM](https://arxiv.org/abs/2611.10369) | 对 masked diffusion LM 的内生离散 reveal order 做边缘优化。与 PSR 都将生成过程中的潜选择积分出去，潜空间及计算方式有别。 |
| [Effect-Marginal Policy Optimization v1](https://arxiv.org/html/2610.29427v1) | 按环境 effect 对语言响应分组并共享策略比，说明环境等价类与梯度更新错配。GridWorld 的取整效应比当前 raw-prefix 条件更粗，现有 PSR 没有按这些 effect cell 积分。 |
| [Cotter 等 pCN](https://arxiv.org/abs/1202.0709) | Gaussian prior 可逆 proposal。global/block 的原理已知，按动作位置切块只是本任务的结构应用。 |
| [Delmas 与 Jourdain](https://arxiv.org/abs/math/0611949) | 串行 waste recycling 方差结论有条件。这里的独立 fork 条件均值由基础全方差直接得到，保证对象局限于配对 hard fork 的未剪裁估计。 |
| [DPPO](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c0749c39aaff9e9e4c91f7118bf21b1e-Abstract-Conference.html) · [固定代码](https://github.com/irom-princeton/dppo/tree/cc7234ad7ff39a8f32de3af903606723a16f0648) | denoising MDP 的分步似然及 PPO。 |
| [ReinFlow](https://proceedings.neurips.cc/paper_files/paper/2025/hash/98d6f928497d9eaad9f320fb2db3040d-Abstract-Conference.html) · [固定代码](https://github.com/ReinFlow/ReinFlow/tree/e722e151bed767f3ffef47527cf697f2358af55d) | 可学习噪声生成路径及联合路径似然。 |
| [FPO](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3d43cc5692bf68944ee7cd31b97d0c11-Abstract-Conference.html) · [固定代码](https://github.com/akanazawa/fpo/tree/418c2554f7cd22d52e14c07d951280929d73bf2f) | CFM loss proxy 和独立初始 Gaussian ODE 采样。 |
| [ReFPO v1](https://arxiv.org/html/2606.21086v1) | FPO 的 Reflow 正则化，包含 GridWorld 与一阶推理。附录 A 声称补充材料提供源代码，检查 arXiv 页面与按标题/作者查询后未核验作者实现或正式发表信息。状态 CODE_NOT_VERIFIED，未加入基线。 |

本轮延续既有审计所用 2022 年第六版 CCF 推荐目录作为记录口径，NeurIPS A，ICLR 在该版本未列。会议发表由其官方 proceedings 单独核验，本审计还纳入不受 CCF 目录限制的历史理论与预印本。CCF 在 2026 年 3 月发布第七版，本报告不混用版本。 [CCF 官方目录及版本发布](https://www.ccf.org.cn/Academic_Evaluation/By_category/2026-03-05/861526.shtml) · [2022 版目录对照](https://ccf.atom.im/v6/)

## 候选评估

- **Action-block pCN**。为避免高维同步扰动造成接受困难，按未执行动作位置轮换更新。最接近原始 pCN 和路径空间的多样本估计，区别只有将块对齐执行结构。两个非线性场景验证梯度协方差收益，学习与时间比较见 RESULTS。还缺少跨动作维度、跨任务、相同 forward 预算下分块优于全局提议的证据。
- **Gaussian guide**。在大位移 pCN 拒绝或慢混合时，用零 anchor 的局部曲率构造独立 proposal，再用完整 MH 修正。线性精确性来自 Gaussian 代数，和近似 Gaussian independence MH 重叠。两组非线性数据与成本分解检验了迁移效果。非线性低接受率与 Jacobian 开销仍可能抵消改善。
- **Soft fork**。对共享父样本的接受随机性进行配对条件平均。配对枚举验证数学身份。需要软评分额外 proposals，且复用已知 Rao–Blackwellization。最接近 waste recycling 和已有路径空间加权，独立分支只决定保证适用范围。
- **A+C 与 B+C**。只有相对最佳组成组件有配对学习收益才值得保留。在相同的终端边缘化框架复用现成采样器与接受权重，仍需额外的实证差异来支持研究贡献。
- **Final-prefix bridge**。与 Unified Path-Space View 共享生成路径条件推断的思想。线性 probe 验证末端保持与 K=H 仍有轨迹自由度。双 oracle 未触发，所以还没有非线性或学习证据。即使后续有效，亦须区分通用路径积分与未执行动作的作用。

当前能辩护的是一项关于「哪些边缘化目标与采样组件值得付成本」的实证研究。单独把已知 MH、pCN 和条件平均移入动作块 PPO，贡献不足。更强的主张需要展示结构特定收益、可重复持平计算比较，以及为何更粗的环境 effect 条件或更廉价似然代理不足。
