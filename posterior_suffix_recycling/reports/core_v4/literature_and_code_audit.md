# Core v4 文献与代码核查

复核日期 2026-12-02。所列全文均取得并阅读相关方法部分。主会状态来自正式论文页或 PDF。源码状态来自固定路径与哈希。机器人原生复现本轮为 NOT_RUN。

| 路线及来源 | venue 核查 | 核心实现与区别 |
| --- | --- | --- |
| R1 · [On Reparameterizing the Score Function](https://arxiv.org/html/2610.24188) | 预印本，主会未核实 | 传播对生成 history 的梯度，直接相加通常有偏，OHR 以控制变量处理。相关风险是已发表的生成 history 梯度思路。本轮条件搬运固定 U 并以密度比率为目标。核心公开代码未核实。 |
| R1 · [GenPO++](https://arxiv.org/html/2606.06967) | 预印本，主会未核实 | 可逆 ODE history 扩展及固定行列式使比率可计算。论文参考代码含 GenPO、PolicyFlow 和 FPO，当前未核实 GenPO++ 核心实现。R1 处理带噪路径的固定 U 部分变换，目标函数仍有 clipping gap。 |
| R1 · [FPO](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3d43cc5692bf68944ee7cd31b97d0c11-Abstract-Conference.html) | ICLR 2026 正式 | 审核固定 IsaacLab 的 CFM 差与逐样本指数 PPO。移植版记为 FPO adapted。共同单 CFM 样本、无额外 clamp 区域内 actor loss 与梯度一致。多样本时适配先平均 log 比率，与此 pin 的逐样本 PPO 有可测差异。 |
| R1 · [DPPO](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c0749c39aaff9e9e4c91f7118bf21b1e-Abstract-Conference.html) | ICLR 2025 正式 | 固定 finetune 源记录 diffusion chain、累计回报与原 PPO 学习结构。已有项目适配与许可保持可追溯。本轮没有把 DPPO 原生移植到小 contact 环境。 |
| R2 · [Value-Guided Adaptive Action Chunking](https://arxiv.org/html/2605.10044v2) | 作者标为 NeurIPS 2026 PTA Workshop camera-ready | causal Transformer 为候选长度预测 action value，控制当次执行长度。它提供选择长度的直接近邻。核心代码未核实。 |
| R2 · [SEAR](https://arxiv.org/html/2603.01891v3) | 预印本，主会未核实 | 两条实际固定路径涵盖 SAC 训练与 ACFQL 的多步目标，存在真实核心代码。冻结生成器上的行为承诺混合与 reactive target 是更窄的估计问题。 |
| R2 · [DQC](https://openreview.net/pdf?id=aqGNdZQL9l) | ICLR 2026 正式 | 已读实际长回退与短 chunk 蒸馏损失。原生 DQC 解耦 critic 与 actor 的 chunk 长度。冻结生成器的 meta-action 与原方法的信息条件、训练边界不同。 |
| R2 · [Doubly Robust OPE](https://proceedings.mlr.press/v48/jiang16.html) · [off-policy termination](https://cdn.aaai.org/ojs/11740/11740-13-15268-1-2-20201228.pdf) · [Retrace](https://proceedings.neurips.cc/paper/2016/file/c3992e9a68c5ae12bd18488bc579b30d-Paper.pdf) | ICML 2016、AAAI 2018、NeurIPS 2016 正式 | 序列 DR、行为与目标终止解耦及 Retrace 都是已有结果。本轮只检验特定承诺混合下的因果 propensity 和真实采集效率。 |
| R3 · [DataMIL](https://proceedings.iclr.cc/paper_files/paper/2026/hash/033d9e8dbbbc0ad90e59222cf1db0fc2-Abstract-Conference.html) | ICLR 2026 正式 | metagradients 脚本使用权重、VJP、优化器和 replay。其离线任务损失可替代环境 rollouts。本轮许可付费的训练池 reset，检验有限更新组合，不能直接声称超过 DataMIL。 |
| R3 · [SIEVE](https://arxiv.org/html/2607.06442) | 预印本，主会未核实 | 固定 `select.py` 实际识别 primitive/transition、分配覆盖，再选择样本。本轮结构覆盖是简化控制。任何结构组包主张需要胜过这类便宜对照。 |

近期主会条目为选择原理和合理控制提供依据。FPO adapted 是实际运行的论文适配比较。其余代码用于界定 novelty 与设定差异。普通换元、Jensen、DR 和 DP 均是已有工具。正式确认以 toy 的实际回报与成功率为界。

[固定路径和哈希](../../configs/core_v4/upstreams.json) · [代码检查和 loss/gradient 数值](../../results/core_v4/source_audit.json)
