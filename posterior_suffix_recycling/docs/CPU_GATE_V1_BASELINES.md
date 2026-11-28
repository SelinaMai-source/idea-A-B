# CPU gate v1 官方代码适配说明

源 SHA 与 core parity 见 results/cpu_gate_v1/correctness.json。三方法标注 official-code-adapted small-task comparison。所有方法使用实际两层 64 单元的 actor 和 critic，同等 lr 搜索、rollout、epoch 与评估预算。T1 flow 家族共享同一份 flow BC，DPPO 使用同数据的 diffusion BC。各 sampler 初始回报有差异，因此报告初始、改善量与终点。

- DPPO 保留 D20、ft10、基础路径早期冻结、截断 DDPM 噪声、log density clip/mean、denoising advantage discount 与 step-specific clipping。K2 前缀是共同 reward horizon。按每个小任务 minibatch 预算展开 denoising decisions。原作者任务和 rollout 长度均不同。
- ReinFlow 保留四步逐步学噪声、噪声范围、转移均值和随机噪声剪裁、逐路径 joint likelihood 归约、logprob clamp、entropy 正则及 .01 clip。噪声模型输入改成同一任务实际 obs_dim。本轮数据和小网络替换官方任务配置。
- FPO 保留 fresh initial Gaussian、Euler10、每 transition 固定 50 个 CFM ε/t 和旧损失重用、逐项 clip 后均值再 exp、.2 PPO clip、线性 lr 衰减。小任务多动作块按整个 raw action block 做 CFM，环境 reward 只使用执行前缀。GridWorld 原生 H1/K1，T2 显式 H4/K2。零初始噪声仅用于明确标注的诊断入口，学习与正式评估均采用原采样语义。

T2 基于 pinned 文件的原始 reset 和 step。去除构造器四条 matplotlib 创建语句，复用由同一上游配置计算出的只读奖励图与位置集合。原 reset 先按 initial_cells 掩码抽样，再覆盖为第二次非 goal/death 抽样，two_walls 保留这两次抽样及 RNG 消耗。25×25，二维 obs/action，目标为上下各两行，100 步，clip→round，目标奖励 20。训练逐步调用 upstream。评估预枚举 upstream 的九种整数动作转移，再按相同顺序批量评价，保留 reset、reward、kappa 和结束条件。没有启动原 W&B、长预算或绘图入口。
