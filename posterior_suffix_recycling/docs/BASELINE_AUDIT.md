# Baseline audit

三个论文均核对指定正式发表页，固定官方 SHA 已实际 fetch。完整源文件hash在 third_party.lock.json，缓存不入Git。DPPO/ReinFlow MIT许可证保留。FPO固定仓库根未发现LICENSE，因此不批量vendor它；此项目移植明确记载的CFM/proxy公式，parity从本地下载的原始PyTorch方法AST执行，来源保留。未搭建JAX/Brax系统。

| 名称 | 正式来源 | 固定官方代码 |
|---|---|---|
| DPPO | [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c0749c39aaff9e9e4c91f7118bf21b1e-Abstract-Conference.html) | [irom-princeton/dppo](https://github.com/irom-princeton/dppo/tree/cc7234ad7ff39a8f32de3af903606723a16f0648) |
| ReinFlow | [NeurIPS 2025 Main Conference](https://proceedings.neurips.cc/paper_files/paper/2025/hash/98d6f928497d9eaad9f320fb2db3040d-Abstract-Conference.html) | [ReinFlow release SHA](https://github.com/ReinFlow/ReinFlow/tree/e722e151bed767f3ffef47527cf697f2358af55d) |
| FPO | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3d43cc5692bf68944ee7cd31b97d0c11-Abstract-Conference.html) | [akanazawa/fpo](https://github.com/akanazawa/fpo/tree/418c2554f7cd22d52e14c07d951280929d73bf2f) |

CCF目录显式采用2022版用于本次audit；NeurIPS A，ICLR在该版未列，不用新版本等级冒充2022结论。官方目录入口 https://www.ccf.org.cn/Academic_Evaluation/AI/ 抓取返回405；2022内容交叉核对 https://ccf.atom.im/v6/，目录PDF抓取超时。未把“主会发表”与“在选定CCF目录内”混为一谈，也未宣称三篇都是该版CCF-A。

## 公共适配

本项目独立psr包，不把多个model/agent目录塞入PYTHONPATH。原始设置、适配与内部消融分开命名。所有flow共享本项目256x3、time16的线性CFM BC；critic256x3。旧DPPO flow不存在，不能声称有官方Can/Square lowdim flow checkpoint。本项目自行BC。所有方法H4/K2、obs23/action7，共同数据和窗口曝光预算；取消上游chunk内部自动reset，primitive折扣/GAE实现统一。参数量运行时记录。

## DPPO adapted

阅读固定diffusion_ppo.py、diffusion_vpg.py、mlp_diffusion.py、Can/Square pretrain/finetune configs、env_meta、lowdim/multistep wrappers和download_url.py。原Can/Square预训练512x3 residual MLP，本项目改256x3 plain MLP并共同Mish/time16，属于容量/runner适配。原pretraining epochs不是本项目100k optimizer预算；原Can fine-tune 151 iterations、50env×300 decisions×act4（配置计数约9060000 primitive actions，实际early termination应重新数），Square201×50×400×4（约16080000）。本项目1M探索预算不能声称原论文全复现。

保留cosine beta schedule（包括原NumPy linspace细节）、epsilon BC、D20、ft10、前10步frozen BC/后10步更新策略的denoising MDP、重建x0 clip[-1,1]、Gaussian noise clip±3、sampling/logprob std floor .1；每coordinate logprob clamp[-5,2]后只取reward horizon K并平均，再形成每denoising decision ratio。denoising gamma.99，clip从.001到.01指数插值rate3，advantage minibatch标准化，quantile[0,1]，value loss .5MSE，BC RL regularizer关闭。actor/critic lr1e-4/1e-3，runner公共优化预算；没有使用strict q或PSR noise替代该定义。

## ReinFlow adapted

阅读ppoflow.py/mlp_flow.py/train_ppo_flow_agent.py/Implement.md和Kitchen lowdim config，核实Can/Square公开flow主要为视觉输入。没有下载或虚构官方lowdim flow权重。共同backbone取代原有condition encoder/残差架构；learned noise用共享time embedding（detach）+raw lowdim observation，额外[64,64] Tanh head，logvar经过tanh映射到sigma[.10,.24]，保留可学习探索。L4，means clip[-1,1]、noise clip±3、末步action clip[-1,1]；logprob包含初始density，按L+1和H*A正规化，后clamp[-1,1]，PPO clip.01。entropy rate正规化相同、coef.03，RL BC regularizer关闭。采用Kitchen低维可审计设置作为开发起点，不能声称这是官方Can/Square lowdim配置。actor lr4.5e-5 / critic6.5e-4，固定lr；不启用未经pilot验证的noise decay。与strict组的无clamp Gaussian密度不同。

## FPO adapted

依据gridworld/models/fpo.py、diffusion_policy.py、main.py。共享flow BC；fresh Gaussian初始噪声+Euler10，无每步transition Gaussian噪声。整个raw H*7 chunk作为CFM target，不只prefix，不对执行后的clip动作评分。N50 eps/t和old CFM每次rollout缓存，各PPO epoch复用。CFM per-action-dim MSE均值，old-new逐MC clamp[-3,3]后平均，再exp(clamp(mean,-3,3))；positive_advantage=False。PPO clip.2，学习率按实际预算线性退火，CFM forward microbatch256；所有50样本保留。当前microbatch拆forward可减少临时激活峰值，但保留整批反传graph，不能宣称已有完整GPU显存profile。

## Parity与尚未复现

`scripts/parity.py`从指定SHA文件提取原方法，固定输入比较loss和gradient：FPO.compute_cfm_loss与原proxy AST；DPPO.PPODiffusion.loss；ReinFlow.PPOFlow.loss及get_logprobs（含learned-noise梯度和entropy）。结果见results/parity.json。只比较网络无关核心时注入固定density/critic输出，logprob方法另外使用共享actor/noise head桥接；这不等于原runner全栈parity。端到端sampler/BC和GPU训练数值一致性尚未完整复现，当前不声称baseline完整重现。

内部full_joint_exact、terminal_only_exact、PSR/all-step-mask不是论文baseline。主矩阵里的三论文方法始终写adapted。冻结random MLP与toy仅支持已测实现性质，不是Can/Square算法性能。

## 真实兼容性修复（实际运行）

PyPI Robomimic0.3.0硬导入mujoco_py，真实环境失败。改用官方v0.4.0固定commit `7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9`源码archive（PyPI未发布0.4.0）；版本/hash已进入uv.lock/third_party.lock，保留许可。Mac的native MuJoCo CGL默认路径缺失，lowdim适配在import前默认MUJOCO_GL=disable；无图像任务不需要render。所有失败原始log/JSON保留。

Robomimic标准demonstration state只含模型XML和部分sim state，并不足以无缝恢复训练。真实检查暴露控制器null-space reference/goal、观测采样时钟与solver warm start差异，已增加native mjSTATE_INTEGRATION及数值runtime状态保存。真实下一步状态重放检查见env_smoke.json；完整runner恢复与连续运行对照另见runner_smoke.json（若未完成则以其真实状态为准）。GPU栈未在本机验证。
