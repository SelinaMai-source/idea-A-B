# CPU gate v1 预先登记协议

固定配置见 configs/cpu_gate_v1/protocol.json。仅 CPU FP32 actor 与 FP64 密度、解析基准和 guide。此前 GPU 队列与历史结果不参与。最终 seed 全部与开发 seed 隔离，评估使用另一个固定序列，确认阶段不重选。预算预设选项中优先 8192，以代表性完整 update/评估吞吐核对 4 小时含确认的可行性，再启动学习开发；硬限制 8 小时。按 seed 交错方法，单独记录 BC、机制、训练、评估和汇总。T1 单位为 context，T2 以 primitive step 为准，保持相同预算按可观察评估区间比较。

线性参考使用 H4/K2/L4/A7、sigma=.05、固定 Q/w、c=0/.05/.2，tail-only 与 shared 方向及固定线性 reward。所有设置都计算 full、terminal、partial oracle 与 final oracle，外层独立 MC 验证 score 方差。共同 joint KL .02/.1/.5 导出位移；分别报告 clipping 激活、对相应 oracle 的 value 和梯度差。IID M4 是理想混合参照。非线性随机网络及固定 T1 BC 使用相同种子配对，参照是配对 terminal 与单一固定长链近似，按外层 draw 统计，不称 exact。用全参数单样本梯度 trace covariance 与固定投影，不使用梯度 norm 代替方差。D 触发需至少两个非零耦合设置 Gp≤10%、Gf≥25%、差≥15pp。

M4 初始候选按请求的 12 个设置。A、B、C 分别从本族按两个非线性场景 trace covariance 的平均相对改善选择一名；A/B 的候选接受率需大于零、参数和密度必须有限，C 使用 soft 与配对 hard。两条最高改善路线额外测 M2/M8，主学习仍使用 M4。组合仅 A+C 和 B+C，均保留对应 hard、组成 singleton、terminal。只有开发 T1 regret AUC 较最佳组成 singleton 至少下降 1%，且至少 2/3 配对 seed 改善，组合才能成为候选。最终最多两个，以开发 T1 AUC 优先，简单者优先；至少保留表现最好的合法组件进行独立确认以测量上限，基线不参加组件筛选。T2 确认使用 T1 champion、terminal、原 PSR、FPO；各方法 lr 独立用 T2 开发种子选择。

T1 四维均匀 context，H4/K2，平方 reward 和 clip 按请求。固定 4096 train 和 1024 val 次优示教。两份各 1000 steps 的 2×64 BC 共享数据与 batch 顺序，各自 CFM 与 epsilon 目标。T2 pinned two_walls 官方 25×25，二维状态/动作、100 steps，H4/K2 改造，保留官方 reset 双抽样、clip/round、上下两端奖励。γ=.99，λ=.95 按 primitive step，实际 kappa 处理终止与截断。评估 seeds/contexts 固定，末尾 checkpoint 唯一最终指标。

各 baseline 同等 lr {1e−4,3e−4} 名额，统一 PPO clip=.2 用于严格组及 FPO；ReinFlow 和 DPPO 保留各自官方 .01 和 denoising clip schedule，以保真为先。FPO 固定 50 个 CFM 点及原 proxy。T1 主指标 regret AUC，T2 为 discounted return AUC。训练 seed 为独立单位，配对 t 区间、差值、Cohen dz 与 Holm。T1 需胜过 terminal 和三个论文 baseline、Holm p<.05 且最强论文基线相对改善≥10%。T2 非劣界为 2 个绝对 discounted-return AUC。时间共同覆盖比较按实际曲线插值，不外推已结束方法；正式额外时间匹配没有执行时标 NOT_RUN。无 GPU 或机器人优越性声明。
