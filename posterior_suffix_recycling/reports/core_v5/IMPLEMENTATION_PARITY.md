# Baseline 算法映射与一致性检查

## Aioli-success ADAPTED

| 上游步骤 | 本地小模型步骤 |
| --- | --- |
| `learn_params_subroutine` 在随机顺序下连续运行以单个技能为主的短块，记录验证任务 loss 的变化为 mixing-law 列。可将非纯技能列解混合。 | 从同一模型与 optimizer 克隆，对每个纯任务数据执行 100 次实际 Adam 更新。列是各目标任务配对完整成功率相对同一起点的差。纯输入矩阵为恒等，无需解混合。丢弃分支，费用归算法。 |
| 对响应按目标任务加总并以指数调整当前数据权重，可选平滑。 | 等权平均目标任务，`softmax(log(w)+0.6*mean(response))`。按每轮重新估计，无 EMA。平均与求和的比例可吸收入步长。 |
| 以当前在线估计的混合继续训练语言模型。 | 用同一中途 checkpoint 做实际主训练，下一轮更新后重新探测。 |

零响应固定点在真实 checkpoint 上精确保持均匀；响应列与方向以原始校准回合和矩阵可核查。模型、任务反馈、顺序干预与梯度支配关系都变了。适配完成，等时六方法强度比较仍未运行。 [锁定上游文件](https://github.com/HazyResearch/aioli/blob/a2361123335cb91d68f5ad86a6c85de7a79e6d5e/trainer/aioli_trainer.py)

## DataMIL-group-meta ADAPTED，BASELINE_UNVERIFIED

| 上游步骤 | 本地小模型步骤 |
| --- | --- |
| 以候选训练示教计数为 datamodel 变量，以留出目标数据的 BC validation loss 作为代理。 | 初始训练任务混合均匀，变量改为三组样本损失权重，留出 validation MSE 按任务等权。 |
| `vjp_robodm` 与 optimizer replay 沿着训练轨迹求影响，累积每样本梯度。附录 B.3 的 MGD 以随机掩码、梯度符号更新 sample counts。 | 组粒度以 `w ± ε(e_i-w)` 做中心差分，正负两路均用相同分层批次和同一完整 Adam 初态重训 100 次，测量穿过有限优化轨迹的权重敏感度。每轮固定在均匀附近测一次。局部实现没有原版 VJP、随机计数迭代或逐示教排序。 |
| 以估计 datamodel coefficients 排序，从先验数据中选前若干样本并训练。 | 选择验证损失导数最负的半数任务组，向上取整，均匀从选中的组执行实际主训练。分数相同按固定组序。候选主训练采用采样型配比，敏感度来自连续加权型配比。 |

解析二次函数的方向导数与中心差分一致。真实共享 checkpoint 上同样的加权更新可精确重放。ε 从 0.15 减半到 0.075 后，三组排序相同，导数最大绝对差约 0.000129。节点检查支持本地实现的数值语义，尚不足以验证对原始逐示教算法的基线强度。未作超过 DataMIL 或 Aioli 原方法的主张。 [本地数值检查](../../results/core_v5/verification_cpu_libero_goal.json) · [上游 LIBERO 入口](https://github.com/UT-Austin-RobIn/datamil/blob/f8fc4abccacd1e2b070e68128a7f2bce98f4b303/datamil/metagradients/do_libero_data_selection_parallel.py) · [上游 VJP](https://github.com/UT-Austin-RobIn/datamil/blob/f8fc4abccacd1e2b070e68128a7f2bce98f4b303/datamil/metagradients/core/vjp_robodm.py)

这些组方法在相同共享模型、同样的训练数据可见范围和固定调参预算中比较。收益仍需在统一算法时间下与简单基线和有效适配基线独立比较。当前专家示教输入未支持 ILID 的多样质量设定。
