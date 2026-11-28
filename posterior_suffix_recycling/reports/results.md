# PSR v0：实际结果

**尚未完成 baseline 优越性验证。** 主实验缺少 CUDA GPU；下列空缺没有用 toy、随机策略或未完成 run 替代。

环境：macOS-14.5-arm64-arm-64bit；Python 3.10.22；PyTorch 2.4.0；CUDA available=False。

| task | method | 完整 RL seeds | 实际 primitive steps（总计） | final success mean | AUC mean | status |
|---|---|---:|---:|---:|---:|---|
| can | full_joint_exact | 0 | 0 | — | — | BLOCKED_COMPUTE |
| can | terminal_only_exact | 0 | 0 | — | — | BLOCKED_COMPUTE |
| can | psr_m4 | 0 | 0 | — | — | BLOCKED_COMPUTE |
| can | reinflow_adapted | 0 | 0 | — | — | BLOCKED_COMPUTE |
| can | fpo_adapted | 0 | 0 | — | — | BLOCKED_COMPUTE |
| can | dppo_adapted | 0 | 0 | — | — | BLOCKED_COMPUTE |
| square | full_joint_exact | 0 | 0 | — | — | BLOCKED_COMPUTE |
| square | terminal_only_exact | 0 | 0 | — | — | BLOCKED_COMPUTE |
| square | psr_m4 | 0 | 0 | — | — | BLOCKED_COMPUTE |
| square | reinflow_adapted | 0 | 0 | — | — | BLOCKED_COMPUTE |
| square | fpo_adapted | 0 | 0 | — | — | BLOCKED_COMPUTE |
| square | dppo_adapted | 0 | 0 | — | — | BLOCKED_COMPUTE |

完整逐 seed 表：[main_comparison.csv](../results/main_comparison.csv)。`0 steps` 是执行计数，成功率缺失为 —。未达到 80% 写 NOT_REACHED；未运行不计算该指标。

## 数学验证（CPU，独立旧 rollout）

| estimator | gradient mean | sample variance | 理论 mean / variance |
|---|---:|---:|---|
| full_joint | 1.003576 | 2.990979 | 1 / 3 |
| terminal_only | 1.003576 | 2.990979 | 1 / 3 |
| all_step_prefix_mask | 0.000000 | 0.000000 | 0 / 0 |
| exact_marginal | 0.999932 | 1.996548 | 1 / 2 |

N=200,000；pCN M4 acceptance=0.952277；条件 residual variance=0.498752（理论0.5）；ratio mean error=0.00023618，95% MC interval=[-0.0007120816730739326, 0.0011844411695215839]。相关 M4 样本不等于4个独立样本。

未训练 MLP 诊断：acceptance=0.972656，suffix RMS movement=0.182074，posterior batch512 CPU cost=0.033097s。梯度投影和逐方法耗时见 [原始诊断](../results/frozen_diagnostics.json)，这些不是机器人训练结果。

## 上游与环境验证

- fpo_CFM: {'loss_max_abs_error': 0.0, 'gradient_max_abs_error': 0.0, 'status': 'PASSED'}
- fpo_PPO_proxy: {'loss_max_abs_error': 0.0, 'gradient_max_abs_error': 0.0, 'status': 'PASSED'}
- dppo_actor_loss: {'loss_max_abs_error': 0.0, 'gradient_max_abs_error': 0.0, 'status': 'PASSED'}
- reinflow_actor_loss: {'loss_max_abs_error': 0.0, 'gradient_max_abs_error': 0.0, 'status': 'PASSED'}
- reinflow_logprob_entropy: {'loss_max_abs_error': 3.5775826745521044e-11, 'gradient_max_abs_error': 8.677170093562836e-12, 'status': 'PASSED'}
- dppo_DDPM_mean: {'loss_max_abs_error': 0.0, 'gradient_max_abs_error': 2.168404344971009e-19, 'status': 'PASSED'}
- can real environment smoke: {'task': 'can', 'status': 'PASSED', 'obs_dim': 23, 'action_dim': 7, 'primitive_steps': 10, 'chunks': [{'kappa': 2, 'reward': 0.0, 'terminated': False, 'truncated': False}, {'kappa': 2, 'reward': 0.0, 'terminated': False, 'truncated': False}, {'kappa': 2, 'reward': 0.0, 'terminated': False, 'truncated': False}, {'kappa': 2, 'reward': 0.0, 'terminated': False, 'truncated': False}], 'restore_max_abs': 0.0, 'normalization_available': True, 'wall_seconds': 3.223540375009179, 'note': 'Zero-action real MuJoCo viability check; not trained-policy performance.'}
- square real environment smoke: {'task': 'square', 'status': 'PASSED', 'obs_dim': 23, 'action_dim': 7, 'primitive_steps': 10, 'chunks': [{'kappa': 2, 'reward': 0.0, 'terminated': False, 'truncated': False}, {'kappa': 2, 'reward': 0.0, 'terminated': False, 'truncated': False}, {'kappa': 2, 'reward': 0.0, 'terminated': False, 'truncated': False}, {'kappa': 2, 'reward': 0.0, 'terminated': False, 'truncated': False}], 'restore_max_abs': 0.0, 'normalization_available': True, 'wall_seconds': 2.4512284994125366, 'note': 'Zero-action real MuJoCo viability check; not trained-policy performance.'}
- can MH data: VALIDATED; trajectories=300, transitions=62756
- square MH data: VALIDATED; trajectories=300, transitions=80731

## 工程 smoke（不进入主矩阵）

| task | BC family | optimizer steps | validation loss | status |
|---|---|---:|---:|---|
| can | flow | 2 | 1.215494 | CPU_SMOKE_BC |
| can | diffusion | 2 | 0.992343 | CPU_SMOKE_BC |
| square | flow | 2 | 1.187188 | CPU_SMOKE_BC |
| square | diffusion | 2 | 0.992342 | CPU_SMOKE_BC |

以下短运行使用2步BC初始化，验证真实runner、sampler/loss与恢复路径。不能用这些episode结果比较算法优劣。

- full_joint_exact: {'status': 'COMPLETE', 'primitive_env_steps': 16, 'optimizer_steps': 2, 'failure_reason': None}; 恢复/连续actor最大差=None。
- terminal_only_exact: {'status': 'COMPLETE', 'primitive_env_steps': 16, 'optimizer_steps': 2, 'failure_reason': None}; 恢复/连续actor最大差=0.0。
- psr_m4: {'status': 'COMPLETE', 'primitive_env_steps': 16, 'optimizer_steps': 2, 'failure_reason': None}; 恢复/连续actor最大差=None。
- reinflow_adapted: {'status': 'COMPLETE', 'primitive_env_steps': 16, 'optimizer_steps': 2, 'failure_reason': None}; 恢复/连续actor最大差=None。
- fpo_adapted: {'status': 'COMPLETE', 'primitive_env_steps': 16, 'optimizer_steps': 2, 'failure_reason': None}; 恢复/连续actor最大差=None。
- dppo_adapted: {'status': 'COMPLETE', 'primitive_env_steps': 16, 'optimizer_steps': 10, 'failure_reason': None}; 恢复/连续actor最大差=None。

初始失败尝试的原始记录全部保留。真实Can/Square环境恢复验证、依赖导入、headless进程继承问题与修复见 validation_issues.json 及 *_failed.* / *_restore_mismatch.*。正式BC100k、K1/2/4初始化完整评估、131072-step六方法pilot、冻结BC梯度诊断、主矩阵和同时间扩展均未完成。

## 结论边界

| 判断 | 状态 | 证据 |
|---|---|---|
| implementation_correctness | 支持（已测范围） | CPU 数学与 core parity，完整 GPU 训练尚未验证 |
| posterior_mechanism_evidence | 支持（toy 层面） | stationary posterior / ratio / biased mask 诊断 |
| advantage_over_terminal_only | 未完成 | 无完整机器人训练 seeds；不能判定 |
| advantage_over_reinflow | 未完成 | 无完整机器人训练 seeds；不能判定 |
| advantage_over_fpo | 未完成 | 无完整机器人训练 seeds；不能判定 |
| advantage_over_dppo | 未完成 | 无完整机器人训练 seeds；不能判定 |
| interaction_efficiency | 未完成 | 无完整机器人训练 seeds；不能判定 |
| compute_efficiency | 未完成 | 无完整机器人训练 seeds；不能判定 |

三 seed 属探索性比较，固定 BC，不包含预训练 seed 不确定性。训练 seed 是统计单位；评估 episodes 不是独立训练实验。相同交互和时间预算均暂无可比较机器人数据，因此不能判断两者结论是否一致。

## 图

![success_vs_steps](figures/success_vs_steps.png)
![success_vs_time](figures/success_vs_time.png)
![paired_difference](figures/paired_difference.png)
![posterior_diagnostics](figures/posterior_diagnostics.png)
![toy_gradients](figures/toy_gradients.png)
