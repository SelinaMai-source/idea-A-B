# Posterior Suffix Recycling v0

目标为完整 prefix path U=(U0,...,UL) 的 partial marginalization。H4、预先固定 K2、L4，raw trace 为 [B,L+1,H,7]。采样器从标准 Gaussian 出发，每步 z'=z+v(z,o,l/L)/L+sigma*epsilon，sigma=.05 固定正值。严格组不裁 latent、不裁噪声、不 clamp logp。固定 action transform 只在最终执行前 clip 到 normalized [-1,1] 再反归一化；density 始终评分 pre-transform trace。网络 FP32；Gaussian density、路径求和、logsumexp 为 FP64。

完整密度 p 对初始 noise、每个 transition 的 H×7 坐标求和。q 只删除最后 transition 的 suffix density，即精确积分最终 VL。所有更早 suffix density 都保留。all_step_prefix_mask 是有偏内部消融，不是这个积分。

旧 rollout 冻结完整 actor/噪声/normalizer；从原始 suffix 开始。对固定所有 Ul，定义 xi[-1]=V0，xi[l]=(V[l+1]-mu_old^V[l])/sigma。old policy 递归重建物理 V，接受目标是标准 Gaussian prior 乘所有 prefix transitions 的 likelihood。pCN proposal sqrt(1-rho²)*xi+rho*eta；接受 log(u)<min(0,logLproposal-logLcurrent)。rho=.15 固定，无 reward 筛选，无自适应接受率调参。全部 posterior 操作 no_grad，拒绝保留原状态，使用独立 RNG。

每个 rollout 缓存 M4（原始+3个 Markov 状态），只存活于对应 old checkpoint/PPO updates；以 run_id:primitive_step 和 old 参数 SHA256 记录绑定。每个候选在固定物理 trace 坐标下计算 logq_new-logq_old，log_rbar=logsumexp(ell)-logM。new density 保持梯度，old、obs、trace、advantage 全 detach。先平均 ratio，再对一个 rbar 做一次 PPO clip；不能平均 logratio，也不能逐候选 clip。

```text
rollout using frozen old, preserve raw traces and fixed K
compute chunk rewards and state-value advantages from actual primitive actions
for each trace: reconstruct old innovations; retain original suffix
repeat M-1: pCN proposal; reconstruct with old; accept/reject prefix likelihood
for PPO epochs:
    log ratios = q_new(physical traces) - q_old(physical traces)
    rbar = exp(logsumexp(log ratios) - log M)
    optimize -mean(min(rbar*A, clip(rbar)*A)) plus value loss
discard posterior cache before next rollout
```

M1 严格退化为 terminal_only；K=H 无 suffix 自动只保留1个状态；L1 仍可能有影响 U1 的 V0。四个并行 CPU 环境逐 primitive action 计数。chunk reward 按 gamma^j 加权；bootstrap 用 gamma^kappa。GAE lambda=.95 是 primitive-action 时间单位，因此 recursion 系数为 (gamma*lambda)^kappa。terminated 不 bootstrap；time-limit truncated bootstrap，且截断 GAE 递归。chunk 内不 reset 到新 episode；结束后才为下一个 decision reset。提前结束不改变预先 K 的 U/V 分割。

严格组只改变密度估计器。ReinFlow、FPO、DPPO 保留专属 sampler/proxy，详见 baseline audit。共同 flow BC 可使用 deterministic zero-noise BC anchor，但严格组部署是正 Gaussian transition noise；FPO 部署 fresh initial Gaussian+Euler10，其后无 transition noise。初始评估单独记录 stochastic deployment 与 deterministic anchor；DPPO 所谓 deterministic 仍保留官方非末步 DDPM noise，不能称整个 sampler 无随机性。

理论边界：这是完整 prefix path 的部分边缘化，没有积分掉所有除最终动作之外的隐变量。stationary posterior 支持固定 theta 的 ratio 期望恒等式；相关 M4 不支持机械的1/M方差下降结论。finite-M clipped PPO 有偏，posterior acceptance 高不代表混合好，也不能推导机器人 return 或计算效率一定改善。Rao–Blackwellization 和 pCN 都是既有方法。
