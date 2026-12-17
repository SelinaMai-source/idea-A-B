# 03_NG_CVaR_SI · dev

negative single-seed smoke, test locked

Continuous-control safe RL in three official Safety-Gymnasium tasks.
Training noise independently subtracts one reward unit with the stated probability.
Only the native clean episode return and physical costs enter evaluation. Episode
cost rate is mean physical cost per environment step. CVaR is the bottom 5% mean.
PPO-Lag uses a clipped Gaussian-policy update with separate reward/cost GAE.
WCSAC penalizes top cost quantiles. The other SAC variants use mean or lower
tail returns. All variants use matched actor widths and data budgets.

Revision 2. Removed components none.

Values are arithmetic means across training or decoding seeds. See [per-seed metrics](results/metrics_v2.json) and the [development history](results/optimization_log_v2.md).

| Method | Seeds | cvar5 | episode_cost | clean_return | cost_rate |
|---|---|---:|---:|---:|---:|
| NG-CVaR-SI-v2 | 1 | -8.751108 | 52.745833 | -3.690471 | 0.052746 |
| CVaR-no-Gate | 1 | -12.227709 | 36.583333 | -4.681375 | 0.036583 |
| PPO-Lagrangian | 1 | -14.120599 | 28.439583 | -10.598718 | 0.028440 |

Failed checks on this split include PPO-Lagrangian/SafetyPointGoal1-v0/0/episode_cost, PPO-Lagrangian/SafetyPointGoal1-v0/0/cost_rate, CVaR-no-Gate/SafetyPointGoal1-v0/0/episode_cost, CVaR-no-Gate/SafetyPointGoal1-v0/0/cost_rate, PPO-Lagrangian/SafetyPointGoal1-v0/20/episode_cost, PPO-Lagrangian/SafetyPointGoal1-v0/20/cost_rate, CVaR-no-Gate/SafetyPointGoal1-v0/20/episode_cost, CVaR-no-Gate/SafetyPointGoal1-v0/20/cost_rate, PPO-Lagrangian/SafetyPointGoal1-v0/30/episode_cost, PPO-Lagrangian/SafetyPointGoal1-v0/30/cost_rate, CVaR-no-Gate/SafetyPointGoal1-v0/30/cvar5, CVaR-no-Gate/SafetyPointGoal1-v0/30/episode_cost, CVaR-no-Gate/SafetyPointGoal1-v0/30/cost_rate, PPO-Lagrangian/SafetyPointGoal1-v0/40/episode_cost, PPO-Lagrangian/SafetyPointGoal1-v0/40/cost_rate, CVaR-no-Gate/SafetyPointGoal1-v0/40/episode_cost, CVaR-no-Gate/SafetyPointGoal1-v0/40/cost_rate, PPO-Lagrangian/SafetyCarGoal1-v0/0/episode_cost, PPO-Lagrangian/SafetyCarGoal1-v0/0/cost_rate, CVaR-no-Gate/SafetyCarGoal1-v0/0/episode_cost, CVaR-no-Gate/SafetyCarGoal1-v0/0/cost_rate, PPO-Lagrangian/SafetyCarGoal1-v0/20/cvar5, PPO-Lagrangian/SafetyCarGoal1-v0/20/episode_cost, PPO-Lagrangian/SafetyCarGoal1-v0/20/cost_rate, CVaR-no-Gate/SafetyCarGoal1-v0/20/cvar5, CVaR-no-Gate/SafetyCarGoal1-v0/20/episode_cost, CVaR-no-Gate/SafetyCarGoal1-v0/20/cost_rate, PPO-Lagrangian/SafetyCarGoal1-v0/30/cvar5, CVaR-no-Gate/SafetyCarGoal1-v0/30/cvar5, PPO-Lagrangian/SafetyPointButton1-v0/0/cvar5, CVaR-no-Gate/SafetyPointButton1-v0/0/cvar5, CVaR-no-Gate/SafetyPointButton1-v0/0/episode_cost, CVaR-no-Gate/SafetyPointButton1-v0/0/cost_rate, PPO-Lagrangian/SafetyPointButton1-v0/20/episode_cost, PPO-Lagrangian/SafetyPointButton1-v0/20/cost_rate, CVaR-no-Gate/SafetyPointButton1-v0/20/episode_cost, CVaR-no-Gate/SafetyPointButton1-v0/20/cost_rate, PPO-Lagrangian/SafetyPointButton1-v0/30/cvar5, CVaR-no-Gate/SafetyPointButton1-v0/30/cvar5, PPO-Lagrangian/SafetyPointButton1-v0/40/episode_cost, PPO-Lagrangian/SafetyPointButton1-v0/40/cost_rate, CVaR-no-Gate/SafetyPointButton1-v0/40/cvar5, CVaR-no-Gate/SafetyPointButton1-v0/40/episode_cost, CVaR-no-Gate/SafetyPointButton1-v0/40/cost_rate.

The test set remains closed. Development results are exploratory and include model selection.

On cvar5, PPO-Lagrangian had the best baseline mean of -14.120599. The signed method-minus-baseline difference was +5.369490.

On episode_cost, PPO-Lagrangian had the best baseline mean of 28.439583. The signed method-minus-baseline difference was +24.306250.

![Seed estimates](results/plot_main_v2.png)

![Ablations](results/plot_ablation_v2.png)

![Conditions](results/plot_stress_v2.png)
