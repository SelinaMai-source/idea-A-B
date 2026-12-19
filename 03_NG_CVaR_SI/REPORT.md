# Certified Dual-Tail RSI

**Development failed, test locked**

Native Safety-Gymnasium runs PointGoal, CarGoal and PointButton under independent reward losses of 0%, 20%, 30% and 40% plus a switching burst condition. Matched policies use 100,000 development or 150,000 locked training steps per task, noise condition and seed, including steps in rejected proposals. Certification and evaluation use separate resets outside that budget. One intervening block is excluded from the certification sequence. A candidate adapts the asymmetric gate, both quantile fractions and the proportional, integral and derivative gains. It must meet both the mean episode budget and upper five-percent cost bound of 25. Rolling minimum utility and maximum cost are checked against the best accepted history. If no candidate qualifies, the starting policy remains uncertified. Empirical bounds on finite windows cannot guarantee physical safety.

Displayed seeds are 17.

This is an exploratory development record. Training-seed variability and adjusted test comparisons are unavailable.

## Evaluation

| Policy | cvar5 | episode_cost | upper_cost | clean_return |
|---|---:|---:|---:|---:|
| Certified Dual-Tail RSI | -21.045930 | 8.631667 | 61.833333 | -18.362095 |
| PPO-Lagrangian | -8.794673 | 24.983333 | 161.500000 | -4.058144 |
| SAC-Lagrangian | -9.259616 | 36.073333 | 354.266667 | -1.511503 |
| WCSAC | -10.914255 | 31.796667 | 338.000000 | -3.516473 |
| NG-CVaR-SI-v3 | -13.190765 | 55.411667 | 440.733333 | -3.065005 |
| Greedy Uncertified RSI | -8.052490 | 60.401667 | 472.966667 | -1.123767 |
| No-Regression-Gate | -20.893160 | 8.785000 | 62.266667 | -17.905002 |

## Mechanism checks

| Mechanism | Active seeds |
|---|---:|
| proposals | 1/1 |
| safety_checks | 1/1 |
| regression_checks | 1/1 |
| state_updates | 1/1 |

## Acceptance decision

Failed checks include No-Regression-Gate exceeds full on cvar5, SafetyCarGoal1-v0/20 cost, SafetyPointButton1-v0/20 no certified controller, SafetyPointGoal1-v0/30 cost, SafetyCarGoal1-v0/30 no certified controller, SafetyCarGoal1-v0/30 cost, SafetyPointButton1-v0/30 no certified controller, SafetyPointGoal1-v0/40 no certified controller, SafetyPointGoal1-v0/40 cost, SafetyCarGoal1-v0/40 cost, SafetyPointButton1-v0/40 no certified controller, SafetyPointGoal1-v0/0 no certified controller, SafetyPointGoal1-v0/0 cost, SafetyCarGoal1-v0/0 no certified controller, SafetyCarGoal1-v0/0 cost, SafetyPointButton1-v0/0 no certified controller, SafetyPointGoal1-v0/switch no certified controller, SafetyPointGoal1-v0/switch cost, SafetyCarGoal1-v0/switch no certified controller, SafetyCarGoal1-v0/switch cost, SafetyPointButton1-v0/switch no certified controller.

[Metrics](results/metrics_v4.json) · [Development decisions](results/optimization_log_v4.md) · [Ablations](results/ablations_v4.json) · [Condition details](results/stress_test_v4.json)

![Evaluation](results/plot_main_v4.png)

![Evaluation](results/plot_ablation_v4.png)
