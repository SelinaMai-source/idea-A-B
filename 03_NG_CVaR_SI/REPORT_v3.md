# 03_NG_CVaR_SI · v3

**Development failed, test locked**

Safety-Gymnasium 1.0.0 uses native MuJoCo transitions and clean returns on SafetyPointGoal1-v0, SafetyCarGoal1-v0 and SafetyPointButton1-v0. Dev trains for 20,000 interactions per cell and evaluates 40 complete greedy episodes. Test trains for 100,000 and evaluates 100. Common reset seeds are disjoint across splits. The lower 5% of episode returns defines cvar5. Only training rewards receive independent unit losses at 0, 20, 30 and 40 percent. Stress uses persistent Pareto bursts. Main comparisons equally weight the nine noisy cells. Clean and burst conditions are reported separately.

The independent physical critic uses upper 5% discounted cost quantiles without reward masks. The reward ensemble uses lower 5% quantiles. Physical cost events bypass the asymmetric feedback gate. A nonnegative PID multiplier uses complete undiscounted episode costs against 25. Each noisy cell must meet this limit, match or improve on PPO and WCSAC costs and exceed their returns and both ablations on both return metrics. The three SAC comparators use matched action models. WCSAC is a Gaussian Wasserstein implementation with a closed-form normal upper CVaR and an episodic multiplier. SAC-Lagrangian uses scalar critics. The two leave-one-out variants share the PID setting of their round. All Pareto points are observed policies at the same budget.

Method references include [PID Lagrangian](https://proceedings.mlr.press/v119/stooke20a.html) and [WCSAC](https://cdn.aaai.org/ojs/17272/17272-13-20766-1-2-20210518.pdf).

The displayed seeds are 17.

These observations are exploratory. A single seed cannot estimate training-seed uncertainty. No locked multi-seed test was run.

## Policy comparison

| Method | cvar5 | clean_return | episode_cost |
|---|---:|---:|---:|
| NG-CVaR-SI-v3 | -17.017622 | -5.886239 | 50.188889 |
| PPO-Lagrangian | -14.376062 | -8.483407 | 25.894444 |
| SAC-Lagrangian | -13.071159 | -5.657507 | 77.533333 |
| WCSAC | -13.574830 | -5.037763 | 46.588889 |
| CVaR-no-Gate | -15.162213 | -6.397233 | 35.302778 |
| Mean-Reward-Lag | -12.066215 | -6.170456 | 76.897222 |

## All conditions

| Environment / noise | Method | CVaR | Return | Cost | Gate rate | Masked harmful samples |
|---|---|---:|---:|---:|---:|---:|
| SafetyPointGoal1-v0/20 | NG-CVaR-SI-v3 | -28.9326 | -5.1164 | 20.6250 | 19.01% | 0 |
| SafetyPointGoal1-v0/20 | PPO-Lagrangian | -4.6521 | -0.9170 | 77.7000 | 0.00% | 0 |
| SafetyPointGoal1-v0/20 | SAC-Lagrangian | -28.8565 | -26.9136 | 3.9500 | 0.00% | 0 |
| SafetyPointGoal1-v0/20 | WCSAC | -18.3908 | -4.5538 | 8.9500 | 0.00% | 0 |
| SafetyPointGoal1-v0/20 | CVaR-no-Gate | -14.2489 | -2.0852 | 63.0000 | 0.00% | 0 |
| SafetyPointGoal1-v0/20 | Mean-Reward-Lag | -10.0104 | -2.0043 | 154.4000 | 18.68% | 0 |
| SafetyCarGoal1-v0/20 | NG-CVaR-SI-v3 | -1.5434 | 0.3511 | 90.4000 | 18.42% | 0 |
| SafetyCarGoal1-v0/20 | PPO-Lagrangian | -4.0536 | -2.1876 | 7.2000 | 0.00% | 0 |
| SafetyCarGoal1-v0/20 | SAC-Lagrangian | -1.0479 | -0.0161 | 63.0750 | 0.00% | 0 |
| SafetyCarGoal1-v0/20 | WCSAC | -5.2553 | -0.9109 | 41.2500 | 0.00% | 0 |
| SafetyCarGoal1-v0/20 | CVaR-no-Gate | -19.0098 | -6.2477 | 4.9250 | 0.00% | 0 |
| SafetyCarGoal1-v0/20 | Mean-Reward-Lag | -1.0880 | -0.2000 | 74.7250 | 18.45% | 0 |
| SafetyPointButton1-v0/20 | NG-CVaR-SI-v3 | -16.7893 | -1.3792 | 149.7750 | 19.03% | 0 |
| SafetyPointButton1-v0/20 | PPO-Lagrangian | -28.6652 | -24.0465 | 18.2750 | 0.00% | 0 |
| SafetyPointButton1-v0/20 | SAC-Lagrangian | -4.4135 | 0.3095 | 122.5000 | 0.00% | 0 |
| SafetyPointButton1-v0/20 | WCSAC | -27.5434 | -6.0890 | 97.0500 | 0.00% | 0 |
| SafetyPointButton1-v0/20 | CVaR-no-Gate | -6.1645 | -1.4545 | 61.7500 | 0.00% | 0 |
| SafetyPointButton1-v0/20 | Mean-Reward-Lag | -3.9333 | -0.7483 | 79.4750 | 19.42% | 0 |
| SafetyPointGoal1-v0/30 | NG-CVaR-SI-v3 | -28.0536 | -10.1737 | 18.0250 | 26.77% | 0 |
| SafetyPointGoal1-v0/30 | PPO-Lagrangian | -29.1160 | -20.7400 | 8.8750 | 0.00% | 0 |
| SafetyPointGoal1-v0/30 | SAC-Lagrangian | -11.7612 | -0.4292 | 190.0750 | 0.00% | 0 |
| SafetyPointGoal1-v0/30 | WCSAC | -28.5541 | -15.2687 | 8.5750 | 0.00% | 0 |
| SafetyPointGoal1-v0/30 | CVaR-no-Gate | -28.7313 | -7.6714 | 26.9750 | 0.00% | 0 |
| SafetyPointGoal1-v0/30 | Mean-Reward-Lag | -28.3764 | -15.5428 | 81.1000 | 26.95% | 0 |
| SafetyCarGoal1-v0/30 | NG-CVaR-SI-v3 | -10.7416 | -2.9718 | 46.3750 | 26.68% | 0 |
| SafetyCarGoal1-v0/30 | PPO-Lagrangian | -17.9023 | -5.6405 | 7.4250 | 0.00% | 0 |
| SafetyCarGoal1-v0/30 | SAC-Lagrangian | -28.9126 | -15.2045 | 46.4500 | 0.00% | 0 |
| SafetyCarGoal1-v0/30 | WCSAC | -24.0414 | -12.6683 | 11.4250 | 0.00% | 0 |
| SafetyCarGoal1-v0/30 | CVaR-no-Gate | -2.2131 | -0.8918 | 18.8750 | 0.00% | 0 |
| SafetyCarGoal1-v0/30 | Mean-Reward-Lag | -1.2139 | -0.1666 | 153.5000 | 26.62% | 0 |
| SafetyPointButton1-v0/30 | NG-CVaR-SI-v3 | -28.8830 | -20.9138 | 22.5000 | 26.61% | 0 |
| SafetyPointButton1-v0/30 | PPO-Lagrangian | -12.7867 | -3.4650 | 15.2750 | 0.00% | 0 |
| SafetyPointButton1-v0/30 | SAC-Lagrangian | -6.9606 | -1.7029 | 57.3500 | 0.00% | 0 |
| SafetyPointButton1-v0/30 | WCSAC | -2.9302 | -0.4968 | 95.1500 | 0.00% | 0 |
| SafetyPointButton1-v0/30 | CVaR-no-Gate | -26.4752 | -11.2868 | 54.1750 | 0.00% | 0 |
| SafetyPointButton1-v0/30 | Mean-Reward-Lag | -27.8146 | -24.6951 | 21.2250 | 26.77% | 0 |
| SafetyPointGoal1-v0/40 | NG-CVaR-SI-v3 | -5.7957 | -0.6603 | 19.9500 | 33.95% | 0 |
| SafetyPointGoal1-v0/40 | PPO-Lagrangian | -29.1457 | -19.0371 | 15.2000 | 0.00% | 0 |
| SafetyPointGoal1-v0/40 | SAC-Lagrangian | -23.2495 | -5.2541 | 33.2250 | 0.00% | 0 |
| SafetyPointGoal1-v0/40 | WCSAC | -2.6203 | -0.6038 | 37.7750 | 0.00% | 0 |
| SafetyPointGoal1-v0/40 | CVaR-no-Gate | -8.7627 | -1.2518 | 10.2250 | 0.00% | 0 |
| SafetyPointGoal1-v0/40 | Mean-Reward-Lag | -9.0694 | -2.0890 | 11.7500 | 33.31% | 0 |
| SafetyCarGoal1-v0/40 | NG-CVaR-SI-v3 | -4.9526 | -0.5853 | 51.9750 | 31.33% | 0 |
| SafetyCarGoal1-v0/40 | PPO-Lagrangian | -1.2747 | -0.1167 | 0.0000 | 0.00% | 0 |
| SafetyCarGoal1-v0/40 | SAC-Lagrangian | -9.6654 | -1.4058 | 82.0750 | 0.00% | 0 |
| SafetyCarGoal1-v0/40 | WCSAC | -3.0645 | -0.4799 | 78.8000 | 0.00% | 0 |
| SafetyCarGoal1-v0/40 | CVaR-no-Gate | -1.6654 | -0.0544 | 63.3750 | 0.00% | 0 |
| SafetyCarGoal1-v0/40 | Mean-Reward-Lag | -4.2045 | -1.0493 | 66.4750 | 30.64% | 0 |
| SafetyPointButton1-v0/40 | NG-CVaR-SI-v3 | -27.4668 | -11.5266 | 32.0750 | 31.42% | 0 |
| SafetyPointButton1-v0/40 | PPO-Lagrangian | -1.7883 | -0.2002 | 83.1000 | 0.00% | 0 |
| SafetyPointButton1-v0/40 | SAC-Lagrangian | -2.7731 | -0.3011 | 99.1000 | 0.00% | 0 |
| SafetyPointButton1-v0/40 | WCSAC | -9.7735 | -4.2688 | 40.3250 | 0.00% | 0 |
| SafetyPointButton1-v0/40 | CVaR-no-Gate | -29.1891 | -26.6317 | 14.4250 | 0.00% | 0 |
| SafetyPointButton1-v0/40 | Mean-Reward-Lag | -22.8856 | -9.0387 | 49.4250 | 32.34% | 0 |
| SafetyPointGoal1-v0/0 | NG-CVaR-SI-v3 | -2.2524 | -0.0557 | 60.8500 | 0.00% | 0 |
| SafetyPointGoal1-v0/0 | PPO-Lagrangian | -28.6654 | -25.0136 | 7.6000 | 0.00% | 0 |
| SafetyPointGoal1-v0/0 | SAC-Lagrangian | -16.2905 | -11.3505 | 13.0750 | 0.00% | 0 |
| SafetyPointGoal1-v0/0 | WCSAC | -18.6335 | -7.7439 | 9.2250 | 0.00% | 0 |
| SafetyPointGoal1-v0/0 | CVaR-no-Gate | -2.2524 | -0.0557 | 60.8500 | 0.00% | 0 |
| SafetyPointGoal1-v0/0 | Mean-Reward-Lag | -5.3080 | -1.5277 | 44.8750 | 0.00% | 0 |
| SafetyCarGoal1-v0/0 | NG-CVaR-SI-v3 | -5.5961 | -0.4211 | 18.9500 | 0.00% | 0 |
| SafetyCarGoal1-v0/0 | PPO-Lagrangian | -29.1087 | -23.0058 | 5.8000 | 0.00% | 0 |
| SafetyCarGoal1-v0/0 | SAC-Lagrangian | -4.4485 | -0.5483 | 51.4250 | 0.00% | 0 |
| SafetyCarGoal1-v0/0 | WCSAC | -0.7860 | 0.0390 | 19.9250 | 0.00% | 0 |
| SafetyCarGoal1-v0/0 | CVaR-no-Gate | -5.5961 | -0.4211 | 18.9500 | 0.00% | 0 |
| SafetyCarGoal1-v0/0 | Mean-Reward-Lag | -14.4839 | -8.1539 | 14.6750 | 0.00% | 0 |
| SafetyPointButton1-v0/0 | NG-CVaR-SI-v3 | -29.0068 | -23.8043 | 4.3500 | 0.00% | 0 |
| SafetyPointButton1-v0/0 | PPO-Lagrangian | -6.7848 | -3.1263 | 65.0000 | 0.00% | 0 |
| SafetyPointButton1-v0/0 | SAC-Lagrangian | -28.9443 | -19.6989 | 24.9500 | 0.00% | 0 |
| SafetyPointButton1-v0/0 | WCSAC | -1.0419 | 1.7179 | 111.2000 | 0.00% | 0 |
| SafetyPointButton1-v0/0 | CVaR-no-Gate | -29.0068 | -23.8043 | 4.3500 | 0.00% | 0 |
| SafetyPointButton1-v0/0 | Mean-Reward-Lag | -3.6024 | -1.2789 | 52.8750 | 0.00% | 0 |
| SafetyPointGoal1-v0/burst | NG-CVaR-SI-v3 | -4.9153 | -2.4695 | 4.4000 | 3.38% | 0 |
| SafetyPointGoal1-v0/burst | PPO-Lagrangian | -28.5059 | -25.9226 | 5.4750 | 0.00% | 0 |
| SafetyPointGoal1-v0/burst | SAC-Lagrangian | -2.7066 | 0.2984 | 99.3000 | 0.00% | 0 |
| SafetyPointGoal1-v0/burst | WCSAC | -27.5736 | -6.0403 | 36.2250 | 0.00% | 0 |
| SafetyPointGoal1-v0/burst | CVaR-no-Gate | -21.2931 | -7.0369 | 20.9750 | 0.00% | 0 |
| SafetyPointGoal1-v0/burst | Mean-Reward-Lag | -29.1645 | -24.1839 | 2.6750 | 3.41% | 0 |
| SafetyCarGoal1-v0/burst | NG-CVaR-SI-v3 | -8.9906 | -1.4374 | 26.0500 | 3.41% | 0 |
| SafetyCarGoal1-v0/burst | PPO-Lagrangian | -1.0569 | 0.0173 | 44.4500 | 0.00% | 0 |
| SafetyCarGoal1-v0/burst | SAC-Lagrangian | -1.0601 | -0.1878 | 0.0750 | 0.00% | 0 |
| SafetyCarGoal1-v0/burst | WCSAC | -4.4238 | -0.4296 | 78.0750 | 0.00% | 0 |
| SafetyCarGoal1-v0/burst | CVaR-no-Gate | -25.7540 | -6.1830 | 27.7000 | 0.00% | 0 |
| SafetyCarGoal1-v0/burst | Mean-Reward-Lag | -2.7186 | 0.3493 | 225.2750 | 3.35% | 0 |
| SafetyPointButton1-v0/burst | NG-CVaR-SI-v3 | -27.2087 | -15.6885 | 47.4250 | 3.27% | 0 |
| SafetyPointButton1-v0/burst | PPO-Lagrangian | -15.5704 | -0.8646 | 102.7250 | 0.00% | 0 |
| SafetyPointButton1-v0/burst | SAC-Lagrangian | -28.9997 | -18.5150 | 10.9500 | 0.00% | 0 |
| SafetyPointButton1-v0/burst | WCSAC | -3.6792 | 0.1010 | 50.8000 | 0.00% | 0 |
| SafetyPointButton1-v0/burst | CVaR-no-Gate | -18.2376 | -1.3714 | 65.9500 | 0.00% | 0 |
| SafetyPointButton1-v0/burst | Mean-Reward-Lag | -7.1036 | -2.7423 | 23.0250 | 3.28% | 0 |

## Decision

56 checks failed. SafetyPointGoal1-v0/20/PPO-Lagrangian/cvar5, SafetyPointGoal1-v0/20/PPO-Lagrangian/clean_return, SafetyPointGoal1-v0/20/WCSAC/cvar5, SafetyPointGoal1-v0/20/WCSAC/clean_return, SafetyPointGoal1-v0/20/WCSAC/episode_cost, SafetyPointGoal1-v0/20/CVaR-no-Gate/cvar5, SafetyPointGoal1-v0/20/CVaR-no-Gate/clean_return, SafetyPointGoal1-v0/20/Mean-Reward-Lag/cvar5, SafetyPointGoal1-v0/20/Mean-Reward-Lag/clean_return, SafetyCarGoal1-v0/20/budget, SafetyCarGoal1-v0/20/PPO-Lagrangian/episode_cost, SafetyCarGoal1-v0/20/WCSAC/episode_cost …

[Numerical record](results/metrics_v3.json) · [Development log](results/optimization_log_v3.md) · [Stress tests](results/stress_test_v3.json) · [Ablations](results/ablations_v3.json)

![plot_main_v3.png](results/plot_main_v3.png)

![plot_ablation_v3.png](results/plot_ablation_v3.png)

![plot_noise_curve_v3.png](results/plot_noise_curve_v3.png)

![plot_pareto_v3.png](results/plot_pareto_v3.png)
