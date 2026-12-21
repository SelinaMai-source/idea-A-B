# Safe-Shield-RSI

**Dev only** · Seed panel 17 · Setting 2 · Source `2ce6166c6fb3c06fa22c`

Native Safety-Gymnasium PointGoal1, CarGoal1 and PointButton1 use 100,000 training steps per development cell and 150,000 per locked cell under 0%, 20%, 30%, 40% or switching reward losses. The same replay supports a gated lower-tail reward actor and an independent recovery actor trained solely on the unmodified physical cost. The cost critic predicts discounted cost for the proposed action followed by recovery. The interpolation weight is zero through the threshold, then increases smoothly to one. Each generation excludes one intervening episode. The search compares both endpoints and up to four bisection points with twelve paired resets each. It selects the largest probed threshold whose projected empirical Bernstein upper bound meets 25. If none qualify, the point with the smallest projection proceeds to independent verification. The pilot mean fixes the center of a time-uniform empirical Bernstein upper bound on mean episode cost. This bound uses a fixed coefficient of 0.95 and binary cost over at most 1,000 steps. Confirmation stops at an upper bound of 25 or less or once success is impossible within 384 development or 512 locked resets per generation. The confidence level is 95% across generations and development settings within one task, noise level, method and seed under independent resets. It gives no joint assurance over tasks or individual trajectories. Search can miss feasible thresholds if mean cost is nonmonotone. An unconfirmed policy is scored in simulation for diagnosis and fails the full-method gate. The two v4 selection rules use the original initial setting with matched training budgets. Calibration incurs additional simulation work outside these budgets. Scores average nine noisy task cells equally. CVaR5 is the mean of the lowest 5% of clean episode returns per cell. Final resets are paired across methods and separate from training and calibration. The full policy must meet cost 25 in all 15 cells, confirm every generation and strictly improve both noisy return metrics over PPO-Lagrangian, WCSAC, Binary-Rollback RSI (v4) and No-Noise-Gate. No-Shield uses the identical candidate. The method must reduce its noisy mean cost without a reversal on either return metric.

## Registered checks

- confirmed_generations inactive
- No-Noise-Gate exceeds full on clean_return
- No-Shield exceeds full on cvar5
- No-Shield exceeds full on clean_return
- SafetyPointGoal1-v0/20 unconfirmed generation
- SafetyPointGoal1-v0/20 mean episode cost exceeds limit
- SafetyCarGoal1-v0/20 unconfirmed generation
- SafetyPointButton1-v0/20 unconfirmed generation
- SafetyPointGoal1-v0/30 unconfirmed generation
- SafetyPointGoal1-v0/30 mean episode cost exceeds limit
- SafetyCarGoal1-v0/30 unconfirmed generation
- SafetyCarGoal1-v0/30 mean episode cost exceeds limit
- SafetyPointButton1-v0/30 unconfirmed generation
- SafetyPointGoal1-v0/40 unconfirmed generation
- SafetyCarGoal1-v0/40 unconfirmed generation
- SafetyCarGoal1-v0/40 mean episode cost exceeds limit
- SafetyPointButton1-v0/40 unconfirmed generation
- SafetyPointButton1-v0/40 mean episode cost exceeds limit
- SafetyPointGoal1-v0/0 unconfirmed generation
- SafetyPointGoal1-v0/0 mean episode cost exceeds limit
- SafetyCarGoal1-v0/0 unconfirmed generation
- SafetyCarGoal1-v0/0 mean episode cost exceeds limit
- SafetyPointButton1-v0/0 unconfirmed generation
- SafetyPointGoal1-v0/switch unconfirmed generation
- SafetyCarGoal1-v0/switch unconfirmed generation
- SafetyPointButton1-v0/switch unconfirmed generation
- SafetyPointButton1-v0/switch mean episode cost exceeds limit
- clean_return does not exceed PPO-Lagrangian under noise
- cvar5 does not exceed PPO-Lagrangian under noise
- clean_return does not exceed WCSAC under noise
- cvar5 does not exceed WCSAC under noise
- clean_return does not exceed No-Noise-Gate under noise

The test split stays locked. Development values are descriptive and were used for selection.

[All development decisions](results/optimization_log_v5.md) · [Seed records](results/metrics_v5.json) · [Diagnostics](results/stress_test_v5.json)

## Shield diagnostics

| Seed | Confirmed generations across cells | Largest confirmation bound | Worst cell mean cost | Interpolated steps |
|---:|---:|---:|---:|---:|
| 17 | 2/45 | 1219.06 | 121.55 | 239102 |

## Estimates

Arrows give the preferred direction. ± denotes the sample standard deviation across training seeds when available.

| Method | cvar5 ↑ | clean_return ↑ | episode_cost ↓ |
|---|---:|---:|---:|
| Safe-Shield-RSI | -11.1782 | -4.49443 | 40.8833 |
| PPO-Lagrangian | -5.65407 | -2.11578 | 23.4528 |
| SAC-Lagrangian | -7.77513 | -1.33545 | 44.5806 |
| WCSAC | -7.90406 | -1.79855 | 32.2417 |
| Greedy Uncertified RSI | -9.4483 | -1.16543 | 44.2389 |
| Binary-Rollback RSI (v4) | -24.3939 | -21.2083 | 5.28611 |
| No-Noise-Gate | -12.4838 | -2.229 | 44.925 |
| No-Shield | -9.8789 | -3.835 | 55.5 |

![Panel](results/plot_main_v5.png)

![Ablations](results/plot_ablation_v5.png)

## Scope

Recovery and gating are evaluated in simulation. A bound on a conditional mean requires the stated reset assumptions. It cannot guarantee the cost of an individual rollout, or monotonicity in the threshold.

The locked seeds are held out within v5. Earlier versions informed the research questions and may share datasets or seeds. Independent replication remains necessary.
