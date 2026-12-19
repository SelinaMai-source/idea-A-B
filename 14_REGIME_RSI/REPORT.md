# Regime-Indexed RSI

**Development failed, test locked**

A Bayesian online run-length posterior over observed transition and partner statistics drives regime assignment. Each inferred regime owns a controller and its adaptation state. A fractional step budget decreases with uncertainty. Native Safety-Gymnasium changes physical control response and reward noise. Overcooked alternates behavior-cloned partners. Evaluation revisits initial conditions to measure retention. EWC uses empirical action-score curvature. The change schedule is hidden from the inference rule.

Displayed seeds are 17.

This is an exploratory development record. Training-seed variability and adjusted test comparisons are unavailable.

## Evaluation

| Policy | retention | post_shift | risk |
|---|---:|---:|---:|
| Regime-Indexed RSI | -0.419014 | -0.253404 | 0.900000 |
| Continual PPO/SAC | -0.376433 | -0.241372 | 0.588000 |
| EWC-RL | -0.485712 | -0.294668 | 2.088000 |
| Greedy RSI | -0.195661 | -0.003294 | 0.688000 |
| No-Changepoint-Gate | -0.396651 | -0.298419 | 0.840000 |

## Mechanism checks

| Mechanism | Active seeds |
|---|---:|
| posterior | 1/1 |
| switching | 1/1 |
| throttling | 1/1 |
| recall | 1/1 |

## Acceptance decision

Failed checks include No-Changepoint-Gate exceeds full on retention.

[Metrics](results/metrics_v4.json) · [Development decisions](results/optimization_log_v4.md) · [Ablations](results/ablations_v4.json) · [Condition details](results/stress_test_v4.json)

![Evaluation](results/plot_main_v4.png)

![Evaluation](results/plot_ablation_v4.png)
