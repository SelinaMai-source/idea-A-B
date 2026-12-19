# Audited Policy Verifier

**Development failed, test locked**

A bootstrap ensemble estimates success on actual Qwen ALFWorld episodes and native Safety-Gymnasium rollouts. A policy selects among legal strategies by pessimistic verifier scores. Only ten percent of the training outcomes can enter learning, including the initialization block. Scores prioritize accepted cases with high confidence and rejected cases with high uncertainty. Evaluation labels are isolated from learning. Error rates are conditional on the corresponding true class, with denominators reported.

Displayed seeds are 17.

This is an exploratory development record. Training-seed variability and adjusted test comparisons are unavailable.

## Evaluation

| Policy | success | false_negative | false_positive |
|---|---:|---:|---:|
| Audited Policy Verifier | 0.000000 | 0.000000 | 0.000000 |
| Fixed-Verifier STaR/ReST | 0.000000 | 0.000000 | 0.000000 |
| Accepted-Only Co-Training | 0.000000 | 0.000000 | 0.000000 |
| Uncertainty-Only Ensemble | 0.000000 | 0.000000 | 0.000000 |
| No-FalseNeg-Audit | 0.000000 | 0.000000 | 0.000000 |
| No-Pessimism | 0.000000 | 0.000000 | 0.000000 |

## Mechanism checks

| Mechanism | Active seeds |
|---|---:|
| accepted | 0/1 |
| rejected | 1/1 |
| ensemble | 1/1 |
| policy_updates | 1/1 |
| audit_limit | 1/1 |

## Acceptance decision

Failed checks include accepted inactive, missing outcome class.

[Metrics](results/metrics_v4.json) · [Development decisions](results/optimization_log_v4.md) · [Ablations](results/ablations_v4.json) · [Condition details](results/stress_test_v4.json)

![Evaluation](results/plot_main_v4.png)

![Evaluation](results/plot_ablation_v4.png)
