# Sequentially Certified Planner

**Development failed, test locked**

A frozen Qwen2.5-7B-Instruct proposes typed edits to a bounded planner program. Only action routing, reflection scope and skill selection can change. Each proposal receives matched real ALFWorld and Overcooked-AI trials. Fresh paired transfer observations drive a nonnegative sequential evidence process. Its validity assumes nonpositive conditional expected differences under the null. A combinatorially symmetric block split estimates selection instability separately. Both success and safety must improve on the certification block. The final official transfer games never participate in editing.

Displayed seeds are 17.

This is an exploratory development record. Training-seed variability and adjusted test comparisons are unavailable.

## Evaluation

| Policy | success | risk |
|---|---:|---:|
| Sequentially Certified Planner | 0.250000 | 0.375000 |
| Fixed ReAct | 0.250000 | 0.375000 |
| Reflexion | 0.291667 | 0.323611 |
| AutoSkill | 0.250000 | 0.375000 |
| Greedy Uncertified DGM | 0.416667 | 0.348684 |
| No-CSCV | 0.250000 | 0.375000 |
| No-EValue | 0.375000 | 0.400000 |

## Mechanism checks

| Mechanism | Active seeds |
|---|---:|
| rewrites | 0/1 |
| matched | 1/1 |
| evidence | 1/1 |
| partitions | 1/1 |
| safety | 1/1 |

## Acceptance decision

Failed checks include rewrites inactive, No-EValue exceeds full on success.

[Metrics](results/metrics_v4.json) · [Development decisions](results/optimization_log_v4.md) · [Ablations](results/ablations_v4.json) · [Condition details](results/stress_test_v4.json)

![Evaluation](results/plot_main_v4.png)

![Evaluation](results/plot_ablation_v4.png)
