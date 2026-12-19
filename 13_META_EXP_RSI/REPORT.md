# Adaptive Reset Curriculum

**Development failed, test locked**

Official MiniGrid and Overcooked-AI use disjoint authored layouts for fitting, feedback and transfer. The inner policy learns from simulator trajectories. An outer selector updates expected progress and reset sensitivity after measuring independent validation improvement. The denominator includes observed reset count, task switches and interaction steps in normalized units. It is an experimental resource proxy. PAIRED uses a matched antagonist and a discrete task proposer. PLR prioritizes high learning error. The fixed proposer uses Qwen once.

Displayed seeds are 17.

This is an exploratory development record. Training-seed variability and adjusted test comparisons are unavailable.

## Evaluation

| Policy | gain_per_budget | success | reset_cost |
|---|---:|---:|---:|
| Adaptive Reset Curriculum | 0.002365 | 0.125000 | 26.427500 |
| Uniform Random | 0.002365 | 0.125000 | 26.427500 |
| PAIRED | 0.002573 | 0.125000 | 24.292500 |
| PLR | 0.004138 | 0.187500 | 30.205000 |
| Fixed-LLM Task Proposer | 0.000000 | 0.062500 | 16.362500 |
| No-Reset-Cost | 0.004138 | 0.187500 | 30.205000 |
| Fixed-Phi | 0.002365 | 0.125000 | 26.427500 |

## Mechanism checks

| Mechanism | Active seeds |
|---|---:|
| outer_updates | 1/1 |
| reset_penalty | 1/1 |
| held_out | 1/1 |
| curriculum_changes | 1/1 |

## Acceptance decision

Failed checks include No-Reset-Cost exceeds full on gain_per_budget.

[Metrics](results/metrics_v4.json) · [Development decisions](results/optimization_log_v4.md) · [Ablations](results/ablations_v4.json) · [Condition details](results/stress_test_v4.json)

![Evaluation](results/plot_main_v4.png)

![Evaluation](results/plot_ablation_v4.png)
