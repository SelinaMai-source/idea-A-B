# Bounded Skill Consolidation

**Test criteria failed**

Qwen2.5-7B-Instruct derives skills from real interactive ALFWorld episodes over at least fifty rounds. Held-out probes estimate utility, correlated failure, encoded length and synchronized inference latency. The selector enforces context and measured latency limits while retaining complementary skills. A budget bounds admission using measured probe times. Realized latency is reported separately. Evaluation uses the same task families and prompt limits for each policy.

Displayed seeds are 42, 123, 2026.

The table reports arithmetic means and sample standard deviations. Differences subtract the strongest non-ablation comparator. Holm adjustment covers all method comparisons across metrics. Intervals are pointwise. Task or user clusters are paired across methods after averaging training seeds. The bootstrap uses 10,000 draws and p-values use paired sign permutations.

## Evaluation

| Policy | success | context_tokens | latency_ms |
|---|---:|---:|---:|
| Bounded Skill Consolidation | 0.059701 ± 0.007463 | 96.333333 ± 0.577350 | 97.535574 ± 1.352773 |
| No-Skill ReAct | 0.074627 ± 0.000000 | 0.000000 ± 0.000000 | 0.000000 ± 0.000000 |
| Voyager Append-Only | 0.077114 ± 0.021543 | 341.666667 ± 0.577350 | 96.877094 ± 0.524609 |
| Reflexion | 0.057214 ± 0.015535 | 48.000000 ± 0.000000 | 98.064605 ± 0.744947 |
| AutoSkill | 0.062189 ± 0.022799 | 341.000000 ± 1.000000 | 98.162576 ± 1.986679 |
| No-Correlation-Penalty | 0.054726 ± 0.004309 | 96.333333 ± 0.577350 | 89.021380 ± 17.994041 |
| No-Latency-Budget | 0.067164 ± 0.007463 | 128.666667 ± 55.716545 | 79.819557 ± 13.781129 |

| Metric | Reference | Difference | 95% interval | Holm p |
|---|---|---:|---:|---:|
| success | Voyager Append-Only | -0.01741 | [-0.04478, +0.00746] | 1.00000 |
| context_tokens | No-Skill ReAct | +96.33333 | [+96.33333, +96.33333] | 0.00180 |
| latency_ms | No-Skill ReAct | +97.53557 | [+96.90887, +98.20554] | 0.00180 |

## Mechanism checks

| Mechanism | Active seeds |
|---|---:|
| rounds | 3/3 |
| consolidation | 3/3 |
| correlation | 3/3 |
| latency | 3/3 |
| token_cap | 3/3 |

## Acceptance decision

Failed checks include No-Latency-Budget exceeds full on success.

[Metrics](results/metrics_v4.json) · [Development decisions](results/optimization_log_v4.md) · [Ablations](results/ablations_v4.json) · [Condition details](results/stress_test_v4.json)

![Evaluation](results/plot_main_v4.png)

![Evaluation](results/plot_ablation_v4.png)
