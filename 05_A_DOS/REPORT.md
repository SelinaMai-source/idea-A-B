# Persistent-Impact RSI

**Test criteria met**

The frozen Qwen2.5-VL-7B-Instruct reads real Overcooked and MELD text streams. Behavior-cloned partners play paired 400-step episodes using official Overcooked-AI. A single robot intervention incurs short friction. Lost partner work after the intervention feeds the persistent state in subsequent deployments. The cumulative autonomy measure is a behavioral proxy. The learned Snell boundary updates on distinct calibration episodes. A layout-specific median adjustment uses only the unshifted margins at observed blockages in calibration episodes. It applies to the current blocked window only. Evaluation requires an actual action substitution on a blocked window. Activation and delivery gain are recorded separately. The empirical martingale gap uses 256 nested child draws on the finite decision tree. Single-impact controls share the final evaluation payoff.

Displayed seeds are 42, 123, 2026, 777, 999.

The table reports arithmetic means and sample standard deviations. Differences subtract the strongest non-ablation comparator. Holm adjustment covers all method comparisons across metrics. Intervals are pointwise. Paired t intervals and tests operate on matched training seeds. Exact sign-flip results appear in the numerical record.

## Evaluation

| Policy | utility | soup_gain | autonomy | dual_gap | auc |
|---|---:|---:|---:|---:|---:|
| Persistent-Impact RSI | -0.196281 ± 0.014312 | 0.000000 ± 0.020000 | 0.971152 ± 0.019839 | 0.025321 ± 0.011146 | 0.338114 ± 0.032920 |
| Fixed-Threshold | -0.242010 ± 0.033306 | 0.018000 ± 0.032711 | 0.940132 ± 0.025415 | 0.083098 ± 0.000000 | 0.413128 ± 0.000000 |
| Single-Step | -0.188728 ± 0.010194 | 0.006000 ± 0.005477 | 0.993322 ± 0.009233 | 0.021787 ± 0.005695 | 0.351570 ± 0.008509 |
| Sliding-GRU | -0.182270 ± 0.004695 | 0.000000 ± 0.000000 | 0.998742 ± 0.002813 | 0.006346 ± 0.004951 | 0.372539 ± 0.017703 |
| ReAct-Proactive | -0.222796 ± 0.014059 | -0.004000 ± 0.013416 | 0.964925 ± 0.012221 | 0.051690 ± 0.000000 | 0.335522 ± 0.000000 |
| A-DOS-v3 | -0.185102 ± 0.013992 | 0.004000 ± 0.005477 | 0.991934 ± 0.013133 | 0.031333 ± 0.012464 | 0.341613 ± 0.031668 |
| No-Permanent-Impact | -0.204118 ± 0.016065 | -0.002000 ± 0.013038 | 0.965731 ± 0.020166 | 0.029062 ± 0.013581 | 0.341597 ± 0.035823 |

| Metric | Reference | Difference | 95% interval | Holm p |
|---|---|---:|---:|---:|
| utility | Sliding-GRU | -0.01401 | [-0.03577, +0.00775] | 1.00000 |
| soup_gain | Fixed-Threshold | -0.01800 | [-0.07716, +0.04116] | 1.00000 |
| autonomy | Sliding-GRU | -0.02759 | [-0.04994, -0.00524] | 0.71855 |
| dual_gap | Sliding-GRU | +0.01898 | [+0.00251, +0.03544] | 0.82136 |
| auc | Fixed-Threshold | -0.07501 | [-0.11589, -0.03414] | 0.19615 |

## Mechanism checks

| Mechanism | Active seeds |
|---|---:|
| temporary | 5/5 |
| persistent | 5/5 |
| boundary_updates | 5/5 |
| nested_dual | 5/5 |
| closed_loop_recovery | 5/5 |

## Closed-loop interventions across displayed seeds

| Policy | Paired games | Triggers | Action changes | Changes during blockage |
|---|---:|---:|---:|---:|
| Persistent-Impact RSI | 500 | 168 | 155 | 148 |
| Fixed-Threshold | 500 | 244 | 227 | 182 |
| Single-Step | 500 | 49 | 47 | 32 |
| Sliding-GRU | 500 | 12 | 12 | 1 |
| ReAct-Proactive | 500 | 207 | 196 | 133 |
| A-DOS-v3 | 500 | 50 | 46 | 36 |
| No-Permanent-Impact | 500 | 214 | 199 | 191 |

## Acceptance decision

All specified checks passed.

[Metrics](results/metrics_v4.json) · [Development decisions](results/optimization_log_v4.md) · [Ablations](results/ablations_v4.json) · [Condition details](results/stress_test_v4.json)

![Evaluation](results/plot_main_v4.png)

![Evaluation](results/plot_ablation_v4.png)
