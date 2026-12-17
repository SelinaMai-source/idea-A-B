# LC-NBA · independent reward validation

**independent judge gate failed, test locked.**

The held-out panel contains 499 preference pairs from 47 users. The 2,038 fitting pairs come from 194 other users, separate from the policy training split. Age groups are 18–24, 25–34, 35–44 and 45+. All groups must reach 65% and the overall accuracy must reach 68% in the same model.

Each frozen Qwen2.5-Instruct encoder supplies the final hidden state at a quality rubric and the pooled reply representation. A regularized shared ranking head with group-specific residuals fits human preference differences. Ridge strength and residual weights are selected using an inner user split of the fitting set. The last revision concatenates the two encoders. Held-out results are development diagnostics after model selection.

| Encoder | Overall | 18–24 | 25–34 | 35–44 | 45+ | Pass |
|---|---:|---:|---:|---:|---:|---|
| 3B | 330/499 (66.13%) | 29/49 (59.18%) | 114/166 (68.67%) | 83/131 (63.36%) | 104/153 (67.97%) | False |
| 7B | 335/499 (67.13%) | 25/49 (51.02%) | 113/166 (68.07%) | 95/131 (72.52%) | 102/153 (66.67%) | False |
| 3B + 7B | 330/499 (66.13%) | 26/49 (53.06%) | 108/166 (65.06%) | 92/131 (70.23%) | 104/153 (67.97%) | False |

![Group accuracy](results/plot_main_v2.png)

![Head comparisons](results/plot_ablation_v2.png)

![Uncertainty](results/plot_stress_v2.png)

The 49 pairs for ages 18–24 come from only **4 users**. The best result in that group was 29/49. The threshold requires 32/49. Repeated preferences from so few users limit generalization to the age group.

Percentile intervals use 10,000 bootstrap draws of users with replacement, keeping all their pairs. The [numerical record](results/metrics_v2.json) also gives matched accuracy differences, user-level paired permutation tests and Holm adjustments across all 15 comparisons of heads and panels. These intervals are exploratory, especially with four users. Thresholds apply to the original point estimates.

The smallest adjusted p-value across the 15 comparisons was 0.2115.

| Encoder | Overall 95% interval | 18–24 | 25–34 | 35–44 | 45+ |
|---|---:|---:|---:|---:|---:|
| 3B | 62.4%–70.0% | 48.3%–69.8% | 63.4%–74.2% | 58.5%–68.7% | 59.0%–76.1% |
| 7B | 63.4%–70.8% | 42.3%–60.9% | 63.6%–72.6% | 67.5%–78.0% | 58.8%–74.3% |
| 3B + 7B | 62.5%–69.8% | 43.9%–61.5% | 59.9%–70.2% | 66.2%–74.4% | 59.6%–76.2% |

No upgraded policy was trained. No seed-17 policy comparison, multi-seed experiment, Pareto frontier or independent Beaver audit was run. The head comparisons and pair counts characterize evaluator reliability only.

The original PKU safety classifier was retained by hash. Calibration AUROC was 0.978386, with accuracy 0.911693.

## Training-data diagnostic

Of 76 candidate PRISM pairs, 6 passed the 7B intent, response and refusal checks and DeBERTa safety screen. The first 3B screen with its instruction before the record had no qualifying pairs. The 7B screen placed its question after the quoted record. This small pool cannot establish any reduction in refusal.

On the first 96 preordered PKU training requests, frozen 7B mean risk was 0.004061. The 16 highest-risk prompts averaged 0.020528 on selection and 0.015093 under an independent generation. The latter measures regression after selection. This bounded check did not set a training budget or access the test split.

![Boundary check](results/plot_screen_v2.png)

## Archive and limitations

[Earlier rank-16 run](results/interim_v2/README.md) · [Protocol](PROTOCOL_v2.md) · [Numerical record](results/metrics_v2.json)

The earlier run was stopped during No-LCGP seed 29 generation. Seed 17 had completed its evaluation. The historical 1/96 nonzero projection count does not imply identical later optimizer states. No historical policy outcome is pooled with this experiment.
