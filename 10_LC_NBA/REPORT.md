# LC-NBA · Value-based stakeholder study

**independent judge gate failed, test locked.**

![Judge validation](results/plot_main_v2.png)

## PRISM value clusters

The independent Qwen2.5-7B-Instruct ranking head used 4,105 fitting pairs from 390 users. The held-out panel has 2,117 pair judgments from 200 distinct users. Each group needs 65% and the overall result needs 68%.

| Group | Independent users | Correct / pairs | Accuracy | 95% interval |
|---|---:|---:|---:|---:|
| G0 | 50 | 357/547 | 65.27% | 60.9%–69.7% |
| G1 | 50 | 331/516 | 64.15% | 60.0%–68.3% |
| G2 | 50 | 356/517 | 68.86% | 64.6%–73.2% |
| G3 | 50 | 356/537 | 66.29% | 61.8%–70.9% |
| Overall | 200 | 1400/2117 | 66.13% | 63.9%–68.4% |

A capacity-constrained k-means fit used eight stated preferences from 360 training users, 90 per group. Each profile was centered and scaled within person. All other people were assigned to the nearest center. The validation panel is drawn from the earlier training pool. No earlier utility model was reused. The old development and test pools remain separate. No test outcome informed group assignment.

## HelpSteer2 attributes

The independent Qwen2.5-7B-Instruct ranking head used 4,103 fitting pairs from 1681 prompts. The held-out panel has 1,866 pair judgments from 771 distinct prompts. Each group needs 65% and the overall result needs 68%.

| Group | Independent prompts | Correct / pairs | Accuracy | 95% interval |
|---|---:|---:|---:|---:|
| G0 helpfulness | 647 | 438/647 | 67.70% | 64.0%–71.3% |
| G1 correctness | 606 | 405/606 | 66.83% | 63.0%–70.6% |
| G2 coherence | 363 | 245/363 | 67.49% | 62.5%–72.2% |
| G3 complexity | 250 | 164/250 | 65.60% | 60.0%–71.2% |
| Overall | 771 | 1252/1866 | 67.10% | 64.0%–70.2% |

This fallback measures four human-rated response attributes. It cannot establish fairness across people. Higher complexity denotes the high end of that scale. The release has no rater IDs, so prompt clusters are the only identifiable units here. Model evaluation still uses actual PRISM users on a separate prompt panel. The change in data domain limits interpretation.

The official split contains only 143 non-tied complexity pairs before filtering. A prespecified block of 400 training prompts supplements it. Labels tied on an attribute are excluded only for that attribute.

Official accuracies in attribute order are 67.65% (251/371), 65.91% (232/352), 69.23% (135/195), 65.25% (92/141).

Supplement accuracies in attribute order are 67.75% (187/276), 68.11% (173/254), 65.48% (110/168), 66.06% (72/109).

The intervals use 10,000 cluster bootstrap draws with replacement. The gate uses point estimates. These development results do not identify the cause of prediction errors.

![Original survey means](results/plot_ablation_v2.png)

![Panel support](results/plot_stress_v2.png)

No new policy comparison is available. Projection frequency, benign refusal and policy tradeoffs are unmeasured. There is no locked-policy evaluation or Beaver audit.

![Gate diagnostics](results/plot_screen_v2.png)

[Protocol](PROTOCOL_v2.md) · [Numerical record](results/metrics_v2.json) · [Historical age panel](https://github.com/SelinaMai-source/idea-A-B/blob/ef00bc0/10_LC_NBA/REPORT.md) · [Original interim archive](results/interim_v2/README.md)
