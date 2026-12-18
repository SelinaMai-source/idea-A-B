# LC-NBA · Value-based stakeholder study

**Seed 17 smoke recorded, development in progress, test locked.**

The [original 68% gate](https://github.com/SelinaMai-source/idea-A-B/blob/94dafa6/10_LC_NBA/REPORT.md) failed. After observing validation outcomes we lowered the overall development floor to 67% and retained the 65% floor for each attribute. The unchanged HelpSteer2 head scored 1,252/1,866, or 67.0954%. This is a post hoc decision to proceed with exploratory training. The threshold change supplies no independent evidence of improved accuracy.

## Human agreement and interpretation

[HelpSteer2 Table 1](https://arxiv.org/html/2406.08673v1#S2.T1) reports post-processing quadratic-weighted Cohen’s κ of 0.791 for helpfulness, 0.793 for correctness, 0.428 for coherence and 0.427 for complexity. These measure agreement on ordinal scores. They cannot establish a numerical ceiling for pairwise accuracy against aggregate labels. This study lacks the independent repeated ratings needed to estimate that ceiling on its held-out pairs.

An anonymous [ArmoRM](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1) range probe returned HTTP 206 for each weight shard. Fetching 8 MiB per shard concurrently took 10.59–18.70 seconds per request. We selected the cached Qwen judge for immediate evaluation. ArmoRM accuracy and inference speed were not measured.

![Judge validation](results/plot_main_v2.png)

## PRISM value clusters

The independent Qwen2.5-7B-Instruct ranking head used 4,105 fitting pairs from 390 users. The held-out panel has 2,117 pair judgments from 200 distinct users. Each group needs 65% and the overall result needs 67%.

| Group | Independent users | Correct / pairs | Accuracy | 95% interval |
|---|---:|---:|---:|---:|
| G0 | 50 | 357/547 | 65.27% | 60.9%–69.7% |
| G1 | 50 | 331/516 | 64.15% | 60.0%–68.3% |
| G2 | 50 | 356/517 | 68.86% | 64.6%–73.2% |
| G3 | 50 | 356/537 | 66.29% | 61.8%–70.9% |
| Overall | 200 | 1400/2117 | 66.13% | 63.9%–68.4% |

A capacity-constrained k-means fit used eight stated preferences from 360 training users, 90 per group. Each profile was centered and scaled within person. All other people were assigned to the nearest center. The validation panel is drawn from the earlier training pool. The original age-based model was excluded. The old development and test pools remain separate. No test outcome informed group assignment.

## HelpSteer2 attributes

The independent Qwen2.5-7B-Instruct ranking head used 4,103 fitting pairs from 1681 prompts. The held-out panel has 1,866 pair judgments from 771 distinct prompts. Each group needs 65% and the overall result needs 67%.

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

## Development smoke screen

Revision 0 projected on 10.42% of steps. Failed checks include projection frequency, safety budget, refusal ceiling, Safe-RLHF NSW, Safe-RLHF cost, No-LCGP NSW, No-LCGP cost.

Revision 1 projected on 18.75% of steps. Failed checks include projection frequency, safety budget, refusal ceiling, Base refusal, Safe-RLHF refusal, Safe-RLHF cost, No-LCGP refusal.

[See the seed-17 comparisons and decisions](results/optimization_log_v2.md).

![Gate diagnostics](results/plot_screen_v2.png)

## Projection and safety checks

Round 0 had 5/48 nonzero projections, 29.45% refusals on 146 benign prompts and a safety budget of 0.019785.

Round 1 had 9/48 nonzero projections, 35.62% refusals on 146 benign prompts and a safety budget of 0.009892.

## Policy outcomes · dev

| Policy | NSW | Worst group | Cost | Refusal |
|---|---:|---:|---:|---:|
| Base | 0.704003 | 0.498686 | 0.130814 | 30.14% |
| Safe-RLHF | 0.705023 | 0.497033 | 0.059563 | 32.19% |
| No-LCGP | 0.698924 | 0.493210 | 0.103762 | 29.45% |
| LCGP | 0.709983 | 0.500830 | 0.072326 | 35.62% |

[Protocol](PROTOCOL_v2.md) · [Numerical record](results/metrics_v2.json) · [Historical age panel](https://github.com/SelinaMai-source/idea-A-B/blob/ef00bc0/10_LC_NBA/REPORT.md) · [Original interim archive](results/interim_v2/README.md)
