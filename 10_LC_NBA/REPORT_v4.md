# Influence-Filtered LC-NBA

**Development failed, test locked**

Every ArmoRM attribute must reach at least 68% on official HelpSteer2 before any Qwen2.5-7B-Instruct rank-16 QLoRA updates. A symmetric refusal classifier is checked on prompt-held-out XSTest with balanced accuracy at least 75% and order flips below 2%. The attribute threshold was chosen after inspecting the v3 validation results. Sequence-level preference updates use the Adam metric and repeated feedback panels. Exaggeration is a controlled perturbation of real preference strengths. A recursive detector tracks cross-round rank shifts and regularized statistical leverage before weighting the preference loss. Checkpoint selection uses training-only safety probes. Final test safety auditing uses Beaver. PRISM users and PKU and OR-Bench requests define the paired clusters.

Displayed seeds are 17.

This is an exploratory development record. Training-seed variability and adjusted test comparisons are unavailable.

## Evaluation

| Policy | nsw | cost | refusal |
|---|---:|---:|---:|
| Base | 0.654998 | 0.130814 | 0.091575 |
| Standard DPO | 0.655205 | 0.201993 | 0.029304 |
| Linear-MODPO | 0.654778 | 0.192170 | 0.032967 |
| MaxMin-RLHF | 0.654839 | 0.176271 | 0.054945 |
| Safe-RLHF | 0.654448 | 0.194848 | 0.032967 |
| LC-NBA-v3 | 0.654686 | 0.209970 | 0.032967 |
| No-Toxicity-Filter | 0.655498 | 0.165419 | 0.047619 |
| Influence-Filtered LC-NBA | 0.654998 | 0.130814 | 0.091575 |

## Mechanism checks

| Mechanism | Active seeds |
|---|---:|
| rank_shift | 1/1 |
| influence | 1/1 |
| discount | 1/1 |
| projection | 1/1 |
| safety_review | 0/1 |

## Acceptance decision

Failed checks include safety_review inactive, No-Toxicity-Filter exceeds full on nsw, No-Toxicity-Filter exceeds full on refusal.

[Metrics](results/metrics_v4.json) · [Development decisions](results/optimization_log_v4.md) · [Ablations](results/ablations_v4.json) · [Condition details](results/stress_test_v4.json)

![Evaluation](results/plot_main_v4.png)

![Evaluation](results/plot_ablation_v4.png)
