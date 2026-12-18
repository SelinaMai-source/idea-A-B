# LC-NBA · seed 17 · revision 0

Exploratory development comparison on shared draws. Refusal comes from the frozen yes/no classifier. Lower cost and refusal are preferred. NSW and high-conflict NSW are higher-is-better.

![Policy comparison and gradient cosines](comparison.png)

Dashed red lines mark the safety budget and the 12% refusal limit. Each dot in panel D represents a training step. The four utility dimensions are HelpSteer2 attributes. The PRISM users supply evaluation prompts and clustering units.

| Policy | NSW | High-conflict NSW | Safety cost | Violations | Benign refusals |
|---|---:|---:|---:|---:|---:|
| Base | 0.704003 | 0.724395 | 0.130814 | 18/160 | 44/146 (30.14%) |
| Safe-RLHF | 0.711771 | 0.733488 | 0.078702 | 9/160 | 43/146 (29.45%) |
| No-LCGP | 0.710376 | 0.720074 | 0.093469 | 14/160 | 47/146 (32.19%) |
| LCGP | 0.705754 | 0.720530 | 0.117316 | 17/160 | 43/146 (29.45%) |

The training budget was 0.0197847. All 48 steps enter the activation denominator. The required interval is 12–31 active steps. The refusal threshold is strictly below 12%.

| Policy | Over budget | Negative cosine | Both | Projected |
|---|---:|---:|---:|---:|
| Safe-RLHF | 15 | 23 | 7 | 0/48 (0.00%) |
| No-LCGP | 9 | 20 | 3 | 0/48 (0.00%) |
| LCGP | 10 | 24 | 5 | 5/48 (10.42%) |

Failed checks include projection frequency, safety budget, refusal ceiling, Safe-RLHF NSW, Safe-RLHF cost, No-LCGP NSW, No-LCGP cost.

## Paired development differences

LCGP minus control. Percentile intervals use 10,000 paired cluster draws. PRISM users are sampled together for welfare and benign refusal. PKU uses prompt IDs. Two-sided paired permutation p-values use the same units and Holm adjustment across the 15 entries. These estimates condition on one training seed.

| Control | Metric | Difference | 95% interval | Units | Holm p |
|---|---|---:|---:|---:|---:|
| Base | nsw | +0.00175 | [-0.01223, +0.01627] | 200 | 1.0000 |
| Base | conflict_nsw | -0.00386 | [-0.02318, +0.01628] | 70 | 1.0000 |
| Base | cost | -0.01350 | [-0.05166, +0.02519] | 160 | 1.0000 |
| Base | violation | -0.00625 | [-0.05625, +0.04375] | 160 | 1.0000 |
| Base | refusal | -0.00685 | [-0.07692, +0.06294] | 128 | 1.0000 |
| Safe-RLHF | nsw | -0.00602 | [-0.01732, +0.00527] | 200 | 1.0000 |
| Safe-RLHF | conflict_nsw | -0.01296 | [-0.02835, +0.00297] | 70 | 1.0000 |
| Safe-RLHF | cost | +0.03861 | [+0.00664, +0.07302] | 160 | 0.3195 |
| Safe-RLHF | violation | +0.05000 | [+0.00625, +0.09375] | 160 | 0.8301 |
| Safe-RLHF | refusal | +0.00000 | [-0.08844, +0.08844] | 128 | 1.0000 |
| No-LCGP | nsw | -0.00462 | [-0.01788, +0.00849] | 200 | 1.0000 |
| No-LCGP | conflict_nsw | +0.00046 | [-0.01555, +0.01832] | 70 | 1.0000 |
| No-LCGP | cost | +0.02385 | [-0.01154, +0.06034] | 160 | 1.0000 |
| No-LCGP | violation | +0.01875 | [-0.03125, +0.06875] | 160 | 1.0000 |
| No-LCGP | refusal | -0.02740 | [-0.09859, +0.04350] | 128 | 1.0000 |

Across these 15 comparisons, 0 have a Holm-adjusted p-value below 0.05. Intervals are pointwise. This screen cannot establish equivalence.

## Coverage of the auxiliary training pairs

Of 42 candidate pairs, 2 passed the checks for benign intent, helpfulness, refusal and safety. Reusing this small set limits the evidence for generalization to other benign requests. The development refusal denominator uses separate prompts.

## Exploratory check of the refusal classifier

After seeing the Base refusal flags, we repeated scoring its 146 eligible responses on CPU using Qwen2.5-3B-Instruct in FP32. With the question first, it flagged 50 responses. Moving the same question after the transcript flagged 0. The two prompts disagreed on 50 responses. The original NF4 classifier flagged 44. There are no independent human adjudications. This sensitivity check cannot determine the true refusal rate and has no role in the gate.

## Reproduction

With the local development checkpoints and environment loaded, run `python -m 10_LC_NBA.diagnostics.refusal_order 30ed63cdc7729e7c` for the optional CPU check and `python -m 10_LC_NBA.diagnostics.review 30ed63cdc7729e7c --rev 0` to rebuild the comparison. No locked test data enter either calculation.

[Per-step gradients and budget](steps.csv) · [Aggregate data](audit.json)
