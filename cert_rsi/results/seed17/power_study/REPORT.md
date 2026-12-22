# Can a shared 640-question budget detect useful edits?

This CPU simulation uses MBPP paired outcome counts from seed 17. It estimates sensitivity to assumed effects. No new workflow ran, no transfer score entered calibration, and no locked result or deployment decision changed.

![Conditional power and family performance](power.png)

## First candidate, conditional on reaching certification

Rates include the risk check except for the original Bonferroni control. Here the null column is a **single test** under no improvement. Costs count paired questions, each scored on two workflows.

| Method | Null | +3 pp | +4 pp | +5 pp | +6 pp | +7 pp | +8 pp | Mean pairs at +5 pp |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bonf64-original | 0.05% | 0.67% | 1.30% | 2.48% | 4.62% | 7.97% | 13.47% | 64.0 |
| Bonf64 | 0.03% | 0.56% | 1.07% | 2.04% | 3.71% | 6.33% | 10.68% | 64.0 |
| E149 | 0.01% | 0.26% | 0.50% | 1.02% | 1.87% | 3.30% | 5.67% | 64.0 |
| eLOND64 | 0.22% | 1.67% | 2.95% | 5.06% | 8.01% | 12.53% | 19.00% | 64.0 |
| Bonf128 | 0.20% | 3.44% | 7.63% | 15.02% | 27.53% | 45.22% | 67.72% | 128.0 |
| SignLOND128 | 1.22% | 12.73% | 22.76% | 36.98% | 54.55% | 72.76% | 88.51% | 128.0 |
| Spend128 | 0.86% | 7.23% | 13.08% | 22.39% | 36.18% | 54.29% | 75.73% | 124.8 |
| eLOND128 | 0.86% | 7.23% | 13.08% | 22.39% | 36.18% | 54.29% | 75.73% | 124.8 |
| eLOND128-stop | 0.85% | 7.22% | 13.06% | 22.36% | 36.13% | 54.25% | 75.65% | 117.1 |
| Bonf192 | 0.24% | 6.97% | 16.05% | 31.49% | 52.84% | 75.28% | 92.38% | 192.0 |
| SignLOND192 | 1.40% | 21.14% | 37.69% | 58.04% | 77.81% | 91.67% | 98.40% | 192.0 |
| Spend192 | 1.07% | 11.01% | 20.79% | 36.21% | 56.24% | 77.23% | 93.30% | 174.4 |
| eLOND192 | 1.07% | 11.01% | 20.79% | 36.21% | 56.24% | 77.23% | 93.30% | 174.4 |
| eLOND192-stop | 1.06% | 10.91% | 20.57% | 35.77% | 55.62% | 76.58% | 92.78% | 158.5 |

## Ten opportunities with a shared pool

One hypothetical edit arrives each round. The paired bootstrap screen uses 64 fresh simulated fit observations per opportunity. All arms see identical opportunities and potential outcome streams. Fixed-size tests need their full allocation. Sequential tests can spend the final one or two blocks. Unused blocks remain available. A partial budget cannot fund a full fixed-size test.

The all-null column is the chance of **any false acceptance** in ten rounds. Each mixed family has five null and five beneficial opportunities in random order. Power divides true acceptances by five, including skipped and unfunded opportunities. FDR averages the false fraction among deployments with zero assigned when none occur. The final four columns use +5 pp.

| Method | All-null any false | Power +3 pp | Power +5 pp | Power +8 pp | Mixed FDR | ≥1 true | Mean true count | Mean pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Bonf64-original | 0.12% | 0.27% | 1.80% | 13.13% | 0.07% | 8.67% | 0.090 | 292.6 |
| Bonf64 | 0.11% | 0.22% | 1.46% | 10.40% | 0.06% | 7.10% | 0.073 | 292.6 |
| E149 | 0.04% | 0.11% | 0.71% | 5.54% | 0.02% | 3.49% | 0.035 | 292.6 |
| eLOND64 | 0.24% | 0.31% | 1.35% | 7.50% | 0.06% | 6.50% | 0.068 | 292.6 |
| Bonf128 | 0.34% | 1.62% | 10.00% | 56.62% | 0.14% | 41.28% | 0.500 | 542.6 |
| SignLOND128 | 1.27% | 2.98% | 13.73% | 62.81% | 0.28% | 50.03% | 0.687 | 542.6 |
| Spend128 | 1.01% | 1.75% | 7.99% | 45.55% | 0.20% | 34.84% | 0.399 | 539.4 |
| eLOND128 | 1.01% | 1.79% | 8.47% | 52.18% | 0.21% | 34.86% | 0.424 | 539.0 |
| eLOND128-stop | 1.01% | 1.79% | 8.59% | 53.81% | 0.21% | 35.18% | 0.429 | 497.8 |
| Bonf192 | 0.39% | 2.68% | 14.78% | 46.88% | 0.08% | 57.50% | 0.739 | 562.8 |
| SignLOND192 | 1.57% | 5.11% | 20.81% | 48.74% | 0.33% | 70.09% | 1.041 | 562.8 |
| Spend192 | 1.20% | 2.62% | 11.75% | 53.62% | 0.24% | 48.17% | 0.588 | 607.3 |
| eLOND192 | 1.20% | 2.67% | 12.52% | 59.61% | 0.25% | 48.19% | 0.626 | 606.5 |
| eLOND192-stop | 1.20% | 2.78% | 13.43% | 64.41% | 0.24% | 50.87% | 0.671 | 578.8 |

The 95% Wilson interval for all-null e-LOND 192 is 1.08% to 1.33%. Removing the fit screen gives 1.57%. At the risk boundary (10% new adverse probability, +8 pp efficacy), the chance of any e-LOND 192 deployment is 0.44%. The original Bonferroni rule does not test risk.

## Sensitivity to disagreements and adverse outcomes

First e-LOND test with at most 192 questions. Only the simulation parameters vary across rows.

| Calibration | Discordance | New adverse | Null | +3 pp | +5 pp | +8 pp |
|---|---:|---:|---:|---:|---:|---:|
| positive | 8.91% | 0.39% | 1.07% | 11.01% | 36.21% | 93.30% |
| higher_discordance | 19.42% | 0.39% | 1.30% | 5.23% | 12.63% | 37.84% |
| all | 19.42% | 6.43% | 0.18% | 0.68% | 1.44% | 3.82% |

## What changes the result

The +5 pp effect is a hypothetical increase in correctness probability. The positive-fit subset actually averaged +1.09 pp on certification. The first e-LOND test at +5 pp has much higher power than the old 64-pair gate. Most of this advantage disappears against larger fixed-sample controls. At the same 640-pair ceiling, fixed sign LOND 192 finds more moderate improvements. With +8 pp, early stopping frees enough pairs for more true acceptances under sequential testing. There is no uniform winner.

A future independent pilot should measure disagreements and new adverse outcomes on development tasks before choosing a cap. Retain a fixed sign comparator with the same allocation schedule. These simulations do not establish an effect on MATH or justify changing the completed seed-17 gate.

See the [design and assumptions](../../../POWER.md) and [counts, rates, simulation errors and paired-question costs](metrics.json).
