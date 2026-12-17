# BASC-v3 · Incentives in five-game Overcooked partnerships

**Development gate failed. Locked test remains closed.** All method comparisons and figures below are development results. No held-out score is available.

Round 2 won 5 of 36 strict high-cost comparisons by sample mean on DEV. Of these, 0 survive two-sided Holm correction at 0.05. The full policy tied or trailed an ablation on 9 of 12 high-cost ablation comparisons. Selecting the best comparator separately for each row is descriptive.

| c | Endpoint | BASC-v3 | Best baseline | Full − best | Best ablation | Full − best ablation |
| --- | --- | --- | --- | --- | --- | --- |
| 0.6 | cumulative | 619.3600 | LOLA-DiCE (White-Box Oracle) | -71.5400 | w/o History-Commitment | -60.2333 |
| 0.6 | e5_soups | 4.9067 | LOLA-DiCE (Black-Box) | -0.5533 | w/o History-Commitment | -0.5333 |
| 1.0 | cumulative | 616.8067 | LOLA-DiCE (Black-Box) | -50.8667 | w/o History-Commitment | -76.1467 |
| 1.0 | e5_soups | 5.0000 | LOLA-DiCE (White-Box Oracle) | -0.3600 | w/o History-Commitment | -0.2667 |

The research question is whether a history-conditioned leader can preserve sparse team performance when effort is privately costly, using only public partner behavior. We examine whether baselines degrade as partners adapt, how access to the partner model changes scores, and whether filtering, history and incentive regularization add independent gains.

## Stage 1 · Does high private effort cost explain a late-game decline?

The 18,000-game development panel includes 12/12 high-cost method–cost cells with lower mean score **and** lower mean participation in E5 than E1. In 1/12 cells the unadjusted paired 95% t interval for point loss lies above zero. In 0/12 the interval for excess point loss relative to the zero-cost condition lies above zero. These descriptive tests share seeds and are exploratory.

For example, the mean FCP score losses at costs 0, 0.6 and 1.0 are 14.253, 3.473, 1.693 points. A temporal decline also occurs in the common-interest condition. This weakens a general claim of cost-induced collapse.

The oracle-minus-surrogate contrasts in five-game points are +22.033 at c = 0.6 (Holm p = 0.4982) and -10.487 at c = 1.0 (Holm p = 1). The observed order reverses between these costs. The eight oracle comparisons form a separate exploratory family. Neither a universal oracle advantage nor a general loss of cooperation from hidden costs follows.

![Baseline diagnosis](results/plot_gap_diagnosis_v3.png)

For the descriptive tables, Δ means E1 minus E5. Positive values denote a decline. Participation pools work over the five games within a chain, with zero for a zero denominator. Δ pp is the change in episode-specific work share in percentage points. Δ work is the change in the human event count. The official point value of a delivery can vary, so delivery counts are measured directly.

| Leader | c | 5-game points | E5 soups | E5 points | Share % | Δ points | Δ pp | Δ work |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FCP | 0.0 | 636.093 | 4.9400 | 119.120 | 35.19 | +14.253 | +0.03 | +0.667 |
| MEP | 0.0 | 648.887 | 5.0267 | 125.140 | 35.07 | +5.793 | +2.54 | +1.027 |
| COLE | 0.0 | 620.907 | 4.9600 | 122.467 | 35.28 | -0.100 | +1.51 | +0.700 |
| LOLA-DiCE (Black-Box) | 0.0 | 684.847 | 5.3800 | 136.487 | 34.20 | +4.080 | +1.74 | +0.833 |
| LOLA-DiCE (White-Box Oracle) | 0.0 | 684.620 | 5.5867 | 139.620 | 34.13 | -0.507 | +1.15 | +0.407 |
| M-FOS | 0.0 | 629.507 | 5.0267 | 117.807 | 34.89 | +16.860 | -1.55 | +0.547 |
| FCP | 0.3 | 644.673 | 5.1267 | 130.220 | 34.17 | +7.533 | +3.79 | +1.787 |
| MEP | 0.3 | 660.100 | 5.0667 | 125.513 | 34.51 | +6.600 | +2.11 | +1.413 |
| COLE | 0.3 | 639.673 | 5.1133 | 128.040 | 34.44 | -0.333 | +1.45 | +0.693 |
| LOLA-DiCE (Black-Box) | 0.3 | 670.413 | 5.3000 | 128.673 | 33.46 | +14.373 | +2.35 | +1.180 |
| LOLA-DiCE (White-Box Oracle) | 0.3 | 686.080 | 5.4200 | 139.213 | 33.67 | -5.593 | +1.98 | +0.887 |
| M-FOS | 0.3 | 638.300 | 5.0467 | 122.180 | 34.22 | +8.773 | +0.67 | +1.100 |
| FCP | 0.6 | 651.007 | 5.1000 | 128.800 | 33.80 | +3.473 | +0.68 | +0.633 |
| MEP | 0.6 | 630.973 | 5.0133 | 125.467 | 33.65 | +4.673 | +3.26 | +1.413 |
| COLE | 0.6 | 634.800 | 5.0467 | 126.800 | 33.34 | +2.473 | +2.18 | +1.527 |
| LOLA-DiCE (Black-Box) | 0.6 | 668.867 | 5.4600 | 133.653 | 33.38 | +6.607 | +2.10 | +0.673 |
| LOLA-DiCE (White-Box Oracle) | 0.6 | 690.900 | 5.2867 | 132.140 | 33.15 | +4.433 | +2.86 | +1.687 |
| M-FOS | 0.6 | 645.480 | 5.0200 | 127.227 | 33.60 | +6.267 | +2.15 | +1.700 |
| FCP | 1.0 | 649.607 | 4.9800 | 129.587 | 33.48 | +1.693 | +2.55 | +1.207 |
| MEP | 1.0 | 642.667 | 5.0000 | 124.113 | 33.56 | +7.700 | +3.37 | +2.020 |
| COLE | 1.0 | 644.713 | 5.1933 | 129.867 | 33.58 | +2.740 | +2.50 | +1.193 |
| LOLA-DiCE (Black-Box) | 1.0 | 667.673 | 5.1600 | 127.180 | 32.60 | +14.493 | +2.70 | +1.387 |
| LOLA-DiCE (White-Box Oracle) | 1.0 | 657.187 | 5.3600 | 133.767 | 32.80 | +2.213 | +3.02 | +1.460 |
| M-FOS | 1.0 | 642.727 | 4.9733 | 121.887 | 33.59 | +9.900 | +2.54 | +1.807 |

### Paired evidence for score decline

| Leader | c | E1 − E5 | 95% CI | Loss minus zero-cost loss | 95% CI |
| --- | --- | --- | --- | --- | --- |
| FCP | 0.6 | 3.473 | [-8.5748, 15.5215] | -10.780 | [-43.9420, 22.3820] |
| FCP | 1.0 | 1.693 | [-11.0018, 14.3885] | -12.560 | [-42.5692, 17.4492] |
| MEP | 0.6 | 4.673 | [-4.5823, 13.9290] | -1.120 | [-21.4828, 19.2428] |
| MEP | 1.0 | 7.700 | [-3.1916, 18.5916] | +1.907 | [-17.1055, 20.9189] |
| COLE | 0.6 | 2.473 | [-2.0485, 6.9952] | +2.573 | [-8.9249, 14.0716] |
| COLE | 1.0 | 2.740 | [-14.9662, 20.4462] | +2.840 | [-15.8585, 21.5385] |
| LOLA-DiCE (Black-Box) | 0.6 | 6.607 | [-2.8666, 16.0799] | +2.527 | [-14.1809, 19.2342] |
| LOLA-DiCE (Black-Box) | 1.0 | 14.493 | [2.8035, 26.1831] | +10.413 | [-10.9095, 31.7362] |
| LOLA-DiCE (White-Box Oracle) | 0.6 | 4.433 | [-14.0558, 22.9225] | +4.940 | [-14.4115, 24.2915] |
| LOLA-DiCE (White-Box Oracle) | 1.0 | 2.213 | [-19.3129, 23.7395] | +2.720 | [-27.4485, 32.8885] |
| M-FOS | 0.6 | 6.267 | [-6.7313, 19.2646] | -10.593 | [-14.9419, -6.2448] |
| M-FOS | 1.0 | 9.900 | [-4.2046, 24.0046] | -6.960 | [-19.2904, 5.3704] |

The [diagnosis](results/stage1_gap_diagnosis_v3.json) also gives per-seed estimates, changes in raw work, oracle tests and stratification by partner algorithm.

## Stage 2 · Development and selection

There are 18 inequalities at each high cost, plus six zero-cost non-degradation checks against the ablations. Each high-cost endpoint must increase strictly for every comparison. Decisions use unrounded five-seed means. The same baseline panel is reused throughout. See the [optimization log](results/optimization_log_v3.md).

| Round | Context gain | IC steps | 0.6 points / E5 | 1.0 points / E5 | Misses 0.6 /18 | Misses 1.0 /18 | Misses 0 /6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.0 | 80 | 663.127 / 5.2133 | 652.740 / 5.2333 | 9 | 6 | 4 |
| 1 | 4.0 | 80 | 622.093 / 4.9333 | 624.927 / 5.0267 | 16 | 12 | 6 |
| 2 | 4.0 | 200 | 619.360 / 4.9067 | 616.807 / 5.0000 | 17 | 14 | 6 |

Amplifying the context shifted five-game points by -41.03 at c = 0.6, -27.81 at c = 1.0. Local action sensitivity changed from 0.0305 to 0.0724 in mean TV. The Markov control reproduced all 3,000 scores and work counts exactly across these rounds. Lengthening the IC accounting interval at fixed gain shifted points by -2.73 at c = 0.6, -8.12 at c = 1.0. The IC-free control reproduced all 3,000 records across rounds 1 and 2. The last contrast isolates timing under high gain. It does not test a longer interval at unit gain. In 3 of 3 rounds the public estimator failed to improve on a constant 0.5 cost estimate by mean absolute error. Sensitivity to past interactions provides limited evidence about recovery of the private cost.

### DEV comparison

![High-cost comparison](results/plot_main_v3.png)

| Leader | c | 5-game points | E5 soups | E5 points | Share % | Δ points | Δ pp | Δ work |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FCP | 0.6 | 651.007 | 5.1000 | 128.800 | 33.80 | +3.473 | +0.68 | +0.633 |
| MEP | 0.6 | 630.973 | 5.0133 | 125.467 | 33.65 | +4.673 | +3.26 | +1.413 |
| COLE | 0.6 | 634.800 | 5.0467 | 126.800 | 33.34 | +2.473 | +2.18 | +1.527 |
| LOLA-DiCE (Black-Box) | 0.6 | 668.867 | 5.4600 | 133.653 | 33.38 | +6.607 | +2.10 | +0.673 |
| LOLA-DiCE (White-Box Oracle) | 0.6 | 690.900 | 5.2867 | 132.140 | 33.15 | +4.433 | +2.86 | +1.687 |
| M-FOS | 0.6 | 645.480 | 5.0200 | 127.227 | 33.60 | +6.267 | +2.15 | +1.700 |
| BASC-v3 | 0.6 | 619.360 | 4.9067 | 119.007 | 34.31 | +8.980 | +0.82 | +0.980 |
| w/o Effort-Filter | 0.6 | 636.033 | 5.0133 | 124.213 | 34.42 | +8.853 | +2.34 | +1.527 |
| w/o History-Commitment | 0.6 | 679.593 | 5.4400 | 137.420 | 33.25 | +2.220 | +3.79 | +1.633 |
| w/o IC-Regularizer | 0.6 | 617.587 | 4.9067 | 124.007 | 34.53 | +5.780 | +1.61 | +1.147 |
| FCP | 1.0 | 649.607 | 4.9800 | 129.587 | 33.48 | +1.693 | +2.55 | +1.207 |
| MEP | 1.0 | 642.667 | 5.0000 | 124.113 | 33.56 | +7.700 | +3.37 | +2.020 |
| COLE | 1.0 | 644.713 | 5.1933 | 129.867 | 33.58 | +2.740 | +2.50 | +1.193 |
| LOLA-DiCE (Black-Box) | 1.0 | 667.673 | 5.1600 | 127.180 | 32.60 | +14.493 | +2.70 | +1.387 |
| LOLA-DiCE (White-Box Oracle) | 1.0 | 657.187 | 5.3600 | 133.767 | 32.80 | +2.213 | +3.02 | +1.460 |
| M-FOS | 1.0 | 642.727 | 4.9733 | 121.887 | 33.59 | +9.900 | +2.54 | +1.807 |
| BASC-v3 | 1.0 | 616.807 | 5.0000 | 124.193 | 34.01 | +5.313 | +1.05 | +0.780 |
| w/o Effort-Filter | 1.0 | 628.253 | 4.7933 | 120.260 | 34.15 | +11.800 | +2.78 | +2.113 |
| w/o History-Commitment | 1.0 | 692.953 | 5.2667 | 135.853 | 33.14 | +5.093 | +3.88 | +1.833 |
| w/o IC-Regularizer | 1.0 | 617.167 | 4.8200 | 119.220 | 35.10 | +9.720 | -0.01 | +0.880 |

![Trajectories](results/plot_long_horizon_v3.png)

![Ablations](results/plot_ablation_v3.png)

### Does the history channel distinguish private costs?

This post hoc dev diagnostic replays the 600 original full-policy chains per round, using the same action uniforms. Every recorded game must match before an estimate is logged. The simulator uses cost during adaptation. The analyst joins those labels to predictions only after inference. For each chain we average the 50 threshold estimates. We also compare action distributions at the same visited states with the recurrent input present and zeroed. TV is mean total variation. The last column measures how often the most likely action changes.

| Round | Estimate c=0 | c=0.3 | c=0.6 | c=1.0 | MAE | TV | Changed % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.5613 | 0.5615 | 0.5617 | 0.5607 | 0.3302 | 0.03046 | 4.457 |
| 1 | 0.5455 | 0.5455 | 0.5455 | 0.5456 | 0.3276 | 0.07239 | 10.416 |
| 2 | 0.5484 | 0.5489 | 0.5489 | 0.5488 | 0.3268 | 0.07288 | 10.092 |

The final estimate changes by +0.0003 between the extreme cost conditions. A constant 0.5 estimate has mean absolute error 0.3250. The filter is trained against a public proxy, so this check measures its usefulness for recovering cost. Masking context measures local action sensitivity. It cannot identify how a different policy would have changed the partner learning trajectory. Replays add no independent observations.

### Common-interest and intermediate-cost checks

| Leader | c | 5-game points | E5 soups | E5 points | Share % | Δ points | Δ pp | Δ work |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FCP | 0.0 | 636.093 | 4.9400 | 119.120 | 35.19 | +14.253 | +0.03 | +0.667 |
| MEP | 0.0 | 648.887 | 5.0267 | 125.140 | 35.07 | +5.793 | +2.54 | +1.027 |
| COLE | 0.0 | 620.907 | 4.9600 | 122.467 | 35.28 | -0.100 | +1.51 | +0.700 |
| LOLA-DiCE (Black-Box) | 0.0 | 684.847 | 5.3800 | 136.487 | 34.20 | +4.080 | +1.74 | +0.833 |
| LOLA-DiCE (White-Box Oracle) | 0.0 | 684.620 | 5.5867 | 139.620 | 34.13 | -0.507 | +1.15 | +0.407 |
| M-FOS | 0.0 | 629.507 | 5.0267 | 117.807 | 34.89 | +16.860 | -1.55 | +0.547 |
| BASC-v3 | 0.0 | 611.813 | 5.0133 | 121.413 | 35.55 | +5.380 | +0.16 | +0.820 |
| w/o Effort-Filter | 0.0 | 644.000 | 5.1800 | 126.827 | 34.78 | +6.247 | +2.85 | +1.367 |
| w/o History-Commitment | 0.0 | 688.667 | 5.5000 | 134.433 | 34.24 | +6.813 | +1.96 | +0.820 |
| w/o IC-Regularizer | 0.0 | 625.467 | 5.1267 | 124.733 | 35.70 | +9.667 | -0.18 | +0.480 |
| FCP | 0.3 | 644.673 | 5.1267 | 130.220 | 34.17 | +7.533 | +3.79 | +1.787 |
| MEP | 0.3 | 660.100 | 5.0667 | 125.513 | 34.51 | +6.600 | +2.11 | +1.413 |
| COLE | 0.3 | 639.673 | 5.1133 | 128.040 | 34.44 | -0.333 | +1.45 | +0.693 |
| LOLA-DiCE (Black-Box) | 0.3 | 670.413 | 5.3000 | 128.673 | 33.46 | +14.373 | +2.35 | +1.180 |
| LOLA-DiCE (White-Box Oracle) | 0.3 | 686.080 | 5.4200 | 139.213 | 33.67 | -5.593 | +1.98 | +0.887 |
| M-FOS | 0.3 | 638.300 | 5.0467 | 122.180 | 34.22 | +8.773 | +0.67 | +1.100 |
| BASC-v3 | 0.3 | 620.320 | 4.9800 | 120.273 | 34.16 | +9.087 | +0.70 | +1.007 |
| w/o Effort-Filter | 0.3 | 636.153 | 5.0467 | 122.613 | 34.13 | +8.800 | +2.46 | +1.793 |
| w/o History-Commitment | 0.3 | 692.267 | 5.4200 | 142.213 | 33.35 | -5.280 | +2.48 | +0.860 |
| w/o IC-Regularizer | 0.3 | 613.393 | 4.9400 | 116.827 | 34.99 | +11.967 | +2.00 | +1.013 |

### Seed-level results · DEV

Each entry gives five-game points and E5 deliveries, averaged over 30 deployments per seed and cost. Each seed covers five layouts, three partner learners and two seats.

| c | Method | 42 | 123 | 2026 | 777 | 999 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.6 | FCP | 669.933 / 5.3667 | 624.767 / 5.1333 | 676.600 / 5.3333 | 680.567 / 5.0333 | 603.167 / 4.6333 |
| 0.6 | MEP | 626.933 / 4.9333 | 628.133 / 4.9333 | 632.800 / 5.1667 | 624.000 / 5.3667 | 643.000 / 4.6667 |
| 0.6 | COLE | 671.567 / 5.3667 | 605.467 / 4.9333 | 671.500 / 5.6000 | 600.567 / 4.7000 | 624.900 / 4.6333 |
| 0.6 | LOLA-DiCE (Black-Box) | 670.033 / 5.4000 | 646.900 / 5.3333 | 679.033 / 5.4000 | 685.900 / 5.6667 | 662.467 / 5.5000 |
| 0.6 | LOLA-DiCE (White-Box Oracle) | 706.933 / 5.5667 | 694.500 / 5.2667 | 678.267 / 4.9333 | 687.133 / 5.6000 | 687.667 / 5.0667 |
| 0.6 | M-FOS | 658.933 / 5.3667 | 610.300 / 4.8333 | 651.867 / 5.3333 | 648.467 / 4.9000 | 657.833 / 4.6667 |
| 0.6 | BASC-v3 | 663.933 / 4.7000 | 622.767 / 4.8667 | 639.667 / 5.1000 | 610.500 / 5.2000 | 559.933 / 4.6667 |
| 0.6 | w/o Effort-Filter | 653.600 / 4.5667 | 640.700 / 5.2667 | 641.267 / 5.3333 | 664.567 / 5.2333 | 580.033 / 4.6667 |
| 0.6 | w/o History-Commitment | 679.500 / 5.2667 | 627.900 / 5.1000 | 723.967 / 5.7000 | 672.333 / 5.5667 | 694.267 / 5.5667 |
| 0.6 | w/o IC-Regularizer | 600.433 / 5.0333 | 568.500 / 4.1000 | 628.000 / 5.1333 | 631.000 / 5.1667 | 660.000 / 5.1000 |
| 1.0 | FCP | 653.533 / 5.0000 | 659.533 / 4.9667 | 634.033 / 4.7667 | 670.900 / 5.2667 | 630.033 / 4.9000 |
| 1.0 | MEP | 648.567 / 4.7000 | 660.033 / 5.2333 | 635.500 / 4.8333 | 660.533 / 5.2000 | 608.700 / 5.0333 |
| 1.0 | COLE | 645.867 / 4.8667 | 635.067 / 5.4333 | 705.100 / 5.6333 | 610.733 / 4.8000 | 626.800 / 5.2333 |
| 1.0 | LOLA-DiCE (Black-Box) | 678.967 / 5.1667 | 619.833 / 5.1667 | 701.833 / 5.4333 | 696.133 / 5.1667 | 641.600 / 4.8667 |
| 1.0 | LOLA-DiCE (White-Box Oracle) | 663.333 / 5.5333 | 624.267 / 5.2000 | 670.533 / 5.5667 | 659.433 / 5.2667 | 668.367 / 5.2333 |
| 1.0 | M-FOS | 651.933 / 5.2000 | 604.333 / 4.5000 | 675.900 / 5.3333 | 646.733 / 5.0667 | 634.733 / 4.7667 |
| 1.0 | BASC-v3 | 668.133 / 5.3000 | 638.600 / 5.3667 | 616.900 / 4.5333 | 629.600 / 5.4667 | 530.800 / 4.3333 |
| 1.0 | w/o Effort-Filter | 632.667 / 4.6333 | 621.833 / 4.9333 | 649.133 / 5.1667 | 644.000 / 4.6333 | 593.633 / 4.6000 |
| 1.0 | w/o History-Commitment | 678.600 / 5.4000 | 677.767 / 4.5333 | 727.100 / 5.1333 | 705.800 / 5.5667 | 675.500 / 5.7000 |
| 1.0 | w/o IC-Regularizer | 610.400 / 4.9667 | 563.833 / 4.0000 | 589.000 / 4.5667 | 675.800 / 5.5333 | 646.800 / 5.0333 |

### Paired differences · DEV

Δ is BASC-v3 minus comparator. Intervals are unadjusted two-sided paired t intervals with four degrees of freedom. Holm adjustment covers all 36 high-cost comparisons jointly. The exact two-sided sign-flip sensitivity test has a minimum attainable p of 0.0625 with five nonzero independent pairs. Degenerate comparisons receive a conservative t-test p of one. Development inference is exploratory because the same seeds informed selection.

| Cost | Endpoint | Comparator | Δ | 95% CI | p | Holm p | Exact p |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.6 | cumulative | FCP | -31.6467 | [-66.6286, 3.3353] | 0.065936 | 1 | 0.0625 |
| 0.6 | cumulative | MEP | -11.6133 | [-66.6294, 43.4028] | 0.5893 | 1 | 0.6875 |
| 0.6 | cumulative | COLE | -15.4400 | [-57.0788, 26.1988] | 0.36141 | 1 | 0.4375 |
| 0.6 | cumulative | LOLA-DiCE (Black-Box) | -49.5067 | [-98.0471, -0.9663] | 0.047263 | 1 | 0.0625 |
| 0.6 | cumulative | LOLA-DiCE (White-Box Oracle) | -71.5400 | [-115.8034, -27.2766] | 0.010928 | 0.37154 | 0.0625 |
| 0.6 | cumulative | M-FOS | -26.1200 | [-81.4537, 29.2137] | 0.26018 | 1 | 0.375 |
| 0.6 | cumulative | w/o Effort-Filter | -16.6733 | [-46.8853, 13.5387] | 0.20022 | 1 | 0.1875 |
| 0.6 | cumulative | w/o History-Commitment | -60.2333 | [-125.6529, 5.1863] | 0.062882 | 1 | 0.0625 |
| 0.6 | cumulative | w/o IC-Regularizer | +1.7733 | [-80.4280, 83.9746] | 0.95511 | 1 | 1 |
| 0.6 | e5_soups | FCP | -0.1933 | [-0.5918, 0.2052] | 0.24923 | 1 | 0.25 |
| 0.6 | e5_soups | MEP | -0.1067 | [-0.2215, 0.0082] | 0.061416 | 1 | 0.125 |
| 0.6 | e5_soups | COLE | -0.1400 | [-0.7131, 0.4331] | 0.53479 | 1 | 0.5 |
| 0.6 | e5_soups | LOLA-DiCE (Black-Box) | -0.5533 | [-0.8161, -0.2906] | 0.0042669 | 0.15361 | 0.0625 |
| 0.6 | e5_soups | LOLA-DiCE (White-Box Oracle) | -0.3800 | [-0.8349, 0.0749] | 0.081199 | 1 | 0.125 |
| 0.6 | e5_soups | M-FOS | -0.1133 | [-0.5635, 0.3368] | 0.52307 | 1 | 0.75 |
| 0.6 | e5_soups | w/o Effort-Filter | -0.1067 | [-0.3674, 0.1541] | 0.31954 | 1 | 0.375 |
| 0.6 | e5_soups | w/o History-Commitment | -0.5333 | [-0.8485, -0.2181] | 0.0093239 | 0.32634 | 0.0625 |
| 0.6 | e5_soups | w/o IC-Regularizer | +0.0000 | [-0.5853, 0.5853] | 1 | 1 | 1 |
| 1.0 | cumulative | FCP | -32.8000 | [-85.1809, 19.5809] | 0.1571 | 1 | 0.125 |
| 1.0 | cumulative | MEP | -25.8600 | [-69.1840, 17.4640] | 0.17281 | 1 | 0.1875 |
| 1.0 | cumulative | COLE | -27.9067 | [-101.2741, 45.4608] | 0.3505 | 1 | 0.5 |
| 1.0 | cumulative | LOLA-DiCE (Black-Box) | -50.8667 | [-117.2970, 15.5637] | 0.10066 | 1 | 0.1875 |
| 1.0 | cumulative | LOLA-DiCE (White-Box Oracle) | -40.3800 | [-115.8230, 35.0630] | 0.21145 | 1 | 0.25 |
| 1.0 | cumulative | M-FOS | -25.9200 | [-95.7577, 43.9177] | 0.36102 | 1 | 0.375 |
| 1.0 | cumulative | w/o Effort-Filter | -11.4467 | [-59.8487, 36.9553] | 0.54729 | 1 | 0.625 |
| 1.0 | cumulative | w/o History-Commitment | -76.1467 | [-142.8408, -9.4525] | 0.033859 | 1 | 0.0625 |
| 1.0 | cumulative | w/o IC-Regularizer | -0.3600 | [-99.0926, 98.3726] | 0.99241 | 1 | 1 |
| 1.0 | e5_soups | FCP | +0.0200 | [-0.4857, 0.5257] | 0.91786 | 1 | 0.9375 |
| 1.0 | e5_soups | MEP | -0.0000 | [-0.6297, 0.6297] | 1 | 1 | 1 |
| 1.0 | e5_soups | COLE | -0.1933 | [-1.1690, 0.7823] | 0.61148 | 1 | 0.625 |
| 1.0 | e5_soups | LOLA-DiCE (Black-Box) | -0.1600 | [-0.8153, 0.4953] | 0.53504 | 1 | 0.5625 |
| 1.0 | e5_soups | LOLA-DiCE (White-Box Oracle) | -0.3600 | [-1.0819, 0.3619] | 0.2384 | 1 | 0.3125 |
| 1.0 | e5_soups | M-FOS | +0.0267 | [-0.7935, 0.8469] | 0.93241 | 1 | 0.875 |
| 1.0 | e5_soups | w/o Effort-Filter | +0.2067 | [-0.5750, 0.9884] | 0.50363 | 1 | 0.5 |
| 1.0 | e5_soups | w/o History-Commitment | -0.2667 | [-1.2652, 0.7318] | 0.49956 | 1 | 0.5625 |
| 1.0 | e5_soups | w/o IC-Regularizer | +0.1800 | [-0.7641, 1.1241] | 0.62457 | 1 | 0.75 |

## What a commitment would have to achieve

Let π be a fixed, publicly known mapping from histories to leader action distributions. At follower information history h, compare a proposed action a with every deviation b, followed in both branches by the prescribed continuation. Let ΔS and ΔW denote the resulting differences in expected remaining team points divided by 20 and cumulative follower work, respectively. The sign convention is a minus b.

**Conditional proposition.** With finite horizon, perfect recall, fixed private cost c, and a follower maximizing expected utility S − cW, the prescribed follower policy is strictly sequentially optimal if ΔS > cΔW holds for every alternative at every decision history. For a pure prescription this strict inequality is also necessary for a unique continuation action at each such history.

**Proof.** At the last decision the inequality compares the two immediate utilities directly. Suppose the prescribed continuation is optimal at all later histories. Then the difference in continuation values at the present history is exactly ΔS − cΔW by linearity of expectation. Strict positivity selects the prescribed action uniquely. Backward induction completes the argument. Conversely, any weakly preferred single deviation followed by the prescription contradicts unique optimality at that history. This is a follower best-response condition for a given commitment. A Stackelberg solution would additionally require the leader to optimize over commitments against these responses.

The simulator uses bounded learning rules. The proxies receive no explicit policy announcement. An observed average yield per work event cannot identify the counterfactual ΔS or the true private cost. GRU memory lets identical boards produce different policies after different public histories. This capacity alone establishes neither the necessity of memory in this game nor optimal commitment, equilibrium, or strict incentives. An ablation measures the effect of an implementation under the training budget.

## Experimental design

The [pinned official simulator](https://github.com/HumanCompatibleAI/overcooked_ai/tree/739950a079cdaed5a44fcc662efc40244c205d06) supplies all six primitive actions, the kitchen dynamics, sparse points, delivery events and shaping. The five layouts are cramped_room, asymmetric_advantages, coordination_ring, counter_circuit and forced_coordination. Official training logs from 2019, plus the 2020 counter_circuit log, supply both seats for the lossless-input human BC networks. Each network is fit for 18 epochs. Leaders share a separate ten-epoch imitation warm start from 32 noisy scripted two-seat games per layout. The same initial leader is reused across methods for each seed and layout.

Each leader gets 24 five-game PPO updates per seed and layout. Adaptive training covers the entire learner × cost × seat grid once in randomized order. Static-population methods train on simulated teammates. Population construction and COLE cross-play require extra environment steps. Three PPO epochs use a 0.2 clip, entropy weight 0.01, actor learning rate 0.00015, critic and recurrent rates 0.001 and gradient norm cap 1. Discount is one across all 2,000 steps, with standardized GAE(0.97) and Monte Carlo advantages weighted 0.8 and 0.2. Official per-agent shaping is summed and anneals to zero by 65% of the training schedule. Evaluation uses only sparse points, including for the public component of partner adaptation. Raw cost assignments are confined to the simulator and evaluation ledger.

The BC partner persists over five fresh 400-step games with fixed roles. Every 40 steps its utility is team points divided by 20 minus c per work event. Work counts onion and tomato pot additions and dish pickups. It misses handoffs, navigation and other useful effort. PG uses normalized discounted returns. The DQN proxy uses bootstrapped one-step smooth-L1 regression on BC logits, without replay or a target network. Slack uses advantage-weighted imitation with extra sensitivity to negative advantages when the robot leads within a window. All three have a BC KL anchor and use clipped SGD at 0.016. The task models interacting software agents. Observations cannot establish behavior or motives of real people.

### References and implementation scope

* [FCP](https://proceedings.neurips.cc/paper/2021/hash/797134c3e42371bb4979a462eb2f042a-Abstract.html) uses nine uniformly sampled snapshots. [MEP](https://arxiv.org/abs/2112.11701) uses three surprise-regularized population members and inverse moving-score sampling. [COLE](https://arxiv.org/abs/2302.04831) grows a population from three final snapshots, uses inverse best-response indegree and includes periodic self-play. These are budgeted local implementations. Their population sizes, selection procedures and training costs differ.
* Both [LOLA](https://openai.com/index/learning-with-opponent-learning-awareness/) variants use a [DiCE estimator](https://proceedings.mlr.press/v80/foerster18a.html) over 40-step windows with a 0.02 shared last-layer response step in the first PPO epoch. The black-box surrogate fits visible state and observed actions by classification. The oracle uses the actual partner's pre-update hidden activations and logits in each window. Both assume a common-payoff response, remain blind to cost and have no privileged evaluation inputs. The oracle is an information reference with no guaranteed performance ordering.
* The [M-FOS](https://proceedings.mlr.press/v162/lu22d.html) adaptation summarizes within-game windows in an inner GRU. An outer GRU changes the next game's policy context. It uses the same five-game PPO update. These comparisons evaluate the local adaptations, without asserting exact reproduction of the authors' training pipelines.
* BASC-v3 reads work totals, public score increments, interaction and idle rates, the preceding game summary and time. After each window a GRU predicts share, change in share and a behavioral threshold. Auxiliary targets use a uniform grid of 21 thresholds from zero to one. A rise in participation increases the likelihood of thresholds below the preceding observed soup yield per human work event, with logistic slope four. The reverse update applies after a decline. Ties and missing exposures contribute no evidence. The posterior mean is a behavioral proxy. A second GRU conditions actor and critic on the resulting history.
* The IC penalty is the positive part of the block-start threshold minus realized sparse soups per human work event, taking yield zero for no human work and initial threshold 0.5. A detached penalty at the block end changes policy advantages. No HVP or imbalance constraint is used. Removing the filter sends raw summaries to memory and uses the direct public threshold proxy for IC. Removing history sets both policy and critic context to zero while keeping IC. Removing IC sets only its weight to zero.

See the [analysis plan](v3/PROTOCOL.md) and [reproduction instructions](v3/README.md). Each policy is paired across public random draws, including across costs. Different actions can still induce different states. Seeds are the five units for inference, with layouts, learner types and seats balanced within each seed. A fresh test stream would sample additional draws from this same simulator. There is no claim of generalization to held-out human participants or unseen kitchens.

## Audit trail

The [metrics](results/metrics_v3.json), [ablations](results/ablations_v3.json) and [stratified results](results/stress_test_v3.json) contain the underlying estimates. A full CSV and decision file accompany each round. The report generator checks exact CSV cell coverage, regenerates the statistics and validates both report copies. Model checkpoints stay in local experiment storage.
