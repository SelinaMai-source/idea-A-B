# BASC development record

negative dev, test locked

The [f218930 series](archive_f218930/optimization_log_v2.md) is archived alongside [eac9987](archive_eac9987/optimization_log_v2.md). Inertia is retired. In the archived eac9987 development series the full model's drift versus No-Inertia was 1.0650 vs 1.0833 in revision 0, 1.0517 vs 0.9717 in revision 1, and 1.0317 vs 0.9650 in revision 2. Its early advantage did not persist. The present two-component model omits Inertia in every run.

One new development panel. No adaptive changes after the panel started. Training uses the same initialization per seed and layout and the same number of leader updates. The starting coefficient on joint shaping is 1 and reaches zero at 65% of the training schedule. The [training trace](training_v2.csv) records sparse outcomes, shaping weights and post-update multipliers. The [deployment trace](episodes_v2.csv) contains all five episodes per partner.

## Development selection

One six-arm factorial sweep, no adaptive revisions. Rank by positive excess above 0.35, then higher five-game return, higher first-game return, smaller α and smaller μ. The selected arm is reused at the primary budget. There are 750 distinct training jobs, 54,000 leader rollouts and 45,000 evaluation games on dev.

| α | μ | E1 sparse reward | E1 drift | E1 soups | Five-game return | Meets 0.35 | Selected |
|---:|---:|---:|---:|---:|---:|---|---|
| 0.01 | 0.25 | 136.427 | 0.6083 | 5.680 | 655.123 | no |  |
| 0.01 | 0.50 | 131.053 | 0.5767 | 5.657 | 651.350 | no | yes |
| 0.02 | 0.25 | 134.170 | 0.6483 | 5.763 | 664.377 | no |  |
| 0.02 | 0.50 | 130.620 | 0.7350 | 5.640 | 645.913 | no |  |
| 0.04 | 0.25 | 132.323 | 0.6850 | 5.840 | 647.043 | no |  |
| 0.04 | 0.50 | 126.177 | 0.5800 | 5.627 | 628.297 | no |  |

## Decision rules

1. BASC-v2 must average more than 0.6 deliveries on each of the first four layouts in episode 1.
2. Both full and No-Barrier must beat No-Implicit on reward and deliveries. No-Barrier must also beat all four unconstrained controls. Full must have lower drift than No-Barrier.
3. At budget 0.35 the full policy must be feasible and beat every feasible Lag control on reward. Every measured point for each Lag control must be covered by a full-policy point with no more drift and at least as much reward, including at least one strict improvement per control.
4. Versus every Lag control, require higher cumulative reward at each of the five games, more final deliveries and lower final drift.

## Development outcomes

| Policy | E1 reward | E1 deliveries | E1 drift | E1–5 total | E5 deliveries | E5 drift |
|---|---:|---:|---:|---:|---:|---:|
| BASC-v2 | 131.053333 | 5.656667 | 0.576667 | 651.350000 | 5.636667 | 0.493333 |
| No-Implicit | 132.040000 | 5.616667 | 0.625000 | 650.523333 | 5.360000 | 0.506667 |
| No-Barrier | 131.840000 | 5.806667 | 0.583333 | 656.783333 | 5.590000 | 0.511667 |
| FCP | 103.050000 | 4.613333 | 0.726667 | 534.626667 | 4.773333 | 0.605000 |
| MEP | 115.320000 | 4.970000 | 0.556667 | 573.803333 | 4.823333 | 0.580000 |
| COLE | 115.803333 | 4.776667 | 0.463333 | 567.090000 | 4.690000 | 0.773333 |
| LOLA-DiCE | 135.546667 | 5.763333 | 0.493333 | 655.490000 | 5.683333 | 0.445000 |
| FCP-Lag | 97.706667 | 4.313333 | 0.781667 | 494.123333 | 4.210000 | 0.843333 |
| MEP-Lag | 106.623333 | 4.426667 | 0.648333 | 535.136667 | 4.256667 | 0.680000 |
| COLE-Lag | 119.466667 | 4.850000 | 0.601667 | 571.066667 | 4.670000 | 0.633333 |
| LOLA-DiCE-Lag | 130.500000 | 5.640000 | 0.591667 | 647.236667 | 5.676667 | 0.621667 |

## Failed checks

- mechanism/No-Implicit/reward
- mechanism/LOLA-DiCE/reward
- full vs No-Implicit/reward
- primary drift budget
- frontier/COLE-Lag
- frontier/LOLA-DiCE-Lag
- persistent/LOLA-DiCE-Lag/cumulative_2
- persistent/LOLA-DiCE-Lag/cumulative_3
- persistent/LOLA-DiCE-Lag/final_ep_soups
