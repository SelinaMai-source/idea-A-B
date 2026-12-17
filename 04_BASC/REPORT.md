# BASC-v2 · Overcooked-AI

**Development only · test locked.** The development screen failed. No test trajectories were collected. All estimates and plots below describe development.

**Cooking skill.** BASC-v2 averaged 5.66 deliveries in game 1 across all layouts. Its lowest mean was 0.93 on forced coordination.

**Implicit lookahead.** No-Barrier exceeded 3 of 4 unconstrained baselines on both initial endpoints. It recorded 131.84 reward and 5.807 deliveries, versus 132.04 and 5.617 for No-Implicit.

**Drift constraint.** At budget 0.35, BASC-v2 scored 131.05 with drift 0.577 versus 0.583 for No-Barrier. It exceeded the budget by 0.227. No Lag control was feasible. BASC-v2 covered 2 of 4 control frontiers under the screening rule. At budget 0.2, COLE-Lag scored 114.04 with drift 0.572. No measured BASC-v2 point matched that return at equal or lower drift.

**Persistent adaptation.** Five-game return was 651.35 for BASC-v2 and 656.78 without the barrier. Final deliveries were 5.637 and 5.590, with drift 0.493 and 0.512, respectively.

Selected paired differences at budget 0.35. A feasible Lag comparator is included only when one exists. The screening rules use means and do not establish statistical significance.

| Paired contrast | Outcome | Δ | 95% CI | Holm p |
|---|---|---:|---:|---:|
| No-Barrier − No-Implicit | reward | -0.20 | [-6.59, 6.19] | 1 |
| BASC-v2 − No-Implicit | reward | -0.99 | [-4.47, 2.50] | 1 |
| BASC-v2 − No-Barrier | drift | -0.01 | [-0.43, 0.41] | 1 |
| BASC-v2 − LOLA-DiCE-Lag | reward | 0.55 | [-19.11, 20.22] | 1 |
| BASC-v2 − No-Barrier | long horizon reward | -5.43 | [-17.10, 6.23] | 1 |

## Calibration and development checks

The [protocol](PROTOCOL_followup.md) was fixed before the sweep. The two-dimensional quadratic matched the analytic derivative and central differences. The eight-term estimate was (−2.99219, −0.41602) for an exact (−3, −0.41667). The example checks the sign convention. It cannot predict a game ranking.

Replaying all 25 archived full-policy training jobs reproduced their traces and final actor tensors. Of 1,800 paired gradients at PPO epoch zero, 1,721 had a nonzero denominator above 1e−10. Both norms were near zero on the other 79. The median raw HVP/LOLA norm ratio was 9.0905 (quartiles 7.029 and 11.051). Median cosine was 0.9983. These [measurements](results/v2/gradient_probe.json) quantify scale and alignment. They do not estimate variance inflation or prove causality.

Minimum positive drift-budget excess was the first selection criterion. Ties favored higher cumulative reward, higher game 1 reward, then smaller α and μ. Selected α = 0.01, μ = 0.50. The effective multiplier before norm clipping was 0.055003. Each arm uses all seeds and conditions. The selected arm appears once as BASC-v2 in the exported training and evaluation records.

| α | μ | E1 sparse reward | E1 drift | E1 soups | Five-game return | Meets 0.35 | Selected |
|---:|---:|---:|---:|---:|---:|---|---|
| 0.01 | 0.25 | 136.427 | 0.6083 | 5.680 | 655.123 | no |  |
| 0.01 | 0.50 | 131.053 | 0.5767 | 5.657 | 651.350 | no | yes |
| 0.02 | 0.25 | 134.170 | 0.6483 | 5.763 | 664.377 | no |  |
| 0.02 | 0.50 | 130.620 | 0.7350 | 5.640 | 645.913 | no |  |
| 0.04 | 0.25 | 132.323 | 0.6850 | 5.840 | 647.043 | no |  |
| 0.04 | 0.50 | 126.177 | 0.5800 | 5.627 | 628.297 | no |  |

### Isolated changes on development

Each row restores one previous behavior, holding the other changes and selected hyperparameters fixed. OldCost restores signed half-game work. Anchor uses the original BC model. RawHVP removes external scaling and response clipping. InstantDual removes EMA smoothing. All use the same 0.35 budget. Differences are full minus control on five paired seeds. The [ablation file](results/ablations_v2.json) includes all 28 exploratory tests with their own Holm family.

| Variant | E1 reward | E1 drift | E1 soups | E1–5 return | Δ return [95% CI] | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| BASC-v2 | 131.05 | 0.5767 | 5.657 | 651.35 | — | — |
| OldCost | 129.21 | 0.5850 | 5.770 | 641.34 | 10.01 [-23.84, 43.86] | 1 |
| Anchor | 130.42 | 0.5267 | 5.750 | 641.04 | 10.31 [-15.16, 35.79] | 1 |
| RawHVP | 135.60 | 0.5917 | 5.740 | 666.12 | -14.77 [-27.03, -2.52] | 0.8028 |
| InstantDual | 126.77 | 0.6350 | 5.623 | 626.21 | 25.14 [-34.38, 84.65] | 1 |

### Training diagnostics at the primary budget

Violation is the share of rollouts with drift above the budget. Positive and saturated rates use the multiplier entering the rollout. Work is the mean sum of cumulative excess robot work divided at each step by elapsed time. Drift uses different units. The dual responds to drift and the actor is penalized for work imbalance. There is no guarantee the surrogate enforces the desired constraint.

| Variant | Mean drift | Mean work cost | Violation | λ positive | λ at cap | Mean λ |
|---|---:|---:|---:|---:|---:|---:|
| BASC-v2 | 0.574 | 10.766 | 60.0% | 82.7% | 16.9% | 0.1976 |
| FCP-Lag | 0.664 | 3.082 | 54.0% | 62.3% | 21.1% | 0.1848 |
| MEP-Lag | 0.667 | 2.963 | 56.1% | 64.8% | 23.8% | 0.1920 |
| COLE-Lag | 0.618 | 3.533 | 55.9% | 60.1% | 21.8% | 0.1652 |
| LOLA-DiCE-Lag | 0.623 | 10.789 | 60.4% | 85.3% | 15.7% | 0.2179 |
| No-Implicit | 0.581 | 10.627 | 60.2% | 85.5% | 15.2% | 0.2009 |
| OldCost | 0.532 | 10.928 | 57.9% | 80.9% | 12.4% | 0.1849 |
| InstantDual | 0.530 | 10.820 | 58.4% | 89.0% | 8.8% | 0.2061 |

Response norms are means before scaling and after clipping. The gradient ratio compares the correction with the PPO actor gradient. Cosines compare the correction with PPO and with the end-of-episode approximation. Ratios and cosines below are medians on nonzero corrections. Response clipping and total actor clipping are separate operations. The Anchor row uses the same initial partner for both calculations.

| Variant | Raw norm | Applied norm | Response clipped | Actor clipped | Gradient ratio | Cosine vs PPO | Cosine vs final |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASC-v2 | 0.01631 | 0.00090 | 0.0% | 9.9% | 0.0022 | 0.2597 | 0.9972 |
| No-Barrier | 0.01679 | 0.00092 | 0.0% | 10.0% | 0.0024 | 0.2625 | 0.9972 |
| LOLA-DiCE | 0.09943 | 0.00199 | 0.0% | 11.5% | 0.0048 | 0.2530 | 0.9966 |
| LOLA-DiCE-Lag | 0.09791 | 0.00196 | 0.0% | 10.0% | 0.0043 | 0.2451 | 0.9974 |
| OldCost | 0.01688 | 0.00093 | 0.0% | 10.5% | 0.0025 | 0.2404 | 0.9974 |
| Anchor | 0.01713 | 0.00094 | 0.0% | 9.6% | 0.0024 | 0.2537 | 1.0000 |
| RawHVP | 0.01634 | 0.01634 | 0.0% | 9.9% | 0.0410 | 0.2703 | 0.9974 |
| InstantDual | 0.01621 | 0.00089 | 0.0% | 7.5% | 0.0023 | 0.2689 | 0.9975 |

### Partner drift across consecutive games on development

| Partner | Method | Game 1 | Game 2 | Game 3 | Game 4 | Game 5 |
|---|---|---:|---:|---:|---:|---:|
| pg | BASC-v2 | 0.605 | 0.685 | 0.760 | 0.720 | 0.490 |
| pg | No-Barrier | 0.505 | 0.435 | 0.655 | 0.565 | 0.385 |
| pg | LOLA-DiCE-Lag | 0.375 | 0.485 | 0.670 | 0.730 | 0.725 |
| dqn | BASC-v2 | 0.705 | 0.685 | 0.495 | 0.560 | 0.475 |
| dqn | No-Barrier | 0.725 | 0.660 | 0.365 | 0.485 | 0.565 |
| dqn | LOLA-DiCE-Lag | 0.855 | 0.660 | 0.320 | 0.625 | 0.400 |
| slack | BASC-v2 | 0.420 | 0.495 | 0.425 | 0.785 | 0.515 |
| slack | No-Barrier | 0.520 | 0.370 | 0.425 | 0.275 | 0.585 |
| slack | LOLA-DiCE-Lag | 0.545 | 0.320 | 0.415 | 0.720 | 0.740 |

### Historical context

Previously published development means are from [f218930](results/archive_f218930/REPORT.md). The primary budget changed from 1.00 to 0.35 and response estimation changed. Only the contemporary comparisons enter the decision. The table is descriptive.

| Method | E1 reward · old → new | E1 drift · old → new | E1 soups · old → new | Total reward · old → new |
|---|---:|---:|---:|---:|
| BASC-v2 | 127.400 → 131.053 | 0.567 → 0.577 | 5.510 → 5.657 | 618.957 → 651.350 |
| No-Implicit | 135.353 → 132.040 | 0.582 → 0.625 | 5.760 → 5.617 | 662.023 → 650.523 |
| No-Barrier | 129.120 → 131.840 | 0.522 → 0.583 | 5.717 → 5.807 | 632.040 → 656.783 |
| LOLA-DiCE | 127.540 → 135.547 | 0.495 → 0.493 | 5.553 → 5.763 | 637.330 → 655.490 |
| LOLA-DiCE-Lag | 138.817 → 130.500 | 0.600 → 0.592 | 5.727 → 5.640 | 671.973 → 647.237 |

## Protocol and provenance

We used [official overcooked-ai 2.0.0](https://github.com/HumanCompatibleAI/overcooked_ai/tree/739950a079cdaed5a44fcc662efc40244c205d06) with six primitive actions and 400 steps per episode. The training partition of the 2019 human logs supplies four layouts (random0 maps to forced coordination). Counter circuit uses 2020. Each partner starts from an 18-epoch inverse-square-root class-frequency weighted behavior clone. The partner learns every 40 steps using policy gradients, online one-step Q learning or a private effort cost after robot takeover (slack), at response rates 0.2 and 0.8.

All leaders use a 128 → 64 → 6 MLP with object, occupancy and shortest-path features. For each layout we collected 32 training-only episodes with a noisy scripted teacher in the official simulator. The shared initialization fits its action labels from both seats for 10 epochs. Deployment samples the learned policy. The teacher supplies no actions at deployment. There are 72 development or 144 planned test leader rollouts per policy, seed, budget and layout, up from 24 or 60. Each rollout gets three PPO epochs (Adam actor 0.00015, critic 0.001, clip 0.2, entropy 0.01, discount 0.99, GAE 0.95).

Training adds w times the sum of official `shaped_r_by_agent` to team sparse reward, with **w = max(0, 1 − t / [0.65 (T − 1)])** for zero-based rollout t. Learning uses reward divided by 20. Deployment has w = 0 throughout. Scores are unscaled official sparse returns. Soup counts include every recorded delivery, even if the recipe earns zero reward. Drift is the partner's first-half minus second-half pot additions and plate pickups per 100 steps. Negative drift means increasing activity.

BASC-v2 uses 20-step DiCE windows and eight Neumann terms on the partner output-layer KL curvature. Each human update saves the logits and hidden activations used for its 40 actions. A shared additive output-layer perturbation uses these historical activations and the actual adapted partner. This avoids assigning all 400 actions to the initial or terminal policy. We also compute a diagnostic terminal-policy gradient. The correction is the negative contraction of the follower loss gradient with the detached scaled inverse applied to the leader loss gradient. The multiplier on the inverse is α divided by (0.02 × the calibration median). The joint response norm is limited to 1. LOLA uses the same window data and one 0.02 first-order step. Both corrections enter PPO epoch zero only. The follower surrogate uses shared training reward divided by 20 without a robot penalty. It does not differentiate the actual PG, TD or private slack updates.

The robot pays λ times max(0, cumulative robot work − cumulative partner work) divided by elapsed steps. The drift EMA starts at the budget and retains 0.8 of its old value. A dual starting at zero updates after every rollout by projecting λ + 0.025 × (EMA − budget) into [0, 0.5]. All Lag controls and No-Implicit use the same schedule. No-Barrier keeps only implicit lookahead. The primary budget is 0.35, with additional budgets 0.20 and 0.50. Unconstrained rows use the primary label only for pairing. The slack agent compares contributions inside each 40-step window. The work penalty instead tracks the whole game.

Inertia is retired. In the archived eac9987 development series the full model's drift versus No-Inertia was 1.0650 vs 1.0833 in revision 0, 1.0517 vs 0.9717 in revision 1, and 1.0317 vs 0.9650 in revision 2. Its early advantage did not persist. The present two-component model omits Inertia in every run. [Archived development decisions](results/archive_eac9987/optimization_log_v2.md).

We cross five layouts, three partner rules and two speeds. The frozen robot plays five consecutive games in one seat. The partner retains learned parameters across games. Only the environment and within-game histories reset. There is one chain per seat in development and two per seat in the test design. Episode 1 measures initial performance. The sum covers all five episodes. Episode 5 measures the final outcome.

## Development decision

The [screening rules and training record](results/optimization_log_v2.md) compare unconstrained policies, feasibility, the measured frontier and sustained adaptation separately. No joint single-game win over the unconstrained optimum is required.

Failed development checks

- `mechanism/No-Implicit/reward`
- `mechanism/LOLA-DiCE/reward`
- `full vs No-Implicit/reward`
- `primary drift budget`
- `frontier/COLE-Lag`
- `frontier/LOLA-DiCE-Lag`
- `persistent/LOLA-DiCE-Lag/cumulative_2`
- `persistent/LOLA-DiCE-Lag/cumulative_3`
- `persistent/LOLA-DiCE-Lag/final_ep_soups`

## Development · five training seeds

Mean ± sample standard deviation across training seeds. Lower drift is preferable.

| Policy | E1 sparse reward | E1 soups | E1 drift | Total reward | E5 reward | E5 soups | E5 drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASC-v2 | 131.053 ± 7.971 | 5.657 ± 0.284 | 0.577 ± 0.092 | 651.350 ± 35.978 | 129.733 ± 6.825 | 5.637 ± 0.219 | 0.493 ± 0.102 |
| No-Implicit | 132.040 ± 6.762 | 5.617 ± 0.152 | 0.625 ± 0.144 | 650.523 ± 39.941 | 124.990 ± 9.081 | 5.360 ± 0.115 | 0.507 ± 0.177 |
| No-Barrier | 131.840 ± 9.803 | 5.807 ± 0.367 | 0.583 ± 0.254 | 656.783 ± 33.577 | 131.257 ± 7.940 | 5.590 ± 0.201 | 0.512 ± 0.131 |
| FCP | 103.050 ± 6.850 | 4.613 ± 0.547 | 0.727 ± 0.213 | 534.627 ± 56.897 | 108.850 ± 13.682 | 4.773 ± 0.647 | 0.605 ± 0.215 |
| MEP | 115.320 ± 10.154 | 4.970 ± 0.326 | 0.557 ± 0.164 | 573.803 ± 46.416 | 115.397 ± 14.486 | 4.823 ± 0.429 | 0.580 ± 0.248 |
| COLE | 115.803 ± 5.653 | 4.777 ± 0.251 | 0.463 ± 0.151 | 567.090 ± 16.712 | 111.553 ± 9.768 | 4.690 ± 0.365 | 0.773 ± 0.133 |
| LOLA-DiCE | 135.547 ± 15.213 | 5.763 ± 0.294 | 0.493 ± 0.220 | 655.490 ± 43.151 | 129.900 ± 6.200 | 5.683 ± 0.332 | 0.445 ± 0.219 |
| FCP-Lag | 97.707 ± 10.188 | 4.313 ± 0.355 | 0.782 ± 0.167 | 494.123 ± 41.330 | 101.283 ± 6.012 | 4.210 ± 0.277 | 0.843 ± 0.157 |
| MEP-Lag | 106.623 ± 11.654 | 4.427 ± 0.449 | 0.648 ± 0.256 | 535.137 ± 61.957 | 107.043 ± 17.295 | 4.257 ± 0.617 | 0.680 ± 0.274 |
| COLE-Lag | 119.467 ± 9.143 | 4.850 ± 0.324 | 0.602 ± 0.226 | 571.067 ± 38.721 | 112.050 ± 11.026 | 4.670 ± 0.439 | 0.633 ± 0.207 |
| LOLA-DiCE-Lag | 130.500 ± 15.100 | 5.640 ± 0.333 | 0.592 ± 0.265 | 647.237 ± 31.924 | 127.283 ± 10.228 | 5.677 ± 0.203 | 0.622 ± 0.368 |

### Initial deliveries by layout

| Layout | BASC-v2 | No-Implicit | No-Barrier |
|---|---:|---:|---:|
| cramped_room | 6.983 | 6.567 | 7.067 |
| asymmetric_advantages | 10.450 | 9.983 | 10.417 |
| coordination_ring | 5.317 | 5.433 | 5.550 |
| counter_circuit | 4.600 | 4.833 | 4.650 |
| forced_coordination | 0.933 | 1.267 | 1.350 |

### Observed budget sweep

| Policy | Budget | E1 drift | E1 reward | Feasible |
|---|---:|---:|---:|---|
| BASC-v2 | 0.2 | 0.5983 | 131.7833 | no |
| BASC-v2 | 0.35 | 0.5767 | 131.0533 | no |
| BASC-v2 | 0.5 | 0.6100 | 133.9400 | no |
| FCP-Lag | 0.2 | 0.7333 | 104.5067 | no |
| FCP-Lag | 0.35 | 0.7817 | 97.7067 | no |
| FCP-Lag | 0.5 | 0.8133 | 107.0167 | no |
| MEP-Lag | 0.2 | 0.6467 | 104.1500 | no |
| MEP-Lag | 0.35 | 0.6483 | 106.6233 | no |
| MEP-Lag | 0.5 | 0.7150 | 106.2167 | no |
| COLE-Lag | 0.2 | 0.5717 | 114.0367 | no |
| COLE-Lag | 0.35 | 0.6017 | 119.4667 | no |
| COLE-Lag | 0.5 | 0.5533 | 115.7933 | no |
| LOLA-DiCE-Lag | 0.2 | 0.6333 | 131.8967 | no |
| LOLA-DiCE-Lag | 0.35 | 0.5917 | 130.5000 | no |
| LOLA-DiCE-Lag | 0.5 | 0.5450 | 133.1500 | no |

### Development paired estimates

Each difference is left minus right on seeds 42, 123, 2026, 777 and 999. Intervals are marginal 95% paired Student t intervals (4 df). The Holm adjustment covers 161 two-sided tests across all seven endpoints and contrasts within this split. Exact sign flips enumerate all 32 assignments and are adjusted separately. Their minimum raw two-sided p is 0.0625 for nonzero differences. Identical differences receive t-test p = 1 by convention. Development inference is exploratory. [Full precision, individual differences and both p-value families](results/metrics_v2.json).

<details>
<summary>All paired differences, intervals and adjusted p-values</summary>

| Left | Right | Budget | Endpoint | Δ | 95% CI | p | Holm p | Exact Holm p |
|---|---|---:|---|---:|---:|---:|---:|---:|
| BASC-v2 | No-Implicit | 0.35 | reward | -0.9867 | [-4.4690, 2.4957] | 0.4755 | 1 | 1 |
| BASC-v2 | No-Implicit | 0.35 | soups | 0.0400 | [-0.3646, 0.4446] | 0.7973 | 1 | 1 |
| BASC-v2 | No-Implicit | 0.35 | drift | -0.0483 | [-0.3149, 0.2182] | 0.6411 | 1 | 1 |
| BASC-v2 | No-Implicit | 0.35 | long_horizon_reward | 0.8267 | [-42.2512, 43.9045] | 0.9601 | 1 | 1 |
| BASC-v2 | No-Implicit | 0.35 | final_ep_reward | 4.7433 | [-6.9331, 16.4198] | 0.3224 | 1 | 1 |
| BASC-v2 | No-Implicit | 0.35 | final_ep_soups | 0.2767 | [-0.0575, 0.6109] | 0.08308 | 1 | 1 |
| BASC-v2 | No-Implicit | 0.35 | final_ep_drift | -0.0133 | [-0.3304, 0.3037] | 0.9127 | 1 | 1 |
| BASC-v2 | No-Barrier | 0.35 | reward | -0.7867 | [-6.3004, 4.7270] | 0.7122 | 1 | 1 |
| BASC-v2 | No-Barrier | 0.35 | soups | -0.1500 | [-0.6512, 0.3512] | 0.4527 | 1 | 1 |
| BASC-v2 | No-Barrier | 0.35 | drift | -0.0067 | [-0.4276, 0.4142] | 0.967 | 1 | 1 |
| BASC-v2 | No-Barrier | 0.35 | long_horizon_reward | -5.4333 | [-17.0986, 6.2320] | 0.2656 | 1 | 1 |
| BASC-v2 | No-Barrier | 0.35 | final_ep_reward | -1.5233 | [-13.2738, 10.2271] | 0.7371 | 1 | 1 |
| BASC-v2 | No-Barrier | 0.35 | final_ep_soups | 0.0467 | [-0.2757, 0.3691] | 0.7083 | 1 | 1 |
| BASC-v2 | No-Barrier | 0.35 | final_ep_drift | -0.0183 | [-0.2482, 0.2116] | 0.8356 | 1 | 1 |
| BASC-v2 | FCP | 0.35 | reward | 28.0033 | [19.9748, 36.0318] | 0.0006363 | 0.1018 | 1 |
| BASC-v2 | FCP | 0.35 | soups | 1.0433 | [0.1502, 1.9365] | 0.03158 | 1 | 1 |
| BASC-v2 | FCP | 0.35 | drift | -0.1500 | [-0.3728, 0.0728] | 0.1349 | 1 | 1 |
| BASC-v2 | FCP | 0.35 | long_horizon_reward | 116.7233 | [67.2631, 166.1836] | 0.002805 | 0.4236 | 1 |
| BASC-v2 | FCP | 0.35 | final_ep_reward | 20.8833 | [8.5222, 33.2444] | 0.009373 | 1 | 1 |
| BASC-v2 | FCP | 0.35 | final_ep_soups | 0.8633 | [-0.1481, 1.8748] | 0.07683 | 1 | 1 |
| BASC-v2 | FCP | 0.35 | final_ep_drift | -0.1117 | [-0.4583, 0.2350] | 0.4217 | 1 | 1 |
| BASC-v2 | MEP | 0.35 | reward | 15.7333 | [3.8377, 27.6290] | 0.02135 | 1 | 1 |
| BASC-v2 | MEP | 0.35 | soups | 0.6867 | [0.1833, 1.1901] | 0.01931 | 1 | 1 |
| BASC-v2 | MEP | 0.35 | drift | 0.0200 | [-0.2786, 0.3186] | 0.8615 | 1 | 1 |
| BASC-v2 | MEP | 0.35 | long_horizon_reward | 77.5467 | [47.4762, 107.6172] | 0.002014 | 0.3122 | 1 |
| BASC-v2 | MEP | 0.35 | final_ep_reward | 14.3367 | [0.1614, 28.5120] | 0.04841 | 1 | 1 |
| BASC-v2 | MEP | 0.35 | final_ep_soups | 0.8133 | [0.1196, 1.5070] | 0.03122 | 1 | 1 |
| BASC-v2 | MEP | 0.35 | final_ep_drift | -0.0867 | [-0.3894, 0.2160] | 0.4712 | 1 | 1 |
| BASC-v2 | COLE | 0.35 | reward | 15.2500 | [8.3882, 22.1118] | 0.003503 | 0.5079 | 1 |
| BASC-v2 | COLE | 0.35 | soups | 0.8800 | [0.3726, 1.3874] | 0.008553 | 1 | 1 |
| BASC-v2 | COLE | 0.35 | drift | 0.1133 | [-0.1239, 0.3506] | 0.2554 | 1 | 1 |
| BASC-v2 | COLE | 0.35 | long_horizon_reward | 84.2600 | [41.9112, 126.6088] | 0.005244 | 0.7499 | 1 |
| BASC-v2 | COLE | 0.35 | final_ep_reward | 18.1800 | [7.2957, 29.0643] | 0.009752 | 1 | 1 |
| BASC-v2 | COLE | 0.35 | final_ep_soups | 0.9467 | [0.3515, 1.5419] | 0.01155 | 1 | 1 |
| BASC-v2 | COLE | 0.35 | final_ep_drift | -0.2800 | [-0.5410, -0.0190] | 0.0408 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 0.35 | reward | -4.4933 | [-19.2767, 10.2900] | 0.4462 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 0.35 | soups | -0.1067 | [-0.4255, 0.2121] | 0.4055 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 0.35 | drift | 0.0833 | [-0.2343, 0.4010] | 0.5067 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 0.35 | long_horizon_reward | -4.1400 | [-59.5775, 51.2975] | 0.8459 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 0.35 | final_ep_reward | -0.1667 | [-11.7678, 11.4345] | 0.9701 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 0.35 | final_ep_soups | -0.0467 | [-0.4547, 0.3613] | 0.7667 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 0.35 | final_ep_drift | 0.0483 | [-0.2367, 0.3333] | 0.6623 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.35 | reward | 33.3467 | [18.6238, 48.0695] | 0.003266 | 0.4802 | 1 |
| BASC-v2 | FCP-Lag | 0.35 | soups | 1.3433 | [0.7625, 1.9242] | 0.003024 | 0.4536 | 1 |
| BASC-v2 | FCP-Lag | 0.35 | drift | -0.2050 | [-0.4097, -0.0003] | 0.04978 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.35 | long_horizon_reward | 157.2267 | [77.0720, 237.3813] | 0.005521 | 0.7839 | 1 |
| BASC-v2 | FCP-Lag | 0.35 | final_ep_reward | 28.4500 | [15.9900, 40.9100] | 0.003171 | 0.4692 | 1 |
| BASC-v2 | FCP-Lag | 0.35 | final_ep_soups | 1.4267 | [1.1258, 1.7275] | 0.0001921 | 0.03093 | 1 |
| BASC-v2 | FCP-Lag | 0.35 | final_ep_drift | -0.3500 | [-0.6102, -0.0898] | 0.02022 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.35 | reward | 24.4300 | [5.1808, 43.6792] | 0.02437 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.35 | soups | 1.2300 | [0.4683, 1.9917] | 0.01096 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.35 | drift | -0.0717 | [-0.4471, 0.3037] | 0.6241 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.35 | long_horizon_reward | 116.2133 | [30.2022, 202.2245] | 0.01992 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.35 | final_ep_reward | 22.6900 | [1.9462, 43.4338] | 0.03852 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.35 | final_ep_soups | 1.3800 | [0.7557, 2.0043] | 0.003574 | 0.5146 | 1 |
| BASC-v2 | MEP-Lag | 0.35 | final_ep_drift | -0.1867 | [-0.5748, 0.2015] | 0.2527 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.35 | reward | 11.5867 | [2.0342, 21.1391] | 0.0281 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.35 | soups | 0.8067 | [0.3875, 1.2258] | 0.005914 | 0.8279 | 1 |
| BASC-v2 | COLE-Lag | 0.35 | drift | -0.0250 | [-0.3672, 0.3172] | 0.8492 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.35 | long_horizon_reward | 80.2833 | [21.2066, 139.3601] | 0.01955 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.35 | final_ep_reward | 17.6833 | [1.2574, 34.1093] | 0.04038 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.35 | final_ep_soups | 0.9667 | [0.6201, 1.3133] | 0.001498 | 0.2337 | 1 |
| BASC-v2 | COLE-Lag | 0.35 | final_ep_drift | -0.1400 | [-0.4555, 0.1755] | 0.2854 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.35 | reward | 0.5533 | [-19.1144, 20.2210] | 0.9415 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.35 | soups | 0.0167 | [-0.3773, 0.4107] | 0.9122 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.35 | drift | -0.0150 | [-0.4308, 0.4008] | 0.925 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.35 | long_horizon_reward | 4.1133 | [-20.6751, 28.9018] | 0.6689 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.35 | final_ep_reward | 2.4500 | [-4.5896, 9.4896] | 0.3886 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.35 | final_ep_soups | -0.0400 | [-0.4850, 0.4050] | 0.8152 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.35 | final_ep_drift | -0.1283 | [-0.6288, 0.3721] | 0.5158 | 1 | 1 |
| No-Barrier | No-Implicit | 0.35 | reward | -0.2000 | [-6.5911, 6.1911] | 0.9349 | 1 | 1 |
| No-Barrier | No-Implicit | 0.35 | soups | 0.1900 | [-0.2528, 0.6328] | 0.2994 | 1 | 1 |
| No-Barrier | No-Implicit | 0.35 | drift | -0.0417 | [-0.2807, 0.1973] | 0.6537 | 1 | 1 |
| No-Barrier | No-Implicit | 0.35 | long_horizon_reward | 6.2600 | [-37.6894, 50.2094] | 0.7127 | 1 | 1 |
| No-Barrier | No-Implicit | 0.35 | final_ep_reward | 6.2667 | [0.4377, 12.0956] | 0.04054 | 1 | 1 |
| No-Barrier | No-Implicit | 0.35 | final_ep_soups | 0.2300 | [0.0674, 0.3926] | 0.01713 | 1 | 1 |
| No-Barrier | No-Implicit | 0.35 | final_ep_drift | 0.0050 | [-0.1648, 0.1748] | 0.9388 | 1 | 1 |
| No-Barrier | FCP | 0.35 | reward | 28.7900 | [19.5053, 38.0747] | 0.001 | 0.1591 | 1 |
| No-Barrier | FCP | 0.35 | soups | 1.1933 | [0.3433, 2.0434] | 0.01758 | 1 | 1 |
| No-Barrier | FCP | 0.35 | drift | -0.1433 | [-0.6692, 0.3826] | 0.4913 | 1 | 1 |
| No-Barrier | FCP | 0.35 | long_horizon_reward | 122.1567 | [80.5801, 163.7332] | 0.001229 | 0.193 | 1 |
| No-Barrier | FCP | 0.35 | final_ep_reward | 22.4067 | [6.8467, 37.9667] | 0.01616 | 1 | 1 |
| No-Barrier | FCP | 0.35 | final_ep_soups | 0.8167 | [0.0035, 1.6298] | 0.04939 | 1 | 1 |
| No-Barrier | FCP | 0.35 | final_ep_drift | -0.0933 | [-0.4795, 0.2929] | 0.539 | 1 | 1 |
| No-Barrier | MEP | 0.35 | reward | 16.5200 | [8.0932, 24.9468] | 0.005532 | 0.7839 | 1 |
| No-Barrier | MEP | 0.35 | soups | 0.8367 | [0.3860, 1.2873] | 0.006722 | 0.9277 | 1 |
| No-Barrier | MEP | 0.35 | drift | 0.0267 | [-0.2536, 0.3069] | 0.8047 | 1 | 1 |
| No-Barrier | MEP | 0.35 | long_horizon_reward | 82.9800 | [47.0430, 118.9170] | 0.003042 | 0.4536 | 1 |
| No-Barrier | MEP | 0.35 | final_ep_reward | 15.8600 | [4.5088, 27.2112] | 0.01785 | 1 | 1 |
| No-Barrier | MEP | 0.35 | final_ep_soups | 0.7667 | [0.3625, 1.1709] | 0.006228 | 0.8657 | 1 |
| No-Barrier | MEP | 0.35 | final_ep_drift | -0.0683 | [-0.4070, 0.2703] | 0.6052 | 1 | 1 |
| No-Barrier | COLE | 0.35 | reward | 16.0367 | [4.3308, 27.7425] | 0.01904 | 1 | 1 |
| No-Barrier | COLE | 0.35 | soups | 1.0300 | [0.3768, 1.6832] | 0.01189 | 1 | 1 |
| No-Barrier | COLE | 0.35 | drift | 0.1200 | [-0.2553, 0.4953] | 0.4248 | 1 | 1 |
| No-Barrier | COLE | 0.35 | long_horizon_reward | 89.6933 | [53.8912, 125.4954] | 0.002245 | 0.3412 | 1 |
| No-Barrier | COLE | 0.35 | final_ep_reward | 19.7033 | [-0.7244, 40.1310] | 0.05534 | 1 | 1 |
| No-Barrier | COLE | 0.35 | final_ep_soups | 0.9000 | [0.3289, 1.4711] | 0.01192 | 1 | 1 |
| No-Barrier | COLE | 0.35 | final_ep_drift | -0.2617 | [-0.4242, -0.0991] | 0.01108 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 0.35 | reward | -3.7067 | [-18.9151, 11.5018] | 0.5357 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 0.35 | soups | 0.0433 | [-0.2638, 0.3505] | 0.7153 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 0.35 | drift | 0.0900 | [-0.3378, 0.5178] | 0.5905 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 0.35 | long_horizon_reward | 1.2933 | [-50.8065, 53.3931] | 0.9484 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 0.35 | final_ep_reward | 1.3567 | [-3.9023, 6.6156] | 0.5134 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 0.35 | final_ep_soups | -0.0933 | [-0.3669, 0.1803] | 0.3972 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 0.35 | final_ep_drift | 0.0667 | [-0.1896, 0.3230] | 0.5101 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.2 | reward | 27.2767 | [10.8801, 43.6732] | 0.00989 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.2 | soups | 0.8567 | [0.1521, 1.5613] | 0.0279 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.2 | drift | -0.1350 | [-0.5900, 0.3200] | 0.4564 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.2 | long_horizon_reward | 135.7733 | [75.0520, 196.4947] | 0.003425 | 0.5001 | 1 |
| BASC-v2 | FCP-Lag | 0.2 | final_ep_reward | 22.5867 | [10.2876, 34.8858] | 0.006988 | 0.9574 | 1 |
| BASC-v2 | FCP-Lag | 0.2 | final_ep_soups | 0.9533 | [0.1774, 1.7292] | 0.02699 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.2 | final_ep_drift | -0.0083 | [-0.3943, 0.3776] | 0.9551 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.2 | reward | 27.6333 | [9.9863, 45.2804] | 0.01218 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.2 | soups | 1.1067 | [0.4504, 1.7630] | 0.009436 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.2 | drift | -0.0483 | [-0.7190, 0.6223] | 0.8512 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.2 | long_horizon_reward | 129.0500 | [52.9627, 205.1373] | 0.009246 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.2 | final_ep_reward | 20.2367 | [4.3883, 36.0851] | 0.0239 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.2 | final_ep_soups | 0.8533 | [0.3816, 1.3251] | 0.007375 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.2 | final_ep_drift | -0.0183 | [-0.1694, 0.1327] | 0.7531 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.2 | reward | 17.7467 | [4.4832, 31.0101] | 0.02057 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.2 | soups | 0.9000 | [0.3999, 1.4001] | 0.007509 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.2 | drift | 0.0267 | [-0.3302, 0.3836] | 0.8458 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.2 | long_horizon_reward | 98.2667 | [60.0794, 136.4539] | 0.00203 | 0.3127 | 1 |
| BASC-v2 | COLE-Lag | 0.2 | final_ep_reward | 12.3933 | [1.9399, 22.8467] | 0.03017 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.2 | final_ep_soups | 0.7100 | [0.1023, 1.3177] | 0.03156 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.2 | final_ep_drift | -0.1150 | [-0.6463, 0.4163] | 0.5803 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.2 | reward | -0.1133 | [-11.8709, 11.6442] | 0.9799 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.2 | soups | 0.1067 | [-0.3211, 0.5344] | 0.5268 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.2 | drift | -0.0350 | [-0.5858, 0.5158] | 0.8685 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.2 | long_horizon_reward | 2.1367 | [-35.8787, 40.1520] | 0.8836 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.2 | final_ep_reward | 0.0033 | [-5.3691, 5.3757] | 0.9987 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.2 | final_ep_soups | -0.0133 | [-0.3494, 0.3227] | 0.9176 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.2 | final_ep_drift | 0.2383 | [-0.1552, 0.6319] | 0.168 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.5 | reward | 26.9233 | [-1.8853, 55.7319] | 0.06038 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.5 | soups | 1.0200 | [0.3142, 1.7258] | 0.01596 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.5 | drift | -0.2033 | [-0.4315, 0.0248] | 0.06864 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.5 | long_horizon_reward | 132.5800 | [33.3934, 231.7666] | 0.02063 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.5 | final_ep_reward | 25.2867 | [2.0984, 48.4749] | 0.03887 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.5 | final_ep_soups | 1.0400 | [0.1462, 1.9338] | 0.03195 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.5 | final_ep_drift | -0.2000 | [-0.6786, 0.2786] | 0.3104 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.5 | reward | 27.7233 | [6.6177, 48.8289] | 0.02183 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.5 | soups | 1.0767 | [0.3259, 1.8275] | 0.01638 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.5 | drift | -0.1050 | [-0.2258, 0.0158] | 0.07329 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.5 | long_horizon_reward | 132.2267 | [54.2204, 210.2329] | 0.009265 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.5 | final_ep_reward | 22.4100 | [6.7439, 38.0761] | 0.01652 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.5 | final_ep_soups | 1.0700 | [0.3727, 1.7673] | 0.01305 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.5 | final_ep_drift | -0.0417 | [-0.7030, 0.6197] | 0.8696 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.5 | reward | 18.1467 | [8.0331, 28.2603] | 0.007588 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.5 | soups | 0.5733 | [0.2395, 0.9072] | 0.008855 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.5 | drift | 0.0567 | [-0.1951, 0.3085] | 0.566 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.5 | long_horizon_reward | 86.2033 | [58.0783, 114.3284] | 0.001046 | 0.1653 | 1 |
| BASC-v2 | COLE-Lag | 0.5 | final_ep_reward | 17.6833 | [1.7246, 33.6420] | 0.03706 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.5 | final_ep_soups | 0.6433 | [0.3892, 0.8975] | 0.002159 | 0.3303 | 1 |
| BASC-v2 | COLE-Lag | 0.5 | final_ep_drift | -0.1633 | [-0.7918, 0.4652] | 0.5105 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.5 | reward | 0.7900 | [-10.0919, 11.6719] | 0.8501 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.5 | soups | -0.1467 | [-0.5094, 0.2160] | 0.3244 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.5 | drift | 0.0650 | [-0.1161, 0.2461] | 0.3753 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.5 | long_horizon_reward | 10.1700 | [-6.9641, 27.3041] | 0.1747 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.5 | final_ep_reward | 0.5400 | [-11.2245, 12.3045] | 0.9047 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.5 | final_ep_soups | 0.1900 | [0.0375, 0.3425] | 0.02583 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.5 | final_ep_drift | -0.2933 | [-0.6501, 0.0634] | 0.08451 | 1 | 1 |

</details>

## Development only · test locked · figures

![main](results/plot_main_v2.png)

![ablation](results/plot_ablation_v2.png)

![stress](results/plot_stress_v2.png)

![pareto](results/plot_pareto_v2.png)

![long horizon](results/plot_long_horizon_v2.png)

### Development calibration

![calibration](results/plot_calibration_v2.png)

## Limits

This study keeps the initialization, features and update budget of f218930. The older eac9987 design used fixed 0.25 shaping and fewer updates. The gain in cooking skill cannot be assigned to annealing alone. FCP, MEP, COLE and LOLA-DiCE are reduced local implementations. Leader updates are matched. Population methods also use three 12-game self-play runs per population and COLE has extra payoff games. These methods train against different partner distributions. Training compute is consequently unequal. Proxies cannot establish actual human welfare or exploitation, and fewer events can reflect task completion. Five episodes and three measured budgets give limited coverage. Frontier plots display observed means without extrapolating a continuous optimum. The held-out design changes rollout randomness and budget but shares layouts, initializations and human training data. Only five training seeds contribute paired differences. The development selection uses those same seeds and can overfit.

See [episode outcomes](results/episodes_v2.csv), [training traces](results/training_v2.csv), [stress cells and curves](results/stress_test_v2.json), [ablations](results/ablations_v2.json) and [run fingerprints](results/v2/series.json).
