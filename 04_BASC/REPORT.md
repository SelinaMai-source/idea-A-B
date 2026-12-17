# BASC-v2 · Overcooked-AI

**Development only · test locked.** The development screen failed. No test trajectories were collected. All estimates and plots below describe development.

**Cooking skill.** BASC-v2 averaged 5.51 deliveries in game 1 across all layouts. Its lowest mean was 1.22 on forced coordination.

**Implicit lookahead.** No-Barrier exceeded 4 of 4 unconstrained baselines on both initial endpoints. It recorded 129.12 reward and 5.717 deliveries, versus 135.35 and 5.760 for No-Implicit.

**Drift constraint.** At budget 1, BASC-v2 scored 127.40 with drift 0.567. The highest-return feasible Lag control was LOLA-DiCE-Lag with 138.82. BASC-v2 covered 2 of 4 control frontiers under the screening rule. At budget 0.0, MEP-Lag scored 115.56 with drift 0.538. No measured BASC-v2 point matched that return at equal or lower drift.

**Persistent adaptation.** Five-game return was 618.96 for BASC-v2 and 632.04 without the barrier. Final deliveries were 5.483 and 5.623, with drift 0.552 and 0.543, respectively.

Selected paired differences at budget 1. The Lag comparator has the highest observed feasible reward. The screening rules use means and do not establish statistical significance.

| Paired contrast | Outcome | Δ | 95% CI | Holm p |
|---|---|---:|---:|---:|
| No-Barrier − No-Implicit | reward | -6.23 | [-29.93, 17.46] | 1 |
| BASC-v2 − LOLA-DiCE-Lag | reward | -11.42 | [-25.55, 2.72] | 1 |
| BASC-v2 − No-Barrier | long horizon reward | -13.08 | [-74.40, 48.24] | 1 |

## Protocol and provenance

We used [official overcooked-ai 2.0.0](https://github.com/HumanCompatibleAI/overcooked_ai/tree/739950a079cdaed5a44fcc662efc40244c205d06) with six primitive actions and 400 steps per episode. The training partition of the 2019 human logs supplies four layouts (random0 maps to forced coordination). Counter circuit uses 2020. Each partner starts from an 18-epoch inverse-square-root class-frequency weighted behavior clone. The partner learns every 40 steps using policy gradients, online one-step Q learning or a private effort cost after robot takeover (slack), at response rates 0.2 and 0.8.

All leaders use a 128 → 64 → 6 MLP with object, occupancy and shortest-path features. For each layout we collected 32 training-only episodes with a noisy scripted teacher in the official simulator. The shared initialization fits its action labels from both seats for 10 epochs. Deployment samples the learned policy. The teacher supplies no actions at deployment. There are 72 development or 144 planned test leader rollouts per policy, seed, budget and layout, up from 24 or 60. Each rollout gets three PPO epochs (Adam actor 0.00015, critic 0.001, clip 0.2, entropy 0.01, discount 0.99, GAE 0.95).

Training adds α times the sum of official `shaped_r_by_agent` to team sparse reward, with **α = max(0, 1 − t / [0.65 (T − 1)])** for zero-based rollout t. Learning uses reward divided by 20. Deployment has α = 0 throughout. Scores are unscaled official sparse returns. Soup counts include every recorded delivery, even if the recipe earns zero reward. Drift is the partner's first-half minus second-half pot additions and plate pickups per 100 steps. Negative drift means increasing activity.

BASC-v2 uses a 20-step DiCE response estimate and eight Neumann products on the partner output-layer KL curvature with damping 0.5. The Barrier uses λ initially zero and updates it after each rollout by projecting λ + 0.025 × (drift − budget) into [0, 0.5]. No-Implicit keeps only this barrier. No-Barrier keeps only implicit lookahead. All Lag variants share this update. The primary budget is 1. Budgets 0 and 2 measure sensitivity. Unconstrained rows carry the primary run label for pairing.

Inertia is retired. In the archived eac9987 development series the full model's drift versus No-Inertia was 1.0650 vs 1.0833 in revision 0, 1.0517 vs 0.9717 in revision 1, and 1.0317 vs 0.9650 in revision 2. Its early advantage did not persist. The present two-component model omits Inertia in every run. [Archived development decisions](results/archive_eac9987/optimization_log_v2.md).

We cross five layouts, three partner rules and two speeds. The frozen robot plays five consecutive games in one seat. The partner retains learned parameters across games. Only the environment and within-game histories reset. There is one chain per seat in development and two per seat in the test design. Episode 1 measures initial performance. The sum covers all five episodes. Episode 5 measures the final outcome.

## Development decision

The [screening rules and training record](results/optimization_log_v2.md) compare unconstrained policies, feasibility, the measured frontier and sustained adaptation separately. No joint single-game win over the unconstrained optimum is required.

Failed development checks

- `mechanism/No-Implicit/reward`
- `mechanism/No-Implicit/soups`
- `frontier/MEP-Lag`
- `primary feasible reward/LOLA-DiCE-Lag`
- `frontier/LOLA-DiCE-Lag`
- `persistent/No-Barrier/long_horizon_reward`
- `persistent/No-Barrier/final_ep_soups`
- `persistent/No-Barrier/final_ep_drift`
- `persistent/FCP-Lag/final_ep_drift`
- `persistent/MEP-Lag/final_ep_drift`
- `persistent/LOLA-DiCE-Lag/long_horizon_reward`
- `persistent/LOLA-DiCE-Lag/final_ep_soups`

## Development · five training seeds

Mean ± sample standard deviation across training seeds. Lower drift is preferable.

| Policy | E1 sparse reward | E1 soups | E1 drift | Total reward | E5 reward | E5 soups | E5 drift |
|---|---:|---:|---:|---:|---:|---:|---:|
| BASC-v2 | 127.400 ± 10.659 | 5.510 ± 0.216 | 0.567 ± 0.106 | 618.957 ± 46.740 | 123.240 ± 12.641 | 5.483 ± 0.392 | 0.552 ± 0.117 |
| No-Implicit | 135.353 ± 10.482 | 5.760 ± 0.122 | 0.582 ± 0.162 | 662.023 ± 25.279 | 131.300 ± 3.587 | 5.523 ± 0.170 | 0.502 ± 0.155 |
| No-Barrier | 129.120 ± 11.384 | 5.717 ± 0.209 | 0.522 ± 0.265 | 632.040 ± 30.135 | 129.637 ± 7.857 | 5.623 ± 0.230 | 0.543 ± 0.154 |
| FCP | 103.050 ± 6.850 | 4.613 ± 0.547 | 0.727 ± 0.213 | 534.627 ± 56.897 | 108.850 ± 13.682 | 4.773 ± 0.647 | 0.605 ± 0.215 |
| MEP | 115.320 ± 10.154 | 4.970 ± 0.326 | 0.557 ± 0.164 | 573.803 ± 46.416 | 115.397 ± 14.486 | 4.823 ± 0.429 | 0.580 ± 0.248 |
| COLE | 115.803 ± 5.653 | 4.777 ± 0.251 | 0.463 ± 0.151 | 567.090 ± 16.712 | 111.553 ± 9.768 | 4.690 ± 0.365 | 0.773 ± 0.133 |
| LOLA-DiCE | 127.540 ± 7.793 | 5.553 ± 0.243 | 0.495 ± 0.161 | 637.330 ± 40.657 | 131.280 ± 12.459 | 5.603 ± 0.259 | 0.535 ± 0.167 |
| FCP-Lag | 98.140 ± 16.996 | 4.317 ± 0.362 | 0.780 ± 0.244 | 494.267 ± 59.477 | 100.110 ± 12.965 | 4.247 ± 0.393 | 0.492 ± 0.154 |
| MEP-Lag | 114.583 ± 7.151 | 4.910 ± 0.280 | 0.517 ± 0.187 | 583.363 ± 37.704 | 113.090 ± 14.516 | 4.783 ± 0.442 | 0.523 ± 0.199 |
| COLE-Lag | 120.423 ± 5.752 | 4.987 ± 0.095 | 0.645 ± 0.247 | 590.107 ± 28.495 | 116.857 ± 12.094 | 4.793 ± 0.249 | 0.683 ± 0.212 |
| LOLA-DiCE-Lag | 138.817 ± 8.113 | 5.727 ± 0.184 | 0.600 ± 0.226 | 671.973 ± 21.185 | 133.667 ± 5.487 | 5.593 ± 0.132 | 0.630 ± 0.220 |

### Initial deliveries by layout

| Layout | BASC-v2 | No-Implicit | No-Barrier |
|---|---:|---:|---:|
| cramped_room | 6.700 | 7.050 | 7.050 |
| asymmetric_advantages | 10.017 | 10.317 | 10.417 |
| coordination_ring | 4.817 | 5.350 | 5.333 |
| counter_circuit | 4.800 | 4.733 | 4.283 |
| forced_coordination | 1.217 | 1.350 | 1.500 |

### Observed budget sweep

| Policy | Budget | E1 drift | E1 reward | Feasible |
|---|---:|---:|---:|---|
| BASC-v2 | 0.0 | 0.5767 | 123.1967 | no |
| BASC-v2 | 1.0 | 0.5667 | 127.4000 | yes |
| BASC-v2 | 2.0 | 0.5400 | 128.0700 | yes |
| FCP-Lag | 0.0 | 0.6433 | 96.3800 | no |
| FCP-Lag | 1.0 | 0.7800 | 98.1400 | yes |
| FCP-Lag | 2.0 | 0.6583 | 107.4067 | yes |
| MEP-Lag | 0.0 | 0.5383 | 115.5600 | no |
| MEP-Lag | 1.0 | 0.5167 | 114.5833 | yes |
| MEP-Lag | 2.0 | 0.6483 | 109.6367 | yes |
| COLE-Lag | 0.0 | 0.6733 | 108.7600 | no |
| COLE-Lag | 1.0 | 0.6450 | 120.4233 | yes |
| COLE-Lag | 2.0 | 0.7367 | 116.3233 | yes |
| LOLA-DiCE-Lag | 0.0 | 0.4667 | 128.2000 | no |
| LOLA-DiCE-Lag | 1.0 | 0.6000 | 138.8167 | yes |
| LOLA-DiCE-Lag | 2.0 | 0.4733 | 127.3367 | yes |

### Development paired estimates

Each difference is left minus right on seeds 42, 123, 2026, 777 and 999. Intervals are marginal 95% paired Student t intervals (4 df). The Holm adjustment covers 161 two-sided tests across all seven endpoints and contrasts within this split. Exact sign flips enumerate all 32 assignments and are adjusted separately. Their minimum raw two-sided p is 0.0625 for nonzero differences. Identical differences receive t-test p = 1 by convention. Development inference is exploratory. [Full precision, individual differences and both p-value families](results/metrics_v2.json).

<details>
<summary>All paired differences, intervals and adjusted p-values</summary>

| Left | Right | Budget | Endpoint | Δ | 95% CI | p | Holm p | Exact Holm p |
|---|---|---:|---|---:|---:|---:|---:|---:|
| BASC-v2 | No-Implicit | 1.0 | reward | -7.9533 | [-26.1945, 10.2878] | 0.2927 | 1 | 1 |
| BASC-v2 | No-Implicit | 1.0 | soups | -0.2500 | [-0.4580, -0.0420] | 0.0289 | 1 | 1 |
| BASC-v2 | No-Implicit | 1.0 | drift | -0.0150 | [-0.3212, 0.2912] | 0.8984 | 1 | 1 |
| BASC-v2 | No-Implicit | 1.0 | long_horizon_reward | -43.0667 | [-102.2744, 16.1411] | 0.1136 | 1 | 1 |
| BASC-v2 | No-Implicit | 1.0 | final_ep_reward | -8.0600 | [-27.5254, 11.4054] | 0.3144 | 1 | 1 |
| BASC-v2 | No-Implicit | 1.0 | final_ep_soups | -0.0400 | [-0.5915, 0.5115] | 0.8502 | 1 | 1 |
| BASC-v2 | No-Implicit | 1.0 | final_ep_drift | 0.0500 | [-0.2312, 0.3312] | 0.6474 | 1 | 1 |
| BASC-v2 | No-Barrier | 1.0 | reward | -1.7200 | [-13.9453, 10.5053] | 0.716 | 1 | 1 |
| BASC-v2 | No-Barrier | 1.0 | soups | -0.2067 | [-0.3687, -0.0446] | 0.02398 | 1 | 1 |
| BASC-v2 | No-Barrier | 1.0 | drift | 0.0450 | [-0.3436, 0.4336] | 0.7639 | 1 | 1 |
| BASC-v2 | No-Barrier | 1.0 | long_horizon_reward | -13.0833 | [-74.4022, 48.2355] | 0.5854 | 1 | 1 |
| BASC-v2 | No-Barrier | 1.0 | final_ep_reward | -6.3967 | [-22.6334, 9.8401] | 0.3355 | 1 | 1 |
| BASC-v2 | No-Barrier | 1.0 | final_ep_soups | -0.1400 | [-0.6252, 0.3452] | 0.468 | 1 | 1 |
| BASC-v2 | No-Barrier | 1.0 | final_ep_drift | 0.0083 | [-0.1575, 0.1742] | 0.8958 | 1 | 1 |
| BASC-v2 | FCP | 1.0 | reward | 24.3500 | [7.2558, 41.4442] | 0.01675 | 1 | 1 |
| BASC-v2 | FCP | 1.0 | soups | 0.8967 | [0.2070, 1.5864] | 0.02256 | 1 | 1 |
| BASC-v2 | FCP | 1.0 | drift | -0.1600 | [-0.3271, 0.0071] | 0.05645 | 1 | 1 |
| BASC-v2 | FCP | 1.0 | long_horizon_reward | 84.3300 | [-11.7088, 180.3688] | 0.07137 | 1 | 1 |
| BASC-v2 | FCP | 1.0 | final_ep_reward | 14.3900 | [-11.0094, 39.7894] | 0.1908 | 1 | 1 |
| BASC-v2 | FCP | 1.0 | final_ep_soups | 0.7100 | [-0.2206, 1.6406] | 0.1015 | 1 | 1 |
| BASC-v2 | FCP | 1.0 | final_ep_drift | -0.0533 | [-0.4481, 0.3414] | 0.7266 | 1 | 1 |
| BASC-v2 | MEP | 1.0 | reward | 12.0800 | [3.7255, 20.4345] | 0.01594 | 1 | 1 |
| BASC-v2 | MEP | 1.0 | soups | 0.5400 | [0.2579, 0.8221] | 0.006026 | 0.8556 | 1 |
| BASC-v2 | MEP | 1.0 | drift | 0.0100 | [-0.2334, 0.2534] | 0.9147 | 1 | 1 |
| BASC-v2 | MEP | 1.0 | long_horizon_reward | 45.1533 | [-1.4033, 91.7100] | 0.0545 | 1 | 1 |
| BASC-v2 | MEP | 1.0 | final_ep_reward | 7.8433 | [-8.7969, 24.4836] | 0.2608 | 1 | 1 |
| BASC-v2 | MEP | 1.0 | final_ep_soups | 0.6600 | [0.2749, 1.0451] | 0.008916 | 1 | 1 |
| BASC-v2 | MEP | 1.0 | final_ep_drift | -0.0283 | [-0.4278, 0.3711] | 0.8535 | 1 | 1 |
| BASC-v2 | COLE | 1.0 | reward | 11.5967 | [-5.7866, 28.9799] | 0.1376 | 1 | 1 |
| BASC-v2 | COLE | 1.0 | soups | 0.7333 | [0.2356, 1.2311] | 0.01497 | 1 | 1 |
| BASC-v2 | COLE | 1.0 | drift | 0.1033 | [-0.0527, 0.2593] | 0.1397 | 1 | 1 |
| BASC-v2 | COLE | 1.0 | long_horizon_reward | 51.8667 | [-17.8142, 121.5476] | 0.1076 | 1 | 1 |
| BASC-v2 | COLE | 1.0 | final_ep_reward | 11.6867 | [-12.3086, 35.6819] | 0.2477 | 1 | 1 |
| BASC-v2 | COLE | 1.0 | final_ep_soups | 0.7933 | [0.0638, 1.5229] | 0.03919 | 1 | 1 |
| BASC-v2 | COLE | 1.0 | final_ep_drift | -0.2217 | [-0.4330, -0.0103] | 0.04361 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 1.0 | reward | -0.1400 | [-8.6716, 8.3916] | 0.9658 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 1.0 | soups | -0.0433 | [-0.2777, 0.1911] | 0.6348 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 1.0 | drift | 0.0717 | [-0.1322, 0.2756] | 0.3844 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 1.0 | long_horizon_reward | -18.3733 | [-75.2766, 38.5299] | 0.4207 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 1.0 | final_ep_reward | -8.0400 | [-32.3757, 16.2957] | 0.4109 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 1.0 | final_ep_soups | -0.1200 | [-0.6043, 0.3643] | 0.5293 | 1 | 1 |
| BASC-v2 | LOLA-DiCE | 1.0 | final_ep_drift | 0.0167 | [-0.2521, 0.2854] | 0.8716 | 1 | 1 |
| BASC-v2 | FCP-Lag | 1.0 | reward | 29.2600 | [16.8087, 41.7113] | 0.00285 | 0.4218 | 1 |
| BASC-v2 | FCP-Lag | 1.0 | soups | 1.1933 | [0.9850, 1.4016] | 9.129e-05 | 0.01461 | 1 |
| BASC-v2 | FCP-Lag | 1.0 | drift | -0.2133 | [-0.4498, 0.0231] | 0.06643 | 1 | 1 |
| BASC-v2 | FCP-Lag | 1.0 | long_horizon_reward | 124.6900 | [81.1312, 168.2488] | 0.001357 | 0.2063 | 1 |
| BASC-v2 | FCP-Lag | 1.0 | final_ep_reward | 23.1300 | [16.3523, 29.9077] | 0.0006922 | 0.108 | 1 |
| BASC-v2 | FCP-Lag | 1.0 | final_ep_soups | 1.2367 | [0.8635, 1.6099] | 0.0007753 | 0.1202 | 1 |
| BASC-v2 | FCP-Lag | 1.0 | final_ep_drift | 0.0600 | [-0.2151, 0.3351] | 0.5774 | 1 | 1 |
| BASC-v2 | MEP-Lag | 1.0 | reward | 12.8167 | [-3.6285, 29.2618] | 0.09647 | 1 | 1 |
| BASC-v2 | MEP-Lag | 1.0 | soups | 0.6000 | [0.2590, 0.9410] | 0.008129 | 1 | 1 |
| BASC-v2 | MEP-Lag | 1.0 | drift | 0.0500 | [-0.1433, 0.2433] | 0.5124 | 1 | 1 |
| BASC-v2 | MEP-Lag | 1.0 | long_horizon_reward | 35.5933 | [-21.2861, 92.4727] | 0.1573 | 1 | 1 |
| BASC-v2 | MEP-Lag | 1.0 | final_ep_reward | 10.1500 | [-4.6017, 24.9017] | 0.1287 | 1 | 1 |
| BASC-v2 | MEP-Lag | 1.0 | final_ep_soups | 0.7000 | [0.2370, 1.1630] | 0.01372 | 1 | 1 |
| BASC-v2 | MEP-Lag | 1.0 | final_ep_drift | 0.0283 | [-0.2099, 0.2666] | 0.7579 | 1 | 1 |
| BASC-v2 | COLE-Lag | 1.0 | reward | 6.9767 | [-6.0745, 20.0278] | 0.2119 | 1 | 1 |
| BASC-v2 | COLE-Lag | 1.0 | soups | 0.5233 | [0.2186, 0.8280] | 0.00885 | 1 | 1 |
| BASC-v2 | COLE-Lag | 1.0 | drift | -0.0783 | [-0.4594, 0.3027] | 0.5987 | 1 | 1 |
| BASC-v2 | COLE-Lag | 1.0 | long_horizon_reward | 28.8500 | [-38.7752, 96.4752] | 0.3018 | 1 | 1 |
| BASC-v2 | COLE-Lag | 1.0 | final_ep_reward | 6.3833 | [-14.9405, 27.7072] | 0.4526 | 1 | 1 |
| BASC-v2 | COLE-Lag | 1.0 | final_ep_soups | 0.6900 | [0.2744, 1.1056] | 0.009958 | 1 | 1 |
| BASC-v2 | COLE-Lag | 1.0 | final_ep_drift | -0.1317 | [-0.4218, 0.1585] | 0.2762 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 1.0 | reward | -11.4167 | [-25.5518, 2.7185] | 0.08838 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 1.0 | soups | -0.2167 | [-0.4490, 0.0156] | 0.06071 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 1.0 | drift | -0.0333 | [-0.2451, 0.1785] | 0.6847 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 1.0 | long_horizon_reward | -53.0167 | [-108.7581, 2.7247] | 0.05754 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 1.0 | final_ep_reward | -10.4267 | [-28.1152, 7.2619] | 0.1771 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 1.0 | final_ep_soups | -0.1100 | [-0.4875, 0.2675] | 0.4639 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 1.0 | final_ep_drift | -0.0783 | [-0.3662, 0.2095] | 0.4919 | 1 | 1 |
| No-Barrier | No-Implicit | 1.0 | reward | -6.2333 | [-29.9276, 17.4610] | 0.5056 | 1 | 1 |
| No-Barrier | No-Implicit | 1.0 | soups | -0.0433 | [-0.2953, 0.2087] | 0.658 | 1 | 1 |
| No-Barrier | No-Implicit | 1.0 | drift | -0.0600 | [-0.4265, 0.3065] | 0.673 | 1 | 1 |
| No-Barrier | No-Implicit | 1.0 | long_horizon_reward | -29.9833 | [-83.6819, 23.7152] | 0.196 | 1 | 1 |
| No-Barrier | No-Implicit | 1.0 | final_ep_reward | -1.6633 | [-13.6078, 10.2811] | 0.7187 | 1 | 1 |
| No-Barrier | No-Implicit | 1.0 | final_ep_soups | 0.1000 | [-0.0908, 0.2908] | 0.2193 | 1 | 1 |
| No-Barrier | No-Implicit | 1.0 | final_ep_drift | 0.0417 | [-0.3177, 0.4011] | 0.7637 | 1 | 1 |
| No-Barrier | FCP | 1.0 | reward | 26.0700 | [4.2277, 47.9123] | 0.02955 | 1 | 1 |
| No-Barrier | FCP | 1.0 | soups | 1.1033 | [0.2759, 1.9308] | 0.0208 | 1 | 1 |
| No-Barrier | FCP | 1.0 | drift | -0.2050 | [-0.7507, 0.3407] | 0.3558 | 1 | 1 |
| No-Barrier | FCP | 1.0 | long_horizon_reward | 97.4133 | [-6.9182, 201.7449] | 0.06053 | 1 | 1 |
| No-Barrier | FCP | 1.0 | final_ep_reward | 20.7867 | [-1.8586, 43.4319] | 0.0634 | 1 | 1 |
| No-Barrier | FCP | 1.0 | final_ep_soups | 0.8500 | [-0.1295, 1.8295] | 0.07361 | 1 | 1 |
| No-Barrier | FCP | 1.0 | final_ep_drift | -0.0617 | [-0.4570, 0.3337] | 0.6873 | 1 | 1 |
| No-Barrier | MEP | 1.0 | reward | 13.8000 | [-1.7727, 29.3727] | 0.06966 | 1 | 1 |
| No-Barrier | MEP | 1.0 | soups | 0.7467 | [0.3278, 1.1655] | 0.007766 | 1 | 1 |
| No-Barrier | MEP | 1.0 | drift | -0.0350 | [-0.3963, 0.3263] | 0.8013 | 1 | 1 |
| No-Barrier | MEP | 1.0 | long_horizon_reward | 58.2367 | [-8.4664, 124.9397] | 0.07245 | 1 | 1 |
| No-Barrier | MEP | 1.0 | final_ep_reward | 14.2400 | [-5.0109, 33.4909] | 0.1092 | 1 | 1 |
| No-Barrier | MEP | 1.0 | final_ep_soups | 0.8000 | [0.2531, 1.3469] | 0.01533 | 1 | 1 |
| No-Barrier | MEP | 1.0 | final_ep_drift | -0.0367 | [-0.3210, 0.2477] | 0.7384 | 1 | 1 |
| No-Barrier | COLE | 1.0 | reward | 13.3167 | [-6.5109, 33.1442] | 0.1357 | 1 | 1 |
| No-Barrier | COLE | 1.0 | soups | 0.9400 | [0.4652, 1.4148] | 0.005338 | 0.7633 | 1 |
| No-Barrier | COLE | 1.0 | drift | 0.0583 | [-0.3458, 0.4625] | 0.7091 | 1 | 1 |
| No-Barrier | COLE | 1.0 | long_horizon_reward | 64.9500 | [9.5048, 120.3952] | 0.0313 | 1 | 1 |
| No-Barrier | COLE | 1.0 | final_ep_reward | 18.0833 | [4.7894, 31.3773] | 0.01949 | 1 | 1 |
| No-Barrier | COLE | 1.0 | final_ep_soups | 0.9333 | [0.2177, 1.6490] | 0.02234 | 1 | 1 |
| No-Barrier | COLE | 1.0 | final_ep_drift | -0.2300 | [-0.4698, 0.0098] | 0.05625 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 1.0 | reward | 1.5800 | [-14.5485, 17.7085] | 0.7991 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 1.0 | soups | 0.1633 | [-0.1676, 0.4942] | 0.2424 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 1.0 | drift | 0.0267 | [-0.2119, 0.2653] | 0.7718 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 1.0 | long_horizon_reward | -5.2900 | [-87.6917, 77.1117] | 0.8672 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 1.0 | final_ep_reward | -1.6433 | [-25.4673, 22.1806] | 0.8575 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 1.0 | final_ep_soups | 0.0200 | [-0.3403, 0.3803] | 0.885 | 1 | 1 |
| No-Barrier | LOLA-DiCE | 1.0 | final_ep_drift | 0.0083 | [-0.1474, 0.1641] | 0.8891 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.0 | reward | 26.8167 | [18.1013, 35.5320] | 0.001031 | 0.1587 | 1 |
| BASC-v2 | FCP-Lag | 0.0 | soups | 1.1733 | [0.8879, 1.4588] | 0.0003364 | 0.05315 | 1 |
| BASC-v2 | FCP-Lag | 0.0 | drift | -0.0667 | [-0.3568, 0.2235] | 0.5583 | 1 | 1 |
| BASC-v2 | FCP-Lag | 0.0 | long_horizon_reward | 126.7167 | [63.8058, 189.6275] | 0.005017 | 0.7224 | 1 |
| BASC-v2 | FCP-Lag | 0.0 | final_ep_reward | 25.3900 | [15.3077, 35.4723] | 0.002202 | 0.3325 | 1 |
| BASC-v2 | FCP-Lag | 0.0 | final_ep_soups | 1.0933 | [0.7793, 1.4074] | 0.0006409 | 0.1006 | 1 |
| BASC-v2 | FCP-Lag | 0.0 | final_ep_drift | -0.4450 | [-0.8218, -0.0682] | 0.03054 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.0 | reward | 7.6367 | [-15.0025, 30.2758] | 0.402 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.0 | soups | 0.6067 | [-0.1560, 1.3694] | 0.09178 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.0 | drift | 0.0383 | [-0.2177, 0.2944] | 0.699 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.0 | long_horizon_reward | 68.2267 | [-13.4442, 149.8975] | 0.08119 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.0 | final_ep_reward | 13.9733 | [0.9210, 27.0257] | 0.04105 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.0 | final_ep_soups | 0.6033 | [0.0117, 1.1949] | 0.04727 | 1 | 1 |
| BASC-v2 | MEP-Lag | 0.0 | final_ep_drift | -0.3000 | [-0.6802, 0.0802] | 0.0936 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.0 | reward | 14.4367 | [7.2959, 21.5774] | 0.00495 | 0.72 | 1 |
| BASC-v2 | COLE-Lag | 0.0 | soups | 0.7700 | [0.2692, 1.2708] | 0.01296 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.0 | drift | -0.0967 | [-0.4505, 0.2572] | 0.4904 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.0 | long_horizon_reward | 85.3933 | [5.6914, 165.0953] | 0.04095 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.0 | final_ep_reward | 13.8633 | [-4.4283, 32.1550] | 0.1032 | 1 | 1 |
| BASC-v2 | COLE-Lag | 0.0 | final_ep_soups | 0.6967 | [0.3524, 1.0409] | 0.004931 | 0.72 | 1 |
| BASC-v2 | COLE-Lag | 0.0 | final_ep_drift | -0.2133 | [-0.4075, -0.0191] | 0.03804 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.0 | reward | -5.0033 | [-18.6623, 8.6557] | 0.3667 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.0 | soups | -0.1167 | [-0.5112, 0.2779] | 0.4578 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.0 | drift | 0.1100 | [0.0227, 0.1973] | 0.02494 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.0 | long_horizon_reward | -4.2400 | [-45.0324, 36.5524] | 0.7872 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.0 | final_ep_reward | -0.5233 | [-14.5540, 13.5073] | 0.9225 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.0 | final_ep_soups | -0.1033 | [-0.4355, 0.2289] | 0.4365 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 0.0 | final_ep_drift | -0.1950 | [-0.3998, 0.0098] | 0.05737 | 1 | 1 |
| BASC-v2 | FCP-Lag | 2.0 | reward | 20.6633 | [-4.3801, 45.7067] | 0.08378 | 1 | 1 |
| BASC-v2 | FCP-Lag | 2.0 | soups | 1.0700 | [0.2804, 1.8596] | 0.01973 | 1 | 1 |
| BASC-v2 | FCP-Lag | 2.0 | drift | -0.1183 | [-0.4466, 0.2100] | 0.3736 | 1 | 1 |
| BASC-v2 | FCP-Lag | 2.0 | long_horizon_reward | 124.9667 | [42.6432, 207.2901] | 0.01354 | 1 | 1 |
| BASC-v2 | FCP-Lag | 2.0 | final_ep_reward | 27.5133 | [15.8918, 39.1348] | 0.002772 | 0.4147 | 1 |
| BASC-v2 | FCP-Lag | 2.0 | final_ep_soups | 0.8200 | [0.4739, 1.1661] | 0.002765 | 0.4147 | 1 |
| BASC-v2 | FCP-Lag | 2.0 | final_ep_drift | -0.0767 | [-0.4030, 0.2497] | 0.5498 | 1 | 1 |
| BASC-v2 | MEP-Lag | 2.0 | reward | 18.4333 | [7.8023, 29.0643] | 0.008559 | 1 | 1 |
| BASC-v2 | MEP-Lag | 2.0 | soups | 1.0633 | [0.8313, 1.2954] | 0.0002197 | 0.03494 | 1 |
| BASC-v2 | MEP-Lag | 2.0 | drift | -0.1083 | [-0.4650, 0.2484] | 0.4466 | 1 | 1 |
| BASC-v2 | MEP-Lag | 2.0 | long_horizon_reward | 107.0033 | [71.5401, 142.4666] | 0.001111 | 0.1699 | 1 |
| BASC-v2 | MEP-Lag | 2.0 | final_ep_reward | 19.1567 | [16.3342, 21.9791] | 4.67e-05 | 0.007518 | 1 |
| BASC-v2 | MEP-Lag | 2.0 | final_ep_soups | 1.0100 | [0.4724, 1.5476] | 0.006443 | 0.9085 | 1 |
| BASC-v2 | MEP-Lag | 2.0 | final_ep_drift | -0.0083 | [-0.2957, 0.2791] | 0.9397 | 1 | 1 |
| BASC-v2 | COLE-Lag | 2.0 | reward | 11.7467 | [-11.1437, 34.6370] | 0.2273 | 1 | 1 |
| BASC-v2 | COLE-Lag | 2.0 | soups | 0.8500 | [0.3707, 1.3293] | 0.00791 | 1 | 1 |
| BASC-v2 | COLE-Lag | 2.0 | drift | -0.1967 | [-0.4167, 0.0234] | 0.06811 | 1 | 1 |
| BASC-v2 | COLE-Lag | 2.0 | long_horizon_reward | 74.7333 | [12.4471, 137.0195] | 0.02907 | 1 | 1 |
| BASC-v2 | COLE-Lag | 2.0 | final_ep_reward | 20.2033 | [2.0993, 38.3074] | 0.03628 | 1 | 1 |
| BASC-v2 | COLE-Lag | 2.0 | final_ep_soups | 0.9133 | [0.5162, 1.3104] | 0.003086 | 0.4536 | 1 |
| BASC-v2 | COLE-Lag | 2.0 | final_ep_drift | -0.2283 | [-0.5802, 0.1235] | 0.1459 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 2.0 | reward | 0.7333 | [-12.1199, 13.5866] | 0.8818 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 2.0 | soups | -0.0867 | [-0.3625, 0.1892] | 0.4323 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 2.0 | drift | 0.0667 | [-0.4532, 0.5865] | 0.7398 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 2.0 | long_horizon_reward | 19.2700 | [-50.6836, 89.2236] | 0.487 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 2.0 | final_ep_reward | 1.0533 | [-16.2960, 18.4026] | 0.8743 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 2.0 | final_ep_soups | -0.2767 | [-0.8824, 0.3291] | 0.2735 | 1 | 1 |
| BASC-v2 | LOLA-DiCE-Lag | 2.0 | final_ep_drift | 0.0800 | [-0.2918, 0.4518] | 0.5824 | 1 | 1 |

</details>

## Development only · test locked · figures

![main](results/plot_main_v2.png)

![ablation](results/plot_ablation_v2.png)

![stress](results/plot_stress_v2.png)

![pareto](results/plot_pareto_v2.png)

![long horizon](results/plot_long_horizon_v2.png)

## Limits

The previous code already included fixed 0.25 shaping. The present study also changes initialization, state features and update budget. The gain in cooking skill cannot be assigned to annealing alone. FCP, MEP, COLE and LOLA-DiCE are reduced local implementations. Leader updates are matched. Population methods also use three 12-game self-play runs per population and COLE has extra payoff games. These methods train against different partner distributions. Training compute is consequently unequal. Proxies cannot establish actual human welfare or exploitation, and fewer events can reflect task completion. Five episodes and three measured budgets give limited coverage. Frontier plots display observed means without extrapolating a continuous optimum. The held-out design changes rollout randomness and budget but shares layouts, initializations and human training data. Only five training seeds contribute independent paired differences.

See [episode outcomes](results/episodes_v2.csv), [training traces](results/training_v2.csv), [stress cells and curves](results/stress_test_v2.json), [ablations](results/ablations_v2.json) and [run fingerprints](results/v2/series.json).
