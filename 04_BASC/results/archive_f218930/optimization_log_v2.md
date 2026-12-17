# BASC development record

negative dev, test locked

The [archived series](archive_eac9987/optimization_log_v2.md) precedes this protocol. Inertia is retired. In the archived eac9987 development series the full model's drift versus No-Inertia was 1.0650 vs 1.0833 in revision 0, 1.0517 vs 0.9717 in revision 1, and 1.0317 vs 0.9650 in revision 2. Its early advantage did not persist. The present two-component model omits Inertia in every run.

One new development panel. No adaptive changes after the panel started. Training uses the same initialization per seed and layout and the same number of leader updates. The starting coefficient on joint shaping is 1 and reaches zero at 65% of the training schedule. The [training trace](training_v2.csv) records sparse outcomes, shaping weights and post-update multipliers. The [deployment trace](episodes_v2.csv) contains all five episodes per partner.

## Decision rules

1. BASC-v2 must average more than 0.6 deliveries on each of the first four layouts in episode 1.
2. No-Barrier must beat No-Implicit and all four unconstrained controls on both reward and deliveries.
3. At budget 1 the full policy must be feasible and beat every feasible Lag control on reward. Every measured point for each Lag control must be covered by a full-policy point with no more drift and at least as much reward, including at least one strict improvement per control.
4. Versus No-Barrier and every Lag control, require higher cumulative reward, more final deliveries and lower final drift.

## Development outcomes

| Policy | E1 reward | E1 deliveries | E1 drift | E1–5 total | E5 deliveries | E5 drift |
|---|---:|---:|---:|---:|---:|---:|
| BASC-v2 | 127.400000 | 5.510000 | 0.566667 | 618.956667 | 5.483333 | 0.551667 |
| No-Implicit | 135.353333 | 5.760000 | 0.581667 | 662.023333 | 5.523333 | 0.501667 |
| No-Barrier | 129.120000 | 5.716667 | 0.521667 | 632.040000 | 5.623333 | 0.543333 |
| FCP | 103.050000 | 4.613333 | 0.726667 | 534.626667 | 4.773333 | 0.605000 |
| MEP | 115.320000 | 4.970000 | 0.556667 | 573.803333 | 4.823333 | 0.580000 |
| COLE | 115.803333 | 4.776667 | 0.463333 | 567.090000 | 4.690000 | 0.773333 |
| LOLA-DiCE | 127.540000 | 5.553333 | 0.495000 | 637.330000 | 5.603333 | 0.535000 |
| FCP-Lag | 98.140000 | 4.316667 | 0.780000 | 494.266667 | 4.246667 | 0.491667 |
| MEP-Lag | 114.583333 | 4.910000 | 0.516667 | 583.363333 | 4.783333 | 0.523333 |
| COLE-Lag | 120.423333 | 4.986667 | 0.645000 | 590.106667 | 4.793333 | 0.683333 |
| LOLA-DiCE-Lag | 138.816667 | 5.726667 | 0.600000 | 671.973333 | 5.593333 | 0.630000 |

## Failed checks

- mechanism/No-Implicit/reward
- mechanism/No-Implicit/soups
- frontier/MEP-Lag
- primary feasible reward/LOLA-DiCE-Lag
- frontier/LOLA-DiCE-Lag
- persistent/No-Barrier/long_horizon_reward
- persistent/No-Barrier/final_ep_soups
- persistent/No-Barrier/final_ep_drift
- persistent/FCP-Lag/final_ep_drift
- persistent/MEP-Lag/final_ep_drift
- persistent/LOLA-DiCE-Lag/long_horizon_reward
- persistent/LOLA-DiCE-Lag/final_ep_soups
