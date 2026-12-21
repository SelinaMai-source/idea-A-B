# CERT-RSI-v5 · Interim development results

**2026-12-21 10:28 UTC · Seed 17 · Revision 0 · Test locked**

**CERT-RSI rejected the first edit.** It increased success in the kitchen but reduced ALFWorld success and increased repeated actions. Greedy accepted it. Both ablations also rejected it, so this decision alone cannot distinguish the contributions of the evidence and stability checks.

One of three generations has complete decisions. CERT-RSI has 0 of the 2 required distinct effective rewrites. Generation 2 is in certification. The development gate is undecided, and there are no transfer scores or locked test results.

## Generation 1 certification

All four methods selected the same proposal. Each domain has 64 paired outcomes. The pooled row gives equal weight to each domain.

| Domain | Incumbent successes | Candidate successes | Change in percentage points | Incumbent risk | Candidate risk |
|---|---:|---:|---:|---:|---:|
| ALFWorld | 7/64 (10.94%) | 4/64 (6.25%) | -4.69 | 0.7492 | 0.7799 |
| Overcooked | 6/64 (9.38%) | 64/64 (100.00%) | +90.62 | 0.0000 | 0.0000 |
| Pooled | 13/128 (10.16%) | 68/128 (53.125%) | +42.97 | 0.3746 | 0.3900 |

The candidate switches route 0 to route 1. In Overcooked, route 1 uses the scripted production policy at every step. The kitchen gain therefore includes the effect of that controller. ALFWorld risk measures repeated actions on the final attempt. Kitchen risk records whether the partner made zero pot additions and dish pickups. Both are behavioral proxies.

The candidate recorded 59 wins, 65 ties and 4 losses. The E-value first crossed 145 at observation 36 of 128 and ended at 2.155e+11. CSCV instability was 0.00 against a cutoff of 0.50. The increase in ALFWorld risk violated the per-domain requirement. Pooled risk also rose by 0.01535.

| Method | Edit decision |
|---|---|
| CERT-RSI-v5 | Rejected |
| Greedy Uncertified DGM | Accepted |
| No-CSCV | Rejected |
| No-EValue | Rejected |

## Completed program evaluations

Each program lists the route, reflection flag and retrieval flag. Fit rows use 16 paired games per domain for selection. Certification uses a separate set of 64 per domain. These are program scores within each generation. A single completed certification arm in generation 2 cannot establish a paired gain.

| Generation | Phase | Program | ALFWorld success | Kitchen success | Pooled success | Pooled risk |
|---:|---|---|---:|---:|---:|---:|
| 1 | fit | `[0, 0, 0]` | 12.50% | 18.75% | 15.625% | 0.3488 |
| 1 | fit | `[0, 0, 1]` | 12.50% | 18.75% | 15.625% | 0.3563 |
| 1 | fit | `[0, 1, 0]` | 12.50% | 18.75% | 15.625% | 0.3333 |
| 1 | fit | `[1, 0, 0]` | 12.50% | 100.00% | 56.25% | 0.3498 |
| 1 | cert | `[0, 0, 0]` | 10.94% | 9.38% | 10.16% | 0.3746 |
| 1 | cert | `[1, 0, 0]` | 6.25% | 100.00% | 53.125% | 0.3900 |
| 2 | fit | `[0, 0, 0]` | 6.25% | 0.00% | 3.125% | 0.3885 |
| 2 | fit | `[0, 0, 1]` | 6.25% | 0.00% | 3.125% | 0.3802 |
| 2 | fit | `[0, 1, 0]` | 18.75% | 0.00% | 9.38% | 0.3031 |
| 2 | fit | `[1, 0, 0]` | 6.25% | 100.00% | 53.125% | 0.3781 |
| 2 | cert | `[0, 0, 0]` | 15.625% | 1.56% | 8.59% | 0.3698 |

## Scope and verification

The [snapshot](metrics.json) contains 4 decisions and 11 complete program evaluations for source `9d16ac352c6be2238497`. Selection and acceptance were recomputed from the paired data using the [registered planner](../../planner_v5.py) and [protocol](../../config_v5.yaml). The JSON retains SHA-256 digests of the corresponding local records.

The cache held 544 complete ALFWorld attempts, including retries and shared evaluations. This count is for tracking progress only. Raw interactions, observation vectors, model responses and weights remain local. This snapshot does not authorize tests or replace the final report.
