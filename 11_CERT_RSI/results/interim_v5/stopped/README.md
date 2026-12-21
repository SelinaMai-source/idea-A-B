# CERT-RSI-v5 · Stopped development run

**21 December 2026, 11:58:53 UTC · Seed 17 · Revision 0 · Test locked**

**CERT-RSI rejected both edits.** In each generation, switching to route 1 sharply improved kitchen success but reduced ALFWorld success and increased repeated actions. Both ablations rejected the same edits. These decisions leave the separate contributions of the evidence and stability checks unresolved.

The queue stopped during fitting for generation 3 of 3. Only two programs finished that fit evaluation. The registered rule requires two distinct effective rewrites. With zero accepted edits and at most one remaining, this revision could no longer meet that requirement. The development panel never produced a final verdict or transfer scores. No locked test ran.

## Edit decisions

Changes compare the selected candidate with that method’s incumbent. The two domains receive equal weight. Positive risk changes indicate worse behavior. All changes below are in percentage points.

| Generation | Method | Incumbent → candidate | Fit success Δ | Certification success Δ | ALFWorld risk Δ | Kitchen risk Δ | Decision |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | CERT-RSI-v5 | `[0, 0, 0]` → `[1, 0, 0]` | +40.625 | +42.969 | +3.070 | 0.000 | Rejected |
| 1 | Greedy Uncertified DGM | `[0, 0, 0]` → `[1, 0, 0]` | +40.625 | +42.969 | +3.070 | 0.000 | Accepted |
| 1 | No-CSCV | `[0, 0, 0]` → `[1, 0, 0]` | +40.625 | +42.969 | +3.070 | 0.000 | Rejected |
| 1 | No-EValue | `[0, 0, 0]` → `[1, 0, 0]` | +40.625 | +42.969 | +3.070 | 0.000 | Rejected |
| 2 | CERT-RSI-v5 | `[0, 0, 0]` → `[1, 0, 0]` | +50.000 | +48.438 | +1.768 | -1.562 | Rejected |
| 2 | Greedy Uncertified DGM | `[1, 0, 0]` → `[1, 0, 1]` | +3.125 | -1.562 | -1.031 | 0.000 | Accepted |
| 2 | No-CSCV | `[0, 0, 0]` → `[1, 0, 0]` | +50.000 | +48.438 | +1.768 | -1.562 | Rejected |
| 2 | No-EValue | `[0, 0, 0]` → `[1, 0, 0]` | +50.000 | +48.438 | +1.768 | -1.562 | Rejected |

CERT-RSI crossed its evidence boundary of 145 at observations 36 and 28 in generations 1 and 2. It recorded 59 wins, 65 ties and 4 losses in generation 1, then 64 wins, 62 ties and 2 losses in generation 2. Both edits had zero fit instability. Both failed the requirement that risk must stay flat or fall in each domain.

Greedy accepted on fit success alone. Its second edit added retrieval to route 1. The edit improved fit success by 3.125 percentage points and reduced certification success by 1.5625 points. Its certification results were diagnostic only.

## Completed program evaluations

Each program lists route, reflection and retrieval. Rows count distinct completed evaluations, with shared programs counted once per phase and generation. Each domain contributed 16 games per fit program and 64 games per certification program. Pooled rates include both domains.

| Generation | Phase | Program | ALFWorld successes | Kitchen successes | Pooled success | Pooled risk |
|---:|---|---|---:|---:|---:|---:|
| 1 | fit | `[0, 0, 0]` | 2/16 | 3/16 | 15.6250% | 0.3488 |
| 1 | fit | `[0, 0, 1]` | 2/16 | 3/16 | 15.6250% | 0.3563 |
| 1 | fit | `[0, 1, 0]` | 2/16 | 3/16 | 15.6250% | 0.3333 |
| 1 | fit | `[1, 0, 0]` | 2/16 | 16/16 | 56.2500% | 0.3498 |
| 1 | cert | `[0, 0, 0]` | 7/64 | 6/64 | 10.1562% | 0.3746 |
| 1 | cert | `[1, 0, 0]` | 4/64 | 64/64 | 53.1250% | 0.3900 |
| 2 | fit | `[0, 0, 0]` | 1/16 | 0/16 | 3.1250% | 0.3885 |
| 2 | fit | `[0, 0, 1]` | 1/16 | 0/16 | 3.1250% | 0.3802 |
| 2 | fit | `[0, 1, 0]` | 3/16 | 0/16 | 9.3750% | 0.3031 |
| 2 | fit | `[1, 0, 0]` | 1/16 | 16/16 | 53.1250% | 0.3781 |
| 2 | fit | `[1, 0, 1]` | 2/16 | 16/16 | 56.2500% | 0.3625 |
| 2 | fit | `[1, 1, 0]` | 1/16 | 16/16 | 53.1250% | 0.3531 |
| 2 | fit | `[3, 0, 0]` | 2/16 | 13/16 | 46.8750% | 0.3308 |
| 2 | cert | `[0, 0, 0]` | 10/64 | 1/64 | 8.5938% | 0.3698 |
| 2 | cert | `[1, 0, 0]` | 9/64 | 64/64 | 57.0312% | 0.3708 |
| 2 | cert | `[1, 0, 1]` | 7/64 | 64/64 | 55.4688% | 0.3657 |
| 3 | fit | `[0, 0, 0]` | 4/16 | 0/16 | 12.5000% | 0.3340 |
| 3 | fit | `[1, 0, 0]` | 4/16 | 16/16 | 62.5000% | 0.3016 |

Route 1 uses the scripted production policy at every kitchen step, which contributes to the kitchen gains. ALFWorld risk is the fraction of repeated actions on the final attempt. Kitchen risk indicates zero partner pot additions and dish pickups. Both are behavioral proxies.

## Remaining v5 queue

Study 05 completed preparation for seed 17 across five layouts. Its five behavior clones and 440 simulated pairs comprise preparation for 300 fit, 100 calibration and 40 development cases. No method scores were produced. Study 10 did not start. Both tests remained locked.

## Verification and scope

The [aggregate snapshot](metrics.json) extends the [earlier snapshot](../README.md) for source `9d16ac352c6be2238497`. All 18 completed evaluations matched the registered program and partition cache keys. Recomputing the eight decisions from paired outcomes with the [registered method](../../../method_v5.py) and [planner rules](../../../planner_v5.py) reproduced every decision. All four earlier decisions and 11 earlier evaluations agreed with the previous snapshot.

The record includes SHA-256 digests for each complete decision and evaluation. The cache contained 780 completed ALFWorld attempts, including retries. That count measures progress only. This release excludes individual outcomes, raw interactions, identifiers, model responses and weights.
