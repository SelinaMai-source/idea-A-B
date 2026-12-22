# Seed 17 cost sensitivity on frozen MBPP workflows

This exploratory replay changes only the fit token multiplier. The 1.25× paths match every saved decision. Both replays use the same ordered MBPP panels and rejected-candidate memory. HumanEval outcomes are joined after decisions. No new model calls were made.

| Searcher | Valid slots | Best valid slot /164 | Cost cap | Positive fit vs incumbent | Sent to cert | Accepted | HumanEval /164 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AFlow | 21 | 137 | 1.25× | 3 | 1 | 0 | 130 |
| AFlow | 21 | 137 | 3.0× | 3 | 1 | 0 | 130 |
| MIPROv2 | 50 | 138 | 1.25× | 6 | 0 | 0 | 130 |
| MIPROv2 | 50 | 138 | 3.0× | 6 | 0 | 0 | 130 |
| TextGrad | 0 | — | 1.25× | 0 | 0 | 0 | 130 |
| TextGrad | 0 | — | 3.0× | 0 | 0 | 0 | 130 |
| ADAS | 17 | 138 | 1.25× | 11 | 0 | 0 | 130 |
| ADAS | 17 | 138 | 3.0× | 11 | 0 | 0 | 130 |
| DGM | 1 | 128 | 1.25× | 0 | 0 | 0 | 130 |
| DGM | 1 | 128 | 3.0× | 0 | 0 | 0 | 130 |

A slot is a proposed edit. Initial programs are excluded from the pool maximum. The maximum uses observed transfer scores and is descriptive only. TextGrad emitted no valid edits. Its endpoint is the initial program.

## Descriptive audit against Base

The next table includes every valid proposal, including those without a positive fit gain. Peaks and win counts are separate column maxima. Neither is used to change the acceptance rule.

| Searcher | Above Base on HumanEval | Max paired wins /64 | Max peak E |
|---|---:|---:|---:|
| AFlow | 7 | 6 | 5.8895 |
| MIPROv2 | 5 | 11 | 14.7047 |
| TextGrad | 0 | — | — |
| ADAS | 4 | 7 | 20.8698 |
| DGM | 0 | 4 | 1.7650 |

## All positive fit pairs

B denotes the fixed Base. Other references are pre-round incumbents of one or more replay paths. Shared references appear once per proposal. The [JSON](metrics.json) lists all matching paths, exact risk bounds and ordered first crossings. A dash in the crossing column means no crossing.

For diagnosis only, even screened-out edits are evaluated on their own round's 64 certification tasks. These comparisons cannot be used to select an edit or claim a new confirmatory result. Screens describe individual eligibility before ranking and rejection memory.

### AFlow

| Round | Edit | Ref | Fit Δ | Tokens × | 1.25× | 3× | Instability | W/L/T | Net | Peak E | Boundary | First crossing | New adverse | OOD /164 |
|---:|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4e7e41bc | B | +1 | 0.670 | unstable | unstable | 0.667 | 4/2/58 | +2 | 3.1933 | 149 | — | 0 | 131 |
| 2 | c505704b | B | +2 | 0.976 | eligible | eligible | 0.100 | 3/1/60 | +2 | 1.7650 | 149 | — | 0 | 128 |
| 6 | 54d1ddfb | B | +1 | 0.871 | unstable | unstable | 0.500 | 2/1/61 | +1 | 3.1933 | 149 | — | 0 | 131 |

### MIPROv2

| Round | Edit | Ref | Fit Δ | Tokens × | 1.25× | 3× | Instability | W/L/T | Net | Peak E | Boundary | First crossing | New adverse | OOD /164 |
|---:|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | c8946d2a | B | +1 | 1.689 | fit cost | unstable | 0.667 | 5/4/55 | +1 | 1.0000 | 149 | — | 1 | 132 |
| 2 | aad5ab3a | B | +1 | 1.827 | fit cost | unstable | 0.500 | 7/4/53 | +3 | 1.7650 | 149 | — | 2 | 123 |
| 5 | 8b840d26 | B | +1 | 1.786 | fit cost | unstable | 0.500 | 3/3/58 | +0 | 1.0000 | 149 | — | 0 | 130 |
| 5 | 4c0474bb | B | +1 | 1.666 | fit cost | unstable | 0.667 | 3/4/57 | -1 | 1.0000 | 149 | — | 0 | 125 |
| 7 | 9d5a0060 | B | +1 | 1.863 | fit cost | unstable | 0.667 | 6/5/53 | +1 | 3.1933 | 149 | — | 1 | 128 |
| 10 | f688534a | B | +1 | 2.169 | fit cost | unstable | 0.500 | 4/3/57 | +1 | 3.1933 | 149 | — | 1 | 128 |

### TextGrad

No positive fit pairs.

### ADAS

| Round | Edit | Ref | Fit Δ | Tokens × | 1.25× | 3× | Instability | W/L/T | Net | Peak E | Boundary | First crossing | New adverse | OOD /164 |
|---:|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1b344fdd | B | +2 | 5.229 | fit cost | fit cost | 0.100 | 4/5/55 | -1 | 1.0000 | 149 | — | 0 | 128 |
| 2 | b491320c | B | +2 | 6.365 | fit cost | fit cost | 0.100 | 5/0/59 | +5 | 20.8698 | 149 | — | 0 | 130 |
| 3 | e147510c | B | +2 | 4.978 | fit cost | fit cost | 0.500 | 2/2/60 | +0 | 3.1933 | 149 | — | 0 | 127 |
| 3 | 0daa8886 | B | +2 | 5.186 | fit cost | fit cost | 0.100 | 2/3/59 | -1 | 3.1933 | 149 | — | 0 | 127 |
| 5 | c54a1377 | B | +2 | 6.357 | fit cost | fit cost | 0.100 | 2/1/61 | +1 | 1.7650 | 149 | — | 0 | 130 |
| 5 | e43205f9 | B | +1 | 5.229 | fit cost | fit cost | 0.667 | 3/0/61 | +3 | 5.8895 | 149 | — | 0 | 132 |
| 6 | 5ee7e304 | B | +1 | 3.819 | fit cost | fit cost | 0.500 | 3/2/59 | +1 | 5.8895 | 149 | — | 0 | 132 |
| 7 | f8d628d4 | B | +1 | 6.592 | fit cost | fit cost | 0.500 | 3/5/56 | -2 | 1.7650 | 149 | — | 0 | 128 |
| 10 | a4a4af43 | B | +1 | 5.031 | fit cost | fit cost | 0.500 | 1/2/61 | -1 | 1.0000 | 149 | — | 0 | 127 |
| 10 | f6bbccdb | 1b344fdd | +1 | 1.265 | fit cost | unstable | 0.500 | 2/0/62 | +2 | 3.1933 | 149 | — | 0 | 130 |
| 10 | f6bbccdb | b491320c | +1 | 1.039 | unstable | unstable | 0.500 | 1/0/63 | +1 | 1.7650 | 149 | — | 0 | 130 |
| 10 | f6bbccdb | B | +3 | 6.615 | fit cost | fit cost | 0.100 | 1/1/62 | +0 | 1.0000 | 149 | — | 0 | 130 |
| 10 | 4765d470 | B | +2 | 6.383 | fit cost | fit cost | 0.500 | 1/2/61 | -1 | 1.0000 | 149 | — | 0 | 129 |

### DGM

No positive fit pairs.

## Interpretation

With an integer fit gain of one, any winning half has gain at least one. The complementary half therefore ties or loses. Every such split contributes at least 0.5 instability, so the strict CSCV cutoff excludes all one-question gains, even under an unlimited token budget.

E-value peaks depend on the order of discordant outcomes. A net win count alone does not determine whether the boundary is crossed. Observed non-crossing alone cannot distinguish low power from a weak effect.
