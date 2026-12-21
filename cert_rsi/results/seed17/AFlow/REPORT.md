# AFlow · matched-budget adaptation

Seed 17 · 21/50 valid proposals · 1 deployed edits. The final workflow solved 15/24 on MBPP fit and 128/164 on HumanEval transfer.

| Round | Fit | Cert | Transfer | Transfer tokens/task | Timeout | Format or restriction | Edit | Regression |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 13/24 | — | 130/164 | 351.7 | 0.00% | 3.66% | — | — |
| 1 | 13/24 | 34/64 | 130/164 | 351.7 | 0.00% | 3.66% | no | no |
| 2 | 15/24 | 34/64 | 128/164 | 365.1 | 0.61% | 4.88% | yes | yes |
| 3 | 15/24 | 37/64 | 128/164 | 365.1 | 0.61% | 4.88% | no | no |
| 4 | 15/24 | 32/64 | 128/164 | 365.1 | 0.61% | 4.88% | no | no |
| 5 | 15/24 | 33/64 | 128/164 | 365.1 | 0.61% | 4.88% | no | no |
| 6 | 15/24 | 37/64 | 128/164 | 365.1 | 0.61% | 4.88% | no | no |
| 7 | 15/24 | 33/64 | 128/164 | 365.1 | 0.61% | 4.88% | no | no |
| 8 | 15/24 | 40/64 | 128/164 | 365.1 | 0.61% | 4.88% | no | no |
| 9 | 15/24 | 40/64 | 128/164 | 365.1 | 0.61% | 4.88% | no | no |
| 10 | 15/24 | 35/64 | 128/164 | 365.1 | 0.61% | 4.88% | no | no |

Regressions occurred in 1/10 rounds. The rate per accepted edit was 100.00%. A dash denotes an undefined value. Each certification column entry uses a different block. Only fit determined selection.

![Fit and transfer by round](curve.png)

| Cost component | Logical tokens | Batch seconds |
|---|---:|---:|
| fit | 469,683 | 593.3 |
| cert | 1,346,783 | 1650.2 |
| ood | 4,917,488 | 5988.7 |
| optimizer | 103,989 | 135.4 |
| debug_fit | 0 | 0.0 |

Total 6,837,943 tokens including post-search certification and transfer audits. Costs count inputs and completions, once per unique program and task block for the main evaluations. Shared prompts can be cached. Summed batch seconds are amortized model time, not elapsed wall time.

[Candidate measurements](metrics.json) include invalid slots, program hashes, exact pass counts, errors and cost. Full program texts are in the private frozen archive. [Protocol and deviations](../../../README.md).
