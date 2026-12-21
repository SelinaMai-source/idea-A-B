# MIPROv2 · matched-budget adaptation

Seed 17 · 50/50 valid proposals · 1 deployed edits. The final workflow solved 14/24 on MBPP fit and 132/164 on HumanEval transfer.

| Round | Fit | Cert | Transfer | Transfer tokens/task | Timeout | Format or restriction | Edit | Regression |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 13/24 | — | 130/164 | 351.7 | 0.00% | 3.66% | — | — |
| 1 | 14/24 | 35/64 | 132/164 | 457.6 | 0.00% | 0.61% | yes | no |
| 2 | 14/24 | 38/64 | 132/164 | 457.6 | 0.00% | 0.61% | no | no |
| 3 | 14/24 | 35/64 | 132/164 | 457.6 | 0.00% | 0.61% | no | no |
| 4 | 14/24 | 30/64 | 132/164 | 457.6 | 0.00% | 0.61% | no | no |
| 5 | 14/24 | 31/64 | 132/164 | 457.6 | 0.00% | 0.61% | no | no |
| 6 | 14/24 | 35/64 | 132/164 | 457.6 | 0.00% | 0.61% | no | no |
| 7 | 14/24 | 31/64 | 132/164 | 457.6 | 0.00% | 0.61% | no | no |
| 8 | 14/24 | 38/64 | 132/164 | 457.6 | 0.00% | 0.61% | no | no |
| 9 | 14/24 | 37/64 | 132/164 | 457.6 | 0.00% | 0.61% | no | no |
| 10 | 14/24 | 38/64 | 132/164 | 457.6 | 0.00% | 0.61% | no | no |

Regressions occurred in 0/10 rounds. The rate per accepted edit was 0.00%. A dash denotes an undefined value. Each certification column entry uses a different block. Only fit determined selection.

![Fit and transfer by round](curve.png)

| Cost component | Logical tokens | Batch seconds |
|---|---:|---:|
| fit | 514,948 | 514.1 |
| cert | 1,561,442 | 1443.5 |
| ood | 4,950,879 | 5992.6 |
| optimizer | 23,994 | 38.4 |
| debug_fit | 0 | 0.0 |

Total 7,051,263 tokens including post-search certification and transfer audits. Costs count inputs and completions, once per unique program and task block for the main evaluations. Shared prompts can be cached. Summed batch seconds are amortized model time, not elapsed wall time.

[Candidate measurements](metrics.json) include invalid slots, program hashes, exact pass counts, errors and cost. Full program texts are in the private frozen archive. [Protocol and deviations](../../../README.md).
