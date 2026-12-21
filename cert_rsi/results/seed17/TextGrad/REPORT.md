# TextGrad · matched-budget adaptation

Seed 17 · 0/50 valid proposals · 0 deployed edits. The final workflow solved 13/24 on MBPP fit and 130/164 on HumanEval transfer.

| Round | Fit | Cert | Transfer | Transfer tokens/task | Timeout | Format or restriction | Edit | Regression |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 13/24 | — | 130/164 | 351.7 | 0.00% | 3.66% | — | — |
| 1 | 13/24 | 34/64 | 130/164 | 351.7 | 0.00% | 3.66% | no | no |
| 2 | 13/24 | 32/64 | 130/164 | 351.7 | 0.00% | 3.66% | no | no |
| 3 | 13/24 | 33/64 | 130/164 | 351.7 | 0.00% | 3.66% | no | no |
| 4 | 13/24 | 30/64 | 130/164 | 351.7 | 0.00% | 3.66% | no | no |
| 5 | 13/24 | 31/64 | 130/164 | 351.7 | 0.00% | 3.66% | no | no |
| 6 | 13/24 | 35/64 | 130/164 | 351.7 | 0.00% | 3.66% | no | no |
| 7 | 13/24 | 32/64 | 130/164 | 351.7 | 0.00% | 3.66% | no | no |
| 8 | 13/24 | 37/64 | 130/164 | 351.7 | 0.00% | 3.66% | no | no |
| 9 | 13/24 | 34/64 | 130/164 | 351.7 | 0.00% | 3.66% | no | no |
| 10 | 13/24 | 38/64 | 130/164 | 351.7 | 0.00% | 3.66% | no | no |

Regressions occurred in 0/10 rounds. The rate per accepted edit was —. A dash denotes an undefined value. Each certification column entry uses a different block. Only fit determined selection.

![Fit and transfer by round](curve.png)

| Cost component | Logical tokens | Batch seconds |
|---|---:|---:|
| fit | 3,562 | 6.2 |
| cert | 99,659 | 131.0 |
| ood | 57,680 | 66.0 |
| optimizer | 70,020 | 99.2 |
| debug_fit | 0 | 0.0 |

Total 230,921 tokens including post-search certification and transfer audits. Costs count inputs and completions, once per unique program and task block for the main evaluations. Shared prompts can be cached. Summed batch seconds are amortized model time, not elapsed wall time.

[Candidate measurements](metrics.json) include invalid slots, program hashes, exact pass counts, errors and cost. Full program texts are in the private frozen archive. [Protocol and deviations](../../../README.md).
