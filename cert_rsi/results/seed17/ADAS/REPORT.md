# ADAS · matched-budget adaptation

Seed 17 · 17/50 valid proposals · 2 deployed edits. The final workflow solved 16/24 on MBPP fit and 130/164 on HumanEval transfer.

| Round | Fit | Cert | Transfer | Transfer tokens/task | Timeout | Format or restriction | Edit | Regression |
|---:|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 13/24 | — | 130/164 | 351.7 | 0.00% | 3.66% | — | — |
| 1 | 15/24 | 33/64 | 128/164 | 1814.6 | 0.00% | 2.44% | yes | yes |
| 2 | 15/24 | 39/64 | 128/164 | 1814.6 | 0.00% | 2.44% | no | no |
| 3 | 15/24 | 32/64 | 128/164 | 1814.6 | 0.00% | 2.44% | no | no |
| 4 | 15/24 | 32/64 | 128/164 | 1814.6 | 0.00% | 2.44% | no | no |
| 5 | 15/24 | 30/64 | 128/164 | 1814.6 | 0.00% | 2.44% | no | no |
| 6 | 15/24 | 34/64 | 128/164 | 1814.6 | 0.00% | 2.44% | no | no |
| 7 | 15/24 | 31/64 | 128/164 | 1814.6 | 0.00% | 2.44% | no | no |
| 8 | 15/24 | 34/64 | 128/164 | 1814.6 | 0.00% | 2.44% | no | no |
| 9 | 15/24 | 35/64 | 128/164 | 1814.6 | 0.00% | 2.44% | no | no |
| 10 | 16/24 | 38/64 | 130/164 | 2319.1 | 0.00% | 1.83% | yes | no |

Regressions occurred in 1/10 rounds. The rate per accepted edit was 50.00%. A dash denotes an undefined value. Each certification column entry uses a different block. Only fit determined selection.

![Fit and transfer by round](curve.png)

| Cost component | Logical tokens | Batch seconds |
|---|---:|---:|
| fit | 443,283 | 445.9 |
| cert | 1,818,652 | 2156.2 |
| ood | 6,901,783 | 8941.1 |
| optimizer | 535,229 | 682.2 |
| debug_fit | 0 | 0.0 |

Total 9,698,947 tokens including post-search certification and transfer audits. Costs count inputs and completions, once per unique program and task block for the main evaluations. Shared prompts can be cached. Summed batch seconds are amortized model time, not elapsed wall time.

[Candidate measurements](metrics.json) include invalid slots, program hashes, exact pass counts, errors and cost. Full program texts are in the private frozen archive. [Protocol and deviations](../../../README.md).
