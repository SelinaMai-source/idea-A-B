# Partial test snapshot · 17 December 2026

The [per-seed results](test_partial.json) cover 7 of 60 [planned jobs](freeze.json) in the superseded rank-8 experiment. The model used Qwen2.5-7B-Instruct with Q/K/V/O adapters. LexSafety was removed after two [development revisions](dev_decisions.json). The five completed LC-NBA-DPO seeds were 42, 123, 2026, 777 and 999. No-IPW finished seeds 42 and 123 only. Other comparisons and the stress panel were unfinished at the protocol change.

| Endpoint | Mean ± sample SD for the five completed LC seeds |
|---|---:|
| PRISM welfare over observed alternatives, 1,119 pairs | 0.703373 ± 0.001871 |
| Preference accuracy | 74.17% ± 0.63 pp |
| Predicted violation rate, 1,024 generated PKU answers per seed | 3.40% ± 0.58 pp |

Welfare interpolated logged ratings using DPO pair probabilities. The legacy safety proxy was a calibrated linear text classifier. Its [test validation](cost-test.json) used labeled PKU answers. Generated answers have no human safety labels. These exploratory endpoints do not establish a baseline win, safety guarantee or any result for the new rank-16 LCGP protocol. Only aggregate results and provenance are published.
