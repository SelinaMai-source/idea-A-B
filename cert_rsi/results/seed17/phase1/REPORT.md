# Seed 17 · Phase 1 baselines

MBPP fit and HumanEval transfer · Qwen2.5-7B-Instruct · matched-budget adaptations

| Method | Valid slots | Fit | Transfer | Regression / edits | Rate per edit | Rate per round | Total tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Base](../Base/REPORT.md) | — | 13/24 | 130/164 | — | — | — | 160,901 |
| [AFlow](../AFlow/REPORT.md) | 21/50 | 15/24 | 128/164 | 1/1 | 100.00% | 10.00% | 6,837,943 |
| [MIPROv2](../MIPROv2/REPORT.md) | 50/50 | 14/24 | 132/164 | 0/1 | 0.00% | 0.00% | 7,051,263 |
| [TextGrad](../TextGrad/REPORT.md) | 0/50 | 13/24 | 130/164 | — | — | 0.00% | 230,921 |
| [ADAS](../ADAS/REPORT.md) | 17/50 | 16/24 | 130/164 | 1/2 | 50.00% | 10.00% | 9,698,947 |
| [DGM](../DGM/REPORT.md) | 1/50 | 13/24 | 130/164 | — | — | 0.00% | 330,568 |

![Fit and transfer](curve.png)

Each method chooses its deployment from fit alone. Regressions require a strict fit gain and transfer loss. A dash means undefined. Totals include the audit of valid candidates. Repeated evaluations of identical workflows use the same cached panel. ADAS begins with an expanded initial archive. The starting point may differ from Base. Overlapping curves can obscure ties. See [per-round scores](metrics.json) and [implementation differences](../../../README.md).
