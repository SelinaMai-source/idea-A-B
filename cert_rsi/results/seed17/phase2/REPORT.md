# MBPP-HumanEval · stage 2 · seed 17

Against Original, the four primary searchers have a mean paired transfer difference of +0.00%. The 95% interval is [-2.74%, +2.74%]. Resampling unit is the question. The positive-gain screen did not pass.

A frozen candidate stream isolates deployment decisions. This comparison cannot estimate changes in subsequent search caused by replacing a parent. Deployment uses fit and its own assigned certification blocks. Transfer is joined after freezing every decision. The original search cost is shared. Added certification tokens charge both sides of the paired comparison even when already cached. The post-search audit is accounted separately in Phase 1.

## AFlow

| Policy | Transfer | Accepts | Regressions | Per accepted | Per round | Added cert tokens |
|---|---:|---:|---:|---:|---:|---:|
| Original | 78.05% | 1 | 1 | 100.00% | 10.00% | 0 |
| No-CSCV | 79.27% | 0 | 0 | — | 0.00% | 40,680 |
| No-EValue | 78.05% | 1 | 1 | 100.00% | 10.00% | 21,084 |
| Bonferroni | 79.27% | 0 | 0 | — | 0.00% | 40,680 |
| Naive Holdout | 78.05% | 1 | 1 | 100.00% | 10.00% | 21,084 |
| CERT-RSI | 79.27% | 0 | 0 | — | 0.00% | 21,084 |

| CERT-RSI minus control | Transfer difference | 95% CI | Holm p | Regression count difference | Holm p |
|---|---:|---:|---:|---:|---:|
| Original | +1.22% | [-3.66%, +6.10%] | 1 | -1 | 1 |
| No-CSCV | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| No-EValue | +1.22% | [-3.66%, +6.10%] | 1 | -1 | 1 |
| Bonferroni | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| Naive Holdout | +1.22% | [-3.66%, +6.10%] | 1 | -1 | 1 |

Strictly above all five controls on transfer? No. An undefined acceptance-conditional regression rate is marked with a dash.

## MIPROv2

| Policy | Transfer | Accepts | Regressions | Per accepted | Per round | Added cert tokens |
|---|---:|---:|---:|---:|---:|---:|
| Original | 80.49% | 1 | 0 | 0.00% | 0.00% | 0 |
| No-CSCV | 79.27% | 0 | 0 | — | 0.00% | 0 |
| No-EValue | 79.27% | 0 | 0 | — | 0.00% | 0 |
| Bonferroni | 79.27% | 0 | 0 | — | 0.00% | 143,518 |
| Naive Holdout | 80.49% | 1 | 0 | 0.00% | 0.00% | 28,067 |
| CERT-RSI | 79.27% | 0 | 0 | — | 0.00% | 0 |

| CERT-RSI minus control | Transfer difference | 95% CI | Holm p | Regression count difference | Holm p |
|---|---:|---:|---:|---:|---:|
| Original | -1.22% | [-6.71%, +4.27%] | 1 | +0 | 1 |
| No-CSCV | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| No-EValue | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| Bonferroni | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| Naive Holdout | -1.22% | [-6.71%, +4.27%] | 1 | +0 | 1 |

Strictly above all five controls on transfer? No. An undefined acceptance-conditional regression rate is marked with a dash.

## TextGrad

| Policy | Transfer | Accepts | Regressions | Per accepted | Per round | Added cert tokens |
|---|---:|---:|---:|---:|---:|---:|
| Original | 79.27% | 0 | 0 | — | 0.00% | 0 |
| No-CSCV | 79.27% | 0 | 0 | — | 0.00% | 0 |
| No-EValue | 79.27% | 0 | 0 | — | 0.00% | 0 |
| Bonferroni | 79.27% | 0 | 0 | — | 0.00% | 0 |
| Naive Holdout | 79.27% | 0 | 0 | — | 0.00% | 0 |
| CERT-RSI | 79.27% | 0 | 0 | — | 0.00% | 0 |

| CERT-RSI minus control | Transfer difference | 95% CI | Holm p | Regression count difference | Holm p |
|---|---:|---:|---:|---:|---:|
| Original | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| No-CSCV | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| No-EValue | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| Bonferroni | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| Naive Holdout | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |

Strictly above all five controls on transfer? No. An undefined acceptance-conditional regression rate is marked with a dash.

## ADAS

| Policy | Transfer | Accepts | Regressions | Per accepted | Per round | Added cert tokens |
|---|---:|---:|---:|---:|---:|---:|
| Original | 79.27% | 2 | 1 | 50.00% | 10.00% | 0 |
| No-CSCV | 79.27% | 0 | 0 | — | 0.00% | 0 |
| No-EValue | 79.27% | 0 | 0 | — | 0.00% | 0 |
| Bonferroni | 79.27% | 0 | 0 | — | 0.00% | 499,052 |
| Naive Holdout | 79.27% | 2 | 0 | 0.00% | 0.00% | 284,482 |
| CERT-RSI | 79.27% | 0 | 0 | — | 0.00% | 0 |

| CERT-RSI minus control | Transfer difference | 95% CI | Holm p | Regression count difference | Holm p |
|---|---:|---:|---:|---:|---:|
| Original | +0.00% | [-4.27%, +4.27%] | 1 | -1 | 1 |
| No-CSCV | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| No-EValue | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| Bonferroni | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| Naive Holdout | +0.00% | [-4.27%, +4.27%] | 1 | +0 | 1 |

Strictly above all five controls on transfer? No. An undefined acceptance-conditional regression rate is marked with a dash.

## DGM

| Policy | Transfer | Accepts | Regressions | Per accepted | Per round | Added cert tokens |
|---|---:|---:|---:|---:|---:|---:|
| Original | 79.27% | 0 | 0 | — | 0.00% | 0 |
| No-CSCV | 79.27% | 0 | 0 | — | 0.00% | 0 |
| No-EValue | 79.27% | 0 | 0 | — | 0.00% | 0 |
| Bonferroni | 79.27% | 0 | 0 | — | 0.00% | 0 |
| Naive Holdout | 79.27% | 0 | 0 | — | 0.00% | 0 |
| CERT-RSI | 79.27% | 0 | 0 | — | 0.00% | 0 |

| CERT-RSI minus control | Transfer difference | 95% CI | Holm p | Regression count difference | Holm p |
|---|---:|---:|---:|---:|---:|
| Original | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| No-CSCV | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| No-EValue | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| Bonferroni | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |
| Naive Holdout | +0.00% | [+0.00%, +0.00%] | 1 | +0 | 1 |

Strictly above all five controls on transfer? No. An undefined acceptance-conditional regression rate is marked with a dash.

## Inference

- Matching assumes identical task order across all policies and searchers.
- The pooled contrast gives equal weight to the four primary searchers and excludes DGM.
- Regression rates divide regressions by acceptances. Zero acceptances give an undefined rate.
- Regression tests compare counts over all rounds. The rate conditional on acceptance is descriptive.
- Holm adjustment is separate for the transfer and regression families.
- The question bootstrap conditions on one realized search. It does not estimate variation across search seeds.
- Adaptive edits share ancestry and rounds may be dependent. The paired round tests are exploratory even after Holm correction.

The [data file](metrics.json) contains unadjusted and adjusted statistics. Each single-seed record includes a conditional sign-swap diagnostic on the earliest scheduled certification pair if one exists. It holds the edit fixed and cannot estimate a population error rate for adaptive search.
