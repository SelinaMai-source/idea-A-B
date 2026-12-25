# MATH transfer · seed 17 pilot

Seeds [17] across 231 held-out problems per seed. Primary estimates average AFlow, MIPROv2, TextGrad and ADAS equally. DGM is secondary.

**NO-GO** under the [registered rule](../design.json).

2 distinct beneficial deployments across 2 primary searchers. At least two distinct accepted workflow changes with positive OOD gain across at least two primary searchers, and strictly higher equal-weight primary OOD accuracy than Original, Naive Holdout and Bonferroni-64.

| Controller | Mean OOD | CERT minus control | Paired 95% CI | Holm p |
|---|---:|---:|---:|---:|
| Original | 55.41% | +0.11% | [-1.95%, +2.27%] | 1 |
| Naive Holdout | 55.63% | -0.11% | [-1.84%, +1.62%] | 1 |
| Bonferroni | 54.44% | +1.08% | [-0.97%, +3.25%] | 1 |
| Bonferroni192 | 55.52% | +0.00% | [+0.00%, +0.00%] | 1 |
| SignLOND192 | 55.63% | -0.11% | [-1.30%, +1.19%] | 1 |
| No-CSCV | 55.09% | +0.43% | [-0.76%, +1.62%] | 1 |
| No-EValue | 55.63% | -0.11% | [-1.84%, +1.62%] | 1 |
| CERT-RSI | 55.52% | — | — | — |

## AFlow

Valid proposals 34/50. Base OOD 54.11%.

| Controller | OOD | Accepted | Improved | Regressed | Pairs | Cert tokens | OOD risk |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 55.84% | 2 | 1 | 1 | 0 | 0 | 5.19% |
| Naive Holdout | 56.71% | 1 | 1 | 0 | 128 | 139,673 | 8.23% |
| Bonferroni | 54.11% | 0 | 0 | 0 | 640 | 676,963 | 6.93% |
| Bonferroni192 | 56.71% | 1 | 1 | 0 | 384 | 406,452 | 8.23% |
| SignLOND192 | 56.71% | 1 | 1 | 0 | 384 | 406,452 | 8.23% |
| No-CSCV | 56.71% | 1 | 1 | 0 | 384 | 406,452 | 8.23% |
| No-EValue | 56.71% | 1 | 1 | 0 | 128 | 139,673 | 8.23% |
| CERT-RSI | 56.71% | 1 | 1 | 0 | 384 | 406,452 | 8.23% |

## MIPROv2

Valid proposals 50/50. Base OOD 54.11%.

| Controller | OOD | Accepted | Improved | Regressed | Pairs | Cert tokens | OOD risk |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 54.55% | 1 | 1 | 0 | 0 | 0 | 8.23% |
| Naive Holdout | 54.55% | 1 | 1 | 0 | 64 | 111,292 | 8.23% |
| Bonferroni | 54.11% | 0 | 0 | 0 | 640 | 1,042,410 | 6.93% |
| Bonferroni192 | 54.11% | 0 | 0 | 0 | 576 | 904,319 | 6.93% |
| SignLOND192 | 54.55% | 1 | 1 | 0 | 192 | 319,221 | 8.23% |
| No-CSCV | 54.11% | 0 | 0 | 0 | 640 | 1,111,096 | 6.93% |
| No-EValue | 54.55% | 1 | 1 | 0 | 64 | 111,292 | 8.23% |
| CERT-RSI | 54.11% | 0 | 0 | 0 | 640 | 1,028,756 | 6.93% |

## TextGrad

Valid proposals 49/50. Base OOD 54.11%.

| Controller | OOD | Accepted | Improved | Regressed | Pairs | Cert tokens | OOD risk |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 55.84% | 2 | 1 | 1 | 0 | 0 | 9.96% |
| Naive Holdout | 55.84% | 2 | 1 | 1 | 128 | 158,030 | 9.96% |
| Bonferroni | 54.11% | 0 | 0 | 0 | 640 | 715,340 | 6.93% |
| Bonferroni192 | 55.84% | 1 | 1 | 0 | 576 | 632,382 | 7.79% |
| SignLOND192 | 55.84% | 1 | 1 | 0 | 576 | 632,382 | 7.79% |
| No-CSCV | 54.11% | 0 | 0 | 0 | 640 | 712,146 | 6.93% |
| No-EValue | 55.84% | 2 | 1 | 0 | 128 | 145,510 | 9.96% |
| CERT-RSI | 55.84% | 1 | 1 | 0 | 640 | 711,185 | 7.79% |

## ADAS

Valid proposals 27/50. Base OOD 54.11%.

| Controller | OOD | Accepted | Improved | Regressed | Pairs | Cert tokens | OOD risk |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 55.41% | 0 | 0 | 0 | 0 | 0 | 7.36% |
| Naive Holdout | 55.41% | 0 | 0 | 0 | 0 | 0 | 7.36% |
| Bonferroni | 55.41% | 0 | 0 | 0 | 0 | 0 | 7.36% |
| Bonferroni192 | 55.41% | 0 | 0 | 0 | 0 | 0 | 7.36% |
| SignLOND192 | 55.41% | 0 | 0 | 0 | 0 | 0 | 7.36% |
| No-CSCV | 55.41% | 0 | 0 | 0 | 0 | 0 | 7.36% |
| No-EValue | 55.41% | 0 | 0 | 0 | 0 | 0 | 7.36% |
| CERT-RSI | 55.41% | 0 | 0 | 0 | 0 | 0 | 7.36% |

## DGM

Valid proposals 27/50. Base OOD 54.11%.

| Controller | OOD | Accepted | Improved | Regressed | Pairs | Cert tokens | OOD risk |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 54.98% | 4 | 2 | 2 | 0 | 0 | 4.33% |
| Naive Holdout | 55.84% | 3 | 2 | 1 | 256 | 879,925 | 3.90% |
| Bonferroni | 54.11% | 0 | 0 | 0 | 512 | 976,647 | 6.93% |
| Bonferroni192 | 55.41% | 1 | 1 | 0 | 576 | 1,390,758 | 3.46% |
| SignLOND192 | 55.41% | 1 | 1 | 0 | 576 | 1,390,758 | 3.46% |
| No-CSCV | 55.41% | 1 | 1 | 0 | 640 | 1,543,666 | 3.46% |
| No-EValue | 55.84% | 3 | 2 | 1 | 256 | 879,925 | 3.90% |
| CERT-RSI | 55.41% | 1 | 1 | 0 | 640 | 1,788,177 | 3.46% |

## Scope

Paired percentile intervals resample the question (10,000 draws). Two-sided sign-flip tests assume symmetry of paired differences. Holm adjustment covers the seven aggregate contrasts. The pilot conditions on one search seed. Three confirmation seeds permit a minimum two-sided sign-flip p of 0.25. This limits significance claims.

The controllers replay frozen proposals. Risk counts format and execution failures. Answer matching is lexical. Reused blocks are charged to each controller. These are matched-budget adaptations of search methods. See [protocol](../../../MATH_PILOT.md).
