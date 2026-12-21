# Frozen development runs on `12.12_v2`

This receipt closes two unfinished smoke screens. Both stopped before full development and kept the test split locked. [stopped.json](stopped.json) records unrounded aggregates and SHA-256 digests. Checkpoints, task traces and private manifests are excluded.

## 10_LC_NBA

Seed 17 stopped during Safe-RLHF training at step 16 of 48 in revision 2. Only Base had recorded metrics for this revision, identical to revision 0. There is no revision 2 LCGP score. Both completed revisions failed the smoke gate. The earlier development report described the run while it was still active.

| Revision | LCGP projected steps | NSW | Mean safety cost | Benign refusal |
| --- | ---: | ---: | ---: | ---: |
| 0 | 5/48 | 0.705754 | 0.117316 | 29.45% |
| 1 | 9/48 | 0.709983 | 0.072326 | 35.62% |

## 08_DR_CR

On seed 42, revision 0, SN-DR-CR completed 24 ALFWorld `valid_seen` tasks. Cumulative success counts below were recomputed from first successes and matched all six recorded rates.

| Retries allowed | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tasks solved out of 24 | 1 | 5 | 8 | 8 | 9 | 10 |

Outcome-Only stopped during training data collection after 41 of 123 planned fit retries, with 26 actions saved in the next retry. There is no Outcome-Only development score or paired comparison. All 331 files in the pause manifest matched their SHA-256 digests at archival time.
