# BASC-v3 development log

The original protocol is in commit 369785f. A failed engineering launch found that static COLE snapshots received a 121-dimensional actor instead of the 105-dimensional board network. Projecting out the always-zero context reproduced its logits. The slack learner was also differentiated from PG using advantage-weighted imitation before the complete restart. No outcome from the failed run was used. Commit 4386fb0 fixes the three candidate configurations before stage 1 completed. Each development round uses all five seeds and the identical six-baseline panel. The high-cost requirement is strict. Zero-cost ties with ablations are allowed.

| Round | Context gain | IC steps | 0.6 points / E5 | 1.0 points / E5 | Misses 0.6 /18 | Misses 1.0 /18 | Misses 0 /6 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1.0 | 80 | 663.127 / 5.2133 | 652.740 / 5.2333 | 9 | 6 | 4 |
| 1 | 4.0 | 80 | 622.093 / 4.9333 | 624.927 / 5.0267 | 16 | 12 | 6 |
| 2 | 4.0 | 200 | 619.360 / 4.9067 | 616.807 / 5.0000 | 17 | 14 | 6 |

## Round 0

Start with unit gain and an 80-step behavioral yield window.

The full model averages a context norm of 1.79475, a public threshold prediction of 0.52766 and an IC debit of 2.34784 per training chain. The gate recorded 19 failed inequalities. See [all comparisons](dev_r0_decision_v3.json).

## Round 1

Test whether a stronger recurrent input helps the warm-start actor use history. Raise the context gain from one to four, leaving the Markov control unchanged.

The full model averages a context norm of 6.29366, a public threshold prediction of 0.52083 and an IC debit of 2.37893 per training chain. The gate recorded 34 failed inequalities. See [all comparisons](dev_r1_decision_v3.json).

## Round 2

Test whether short, sparse exposure windows mismeasure contribution. Extend IC accounting from 80 to 200 steps, keeping the 40-step filter and the total penalty weight fixed. The IC-free control is unchanged.

The full model averages a context norm of 6.32480, a public threshold prediction of 0.52137 and an IC debit of 1.35063 per training chain. The gate recorded 37 failed inequalities. See [all comparisons](dev_r2_decision_v3.json).

No development round passed. The locked split remains unopened. The report uses the final predeclared round, including all of its failures.
