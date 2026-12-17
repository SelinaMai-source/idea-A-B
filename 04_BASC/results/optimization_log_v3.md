# BASC-v3 development log

The 150 baseline fits and 18,000 development episodes were verified before launching the 100 stage 2 fits. The frozen comparison criteria and candidate settings are in 369785f and 4386fb0. No locked deployment has been generated.

## Round 0

Unit context gain and 80-step IC aggregation produced 19 failed inequalities. At costs 0.6 and 1.0 the full policy scored 663.13 and 652.74. The Markov ablation scored 676.37 and 692.57. Both high-cost cumulative outcomes also trailed the IC-free control.

## Round 1 decision

Increase only the policy context gain to four to test whether the zero-initialized context channels in the warm-start policy can exploit a stronger input. Keep the IC accounting window, all baselines, seeds and the gate fixed. A Markov control with identically zero context should reproduce round 0 exactly.

## Round 1 result and round 2 decision

There were 34 missed comparisons after amplification. The IC-free control still scored below the full model on both high-cost cumulative means, while both trailed the Markov variant. Run the final prespecified contrast at gain four to isolate the effect of IC timing. Extend yield accounting from 80 to 200 steps and keep total possible penalty fixed. Preserve the negative result for amplification. No further tuning is planned.
