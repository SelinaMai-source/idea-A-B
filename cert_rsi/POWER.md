# Power study for a shared certification pool

This is an exploratory CPU calculation for designing the next development pilot. The [results](results/seed17/power_study/REPORT.md) and [simulation data](results/seed17/power_study/metrics.json) live beside the frozen study. The original [stage 2](results/seed17/phase2/REPORT.md) and its expansion rule still apply. No MATH or HumanEval outcome is read by this analysis.

## Observations and assumptions

The input consists of 89 valid proposal slots from five searchers, covering 88 distinct programs. Each comparison uses Base and the proposal's own ordered MBPP certification block. The 24 fit questions and ten disjoint blocks of 64 certification questions contain 664 distinct tasks. Candidate slots in the same round share questions. The rows describe slot-weighted frequencies and are dependent.

| Observed calibration | Slots | Unique cert questions | Wins | Losses | Ties | Mean change | New adverse |
|---|---:|---:|---:|---:|---:|---:|---:|
| Positive paired fit gain | 20 | 448 | 64 | 50 | 1,166 | +1.09 pp | 5/1,280 |
| All valid proposals | 89 | 640 | 311 | 795 | 4,590 | −8.50 pp | 366/5,696 |

The primary design conditions on positive fit gain without screening token or risk changes. For assumed absolute improvement $\delta$ and discordance probability $d$, use $P(W)=(d+\delta)/2$, $P(L)=(d-\delta)/2$ and $P(T)=1-d$. This requires $|\delta|\le d$. The primary $d=114/1280$. The higher-discordance sensitivity uses $1106/5696$ while keeping the primary adverse model. The all-slot stress test also changes the adverse model. These are **different hypothetical populations**. Neither the observed means nor the eight-point alternative estimate a future MATH effect.

A new adverse event requires a previously safe output and a new timeout, resource, formatting, restriction or workflow failure. Ordinary incorrect answers alone never count. Such events cannot be wins. We hold their marginal probability $r$ and their probability conditional on loss $h$ fixed as the mean effect changes. The probability conditional on a tie is $(r-hP(L))/(1-d)$. The primary model uses $r=5/1280$, $h=1/50$. The all-slot model uses $r=366/5696$, $h=153/795$. The risk-boundary stress uses $r=0.10$, primary $d,h$ and +8 pp efficacy.

## Screening and simulation unit

[Paired bootstrap](power_fit.py) integrates over all possible paired-resample win and loss counts. The score is the probability of a positive bootstrap margin plus half the probability of a tie. Require positive observed gain and score at least 0.80. Prefer the highest score, then larger net gain and then lexicographic ID. This is a resource-allocation heuristic. It has no independent Type-I error claim.

On the **real 24-question fit cache**, holding Base fixed and excluding both token and risk screens, strict four-block CSCV admits 6 of 20 positive slots. Bootstrap admits 12. With at most one choice per searcher per round, these count as 6 and 9 opportunities respectively. Among the 12 one-question gains the counts are 0 and 4. In any winning half of a +1 integer gain, the complement has gain at most zero, so old instability is at least 0.50. This diagnostic never substitutes 24-question measurements for a 64-question experiment.

- The first-candidate study conditions on a launch. It uses 100,000 independent sequences per profile and lift. Endpoint decisions include risk unless explicitly marked.
- The family study simulates 30,000 independent families per scenario. Each has ten hypothetical candidate opportunities, one per round, with independent 64-pair fit draws. In mixed families, five randomly located improvements have the same effect and the other five have zero effect. In the global null all ten have zero effect. Fit draws and certification are independent conditional on the effect. In the unscreened null all ten opportunities are eligible.
- The prefilter and potential certification sequences are shared across comparison arms within a replication. Each controller can spend at most 640 fresh paired observations. Only opened prefixes are charged. Under the assumed independent streams this gives the same law as drawing sequentially from a common pool. An adaptive deployment must never reuse opened questions even after rejection. A skipped proposal spends neither evidence budget nor questions.
- A real search can have multiple correlated proposals, repeated fit tasks, changing incumbents, different task difficulty and variable token costs. The family simulation isolates certification and allocation. It does not model the complete adaptive search. The 640-pair cap equalizes available questions. Realized consumption, optimizer tokens and latency can differ.

## Decisions and error targets

The [controller](power_design.py) retains the paired mixture from the [original evidence code](../11_CERT_RSI/method_v5.py). With wins $w$ and losses $l$, components are $(1+b)^w(1-b)^l$ for $b=(0.15,0.45,0.75,0.99)$, weighted by $(0.10,0.15,0.25,0.50)$. A conditionally nonpositive expected next difference under the null makes the process a nonnegative supermartingale. Track crossing after every pair, with exact integer comparisons. At block boundaries of 64 questions, deploy if evidence has crossed, cumulative wins exceed losses and the risk check passes. A successful deployment immediately releases unused blocks. The optional `-stop` arm also abandons an edit at a block boundary with nonpositive cumulative gain. No new trial starts without a fresh block.

| Label | Efficacy test | Allocation |
|---|---|---|
| Bonf64-original | Exact one-sided sign test at 64, no risk check | 0.005 per test |
| Bonf64/128/192 | Same test at a fixed endpoint with risk check | 0.005 per test |
| E149 | Legacy first crossing, 64 pairs maximum | Exact finite calibration at 0.005 |
| Spend | Sequential E process | Front-loaded spending without recycling |
| eLOND | Sequential E process | Front-loaded spending with discovery credit |
| SignLOND | Fixed endpoint sign test with conditional validity | Same discovery credit as eLOND |

The old threshold 149 is valid only for the 64-pair horizon. Eight clean wins give 148.1967, nine give 287.7939. The fixed sign test can pass with eight clean wins since $2^{-8}<0.005$. A running peak alone is not an e-value for e-BH. A first-crossing event is controlled here by the nonnegative supermartingale inequality.

Following the allocation idea of [Xu and Ramdas, AISTATS 2024](https://proceedings.mlr.press/v238/xu24a.html), index only launched tests by $j$ and set $\gamma=(0.50,0.20,0.0375,\ldots,0.0375)$ with eight equal tail weights. For $D$ prior **joint deployments**, use $a_j=0.05\gamma_j(1+D)$. The E threshold is $1/a_j$. The first is 40, the second is 100 after failure or 50 after success. From the third onward it is $533.33\ldots/(1+D)$. These weights are design choices. They do not guarantee thresholds between 20 and 40 throughout. The spending control omits the credit, giving the same chance of any false acceptance as e-LOND under the global null on matched streams.

For the separate risk check, allocate 0.005 per launched test divided by the number of planned block looks (one for fixed tests). At look $n$ with $k$ new adverse events require $P(\mathrm{Bin}(n,0.10)\le k)$ no larger than that look's allocation. This is a one-sided Clopper–Pearson inversion with a union bound over looks, valid under conditionally IID Bernoulli adverse indicators. It controls the chance of any deployment at the unsafe boundary over ten tests by 0.05, even with early stopping. The risk-boundary scenario treats equality as unsafe for the test. The efficacy FDR and risk familywise bound are separate error targets.

For clarity, if a null efficacy test has conditional deployment probability at most $a_j$, a false deployment contributes at most $1/(1+D)$ to the final false discovery proportion. Conditional expectation and summation give efficacy FDR at most $0.05\sum_j\gamma_j=0.05$. The fixed sign comparator requires conditionally valid fixed-time sign p-values and no early peeking. The spending-only arm controls efficacy FWER by a union bound. No joint 5% guarantee for the union of both kinds of error is asserted. Guarantees for the controller require the specified conditional assumptions, fresh streams and precommitted decisions. Neither the finite benchmark nor a simulation establishes those assumptions in real deployments.

## Validation and reproduction

The efficacy-only recursion conditions on the binomial discordance count and propagates surviving win counts until the first boundary hit. Simulation estimates are checked against that independent recursion. The JSON includes Wilson intervals for binary outcomes and Monte Carlo standard errors for mixed-family FDR and power. These describe simulation error conditional on the model and exclude uncertainty in estimating $d,r,h$ and any cross-task shift.

Using the project CPU environment at the repository root, the public check below reproduces the simulation from released counts and checks all output fields. The private calibration command is `python -m cert_rsi.power_study` and requires the original local MBPP cache. It fails on missing task panels and cannot start inference.

```bash
python -m cert_rsi.power_study --verify-public
python -m cert_rsi.power_report
python -m unittest discover -s tests -p 'test_cert_power*.py'
```
