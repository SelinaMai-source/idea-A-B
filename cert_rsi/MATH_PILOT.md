# Independent MATH decision pilot

This study tests whether a certification wrapper can accept beneficial edits and improve transfer. It follows the [CPU power study](POWER.md). The earlier MBPP seed 17 failed its original expansion criterion. That record, its stop file and the original confirmatory path remain unchanged. No new MBPP search or earlier research queue is scheduled here.

## Decision fixed before inference

[design.json](results/math_pilot/design.json) records source hashes, data checksums, ordered task hashes, all controller names and the rule. Seed 17 is the only decision run. Four primary searches (AFlow, MIPROv2, TextGrad, ADAS) receive equal weight. The DGM archive is secondary, as in the prior study.

A **Go** requires both conditions.

1. At least two different accepted incumbent-to-candidate transitions increase the number of correct transfer answers. At least two primary searchers must contribute. Count a shared transition only once.
2. The macro-average endpoint solve rate on the pilot OOD split strictly exceeds each of Original, Naive Holdout and the legacy Bonferroni-64 controller. A tie fails. No searcher is removed for a weak candidate pool.

A completed **No-Go** closes the queue with no tuning, repeat seed, expansion or changes to the gate. Operational errors preserve progress without producing a scientific verdict. **Go** starts seeds 42, 123 and 2026 under the same code and settings. All three search and certification histories are locked before confirmation scoring. The pilot is excluded from confirmation estimates. Go is a resource decision and carries no significance claim.

## Data and execution

- Use the five pinned MATH source shards. The private loader retains 3,815 unique scorable training prompts in algebra, prealgebra and number theory. Counts and the three excluded IDs appear in the design file. Each seed gets 64 fixed fit tasks and 640 separate certification tasks. No training task is shared between seeds.
- Of 693 counting and probability and geometry test questions at levels 3–5, 231 are reserved for the development decision and 462 for confirmation. Within each of the six strata, sort by the SHA-256 digest of the JSON pair containing the salt `math-go-v1` and the ID. Select one third using largest-remainder stratum quotas. Only manifests are checked in preflight. No OOD model evaluations occur until all relevant deployment paths are frozen.
- Run local Qwen2.5-7B-Instruct BF16 with greedy execution, up to five calls per workflow and 1,024 new tokens per call across all arms. The larger MATH limit allows derivations. The separate TextGrad optimizer allows 1,536 tokens in each of its backward and update stages. The public records include counts of truncations and updates requested. Old cached proposals cannot enter this run.
- Use the existing matched-budget [search adapters](README.md), ten rounds of five slots. All controllers receive the same search proposals and start from the same initial incumbent within each searcher. ADAS has additional initial graphs. Every deployment uses fit and its own sequential stream. Replay estimates the effects of accepting or rejecting frozen proposals. A different deployed parent could change an online search trajectory.
- The restricted execution environment and existing normalized answer matcher remain in force. The solver cannot call an external symbolic checker. String matching may miss equivalent expressions. Report truncation, runtime and format failures separately from ordinary incorrect answers. Store private task content and generated workflows outside Git. Publish summarized decisions, costs and paired transfer indicators.

## Certification budget and comparisons

Use the [power study definitions](POWER.md) and the [implemented rules](pilot_rules.py). The full controller selects up to one positive fit edit per round with paired bootstrap score at least 0.80. It tracks rejected programs and breaks ties by fit gain and ID. Token use is measured. There is no multiplier veto.

Each method and controller has a logical budget of ten ordered 64-task blocks. Unopened blocks remain available. Opened blocks never return to the same path. A cache hit is charged as a full comparison on both sides. Skip without spending alpha when no candidate qualifies. The e-LOND efficacy spending weights are 40, 16 and eight copies of 3, divided by 80. Count only previous joint deployments for credit. The first threshold is 40. Monitor all paired prefixes, check positive gain and the simultaneous new-adverse bound at each block, stop at the first joint success or nonpositive net gain, and cap at 192. Risk tolerance is 0.10, using a separate budget of 0.005 divided over three looks. These statistical interpretations require conditional null and sampling assumptions. They do not guarantee OOD gains.

The other paths are Original, Naive Holdout (positive paired mean on 64), Bonferroni (one-sided fixed sign test on 64 at 0.005), Bonferroni192 and SignLOND192 (same fit screen, fixed endpoint and risk test), No-CSCV (highest positive fit gain with the same sequential test) and No-EValue (bootstrap screen with empirical acceptance on 64). The two 192-question controls skip when fewer than three fresh blocks remain. They are reported regardless of the decision.

Use 10,000 paired percentile bootstrap draws over problems for the pilot, then over seeds for confirmation. Seven two-sided macro sign-flip contrasts against CERT-RSI are Holm adjusted together. With three confirmation seeds the smallest attainable two-sided p-value is 0.25. Report the interval and individual seed results, including reversals and ties. A zero-acceptance path cannot demonstrate productive editing.

## Queue and recovery

Run from the registered `icml27_cert_rsi_fair` worktree on the experiment host.

```bash
bash run_math_pilot.sh preflight
bash run_math_pilot.sh start
bash run_math_pilot.sh status
```

The launcher creates a detached watcher with a private lock. It observes ACL locks without opening them for writes. It waits for all competing GPU processes and queue locks to clear, at least 22,528 MiB free memory and 90 seconds of quiet. It then acquires the shared GPU lock and rechecks. If another queue starts, it yields only its own children. The private directory is `../cert_math_pilot`. Read `watch.json` and `logs/{watch,queue,gpu}.log` there. Reissue `start` after a host restart. The watcher skips completed studies and resumes from frozen proposals, cached model calls and completed batches. It never removes a manual stop file. Each frozen searcher, each seed and the final report are pushed incrementally to the study branch.
