# Reproduction protocol for 12.12_v5

This branch starts from [407c5f7](https://github.com/SelinaMai-source/idea-A-B/commit/407c5f7507af3e9eb5bef15276b62467a929597f) in a separate worktree. The v4 measurements below motivate hypotheses. All v5 outcomes require a successful handoff and the corresponding published seed records.

## What the earlier measurements support

| Study | Evidence at the branch point | Question tested in v5 |
|---|---|---|
| [03](03_NG_CVaR_SI/results/metrics_v4.json) | Final development setting, seed 17. Certified Dual-Tail RSI averaged 8.631667 cost and −18.362095 return. Greedy Uncertified RSI reached 60.401667 and −1.123767. PPO-Lagrangian reached 24.983333 and −4.058144. The full controller still failed individual checks. | Can state-dependent recovery retain reward under noise while controlling physical costs across settings? |
| [10](10_LC_NBA/results/metrics_v4.json) | Final development setting, seed 17. Base cost was 0.130814. Six alternatives spanned 0.165419 to 0.209970, while the full selection matched Base. Welfare across all methods ranged from 0.654448 to 0.655498. | Does projecting realized adapter updates help before selection, and do opposing preferences separate feasible selectors? |
| [11](11_CERT_RSI/results/metrics_v4.json) | On development, Fixed ReAct and the certified planner each scored 0.2500 against Greedy at 0.4167. The full method accepted zero edits in each setting. Its second proposal finished at 147.306 evidence units against a cutoff of 180. The third had instability 0.50. | Can more paired observations and an exact crossing threshold allow two distinct improvements and improve unseen transfer? |
| [05](05_A_DOS/results/metrics_v4.json) | The original gate passed. Across 500 locked trials there were 168 triggers, 155 substitutions and 148 substitutions in blockage windows. Delivery gain averaged 0.000 with seed SD 0.020. Fixed-Threshold averaged 0.018. | Do multi-step interventions chosen by predicted treatment effects increase paired deliveries with limited loss of partner work? |

These contrasts alone cannot identify the cause of the performance differences. The v5 splits are locked within this protocol. Earlier studies informed the design and may reuse data, named tasks and seed values.

## Registered studies in execution order

1. [Safe-Shield-RSI](03_NG_CVaR_SI/config_v5.yaml) runs the full task-by-noise panel on CPU. The [implementation](suite5/shield.py) gives the bounded-cost argument, separates a pilot search from independent confirmation and records inconclusive or failed checks. An empirical confidence bound on a mean has no per-trajectory guarantee. Calibration and confirmation episodes are additional to the declared training budget.
2. [CERT-RSI-v5](11_CERT_RSI/config_v5.yaml) uses [finite-horizon sequential certification](11_CERT_RSI/method_v5.py) and disjoint [family splits](11_CERT_RSI/env_v5.py). A fixed mixture of four nonnegative products starts at one. For bounded paired success differences with nonpositive conditional mean, every component is a supermartingale. For binary outcomes, ties leave all products unchanged. At a discordance the conditional chance of winning is at most one half under this null. Counting fair-sign paths that cross by step 128 gives integer cutoffs of 145 in development and 288 for locked runs after adjustment for round count and three settings. This bound covers arbitrary stopping up through the registered horizon, subject to the conditional null for each observation. No data-dependent extension is allowed. A separate symmetric block check uses only the fit panel. Every accepted full edit must increase measured paired success and avoid increasing either domain's observed risk.

   The official valid_train pool has 200 games overall. We partition the official training pool in advance, using nonoverlapping fit and certification games across development settings and a disjoint locked pool. Each round uses 16 fit games and 64 certification games, paired with kitchen episodes. All three reserved families are excluded from both pools. Development measures the cooling family in valid_seen, and the locked evaluation covers only the heating and light families in valid_unseen. The two kitchen transfer layouts also differ. This isolation is relative to the v5 planner, since earlier studies may have seen some data, and kitchen partner cloning uses layout demonstrations. A greedy transfer reversal is an empirical question. The test stays locked unless development confirms at least two effective rewrites, active mechanisms and the registered strict comparisons.
3. [CATE-DOS](05_A_DOS/config_v5.yaml) pairs simulated Overcooked-AI trajectories with shared behavioral draws. A single intervention has ten actions for every active comparison. The estimator uses treatment outcomes on fitted trajectories. Recorded Overcooked and MELD streams support timing diagnostics only. The empirical stopping comparison has a finite-sample dual diagnostic.
4. [NullSpace-LC-NBA](10_LC_NBA/config_v5.yaml) uses local Qwen2.5-7B-Instruct, PKU-SafeRLHF, PRISM, HelpSteer2, XSTest and OR-Bench data. The [ArmoRM model card](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1) specifies the attribute indices. Four constructed profiles are preference proxies. Reranking and welfare share a scorer, which can favor the optimized selector. The independent Beaver audit applies only to locked safety outcomes. Orthogonality is checked on the realized parameter change and is local to the fitted basis. The unfiltered risk check is separate from candidate filtering.

## Handoff and restart

Run `bash test_v5.sh` from `workdir_v5` for CPU tests. Run `bash run_v5_parallel.sh` to start or resume the detached supervisor and its overlap watcher. Run `bash run_v5_parallel.sh status` to inspect both the queue and device activity. Logs, checkpoints, receipts and local evaluation vectors live in sibling directory `v5/`. The worktree shares the existing `v2/env/ml` interpreter and read-only model inputs. The launch environment uses Python 3.12.3, PyTorch 2.5.1, NumPy 2.1.3, SciPy 1.15.3, Transformers 4.51.3, PEFT 0.15.2, bitsandbytes 0.45.5 and Overcooked-AI 2.0.0. Native task dependencies come from the prior installation. Network model downloads are disabled.

The v4 handoff requires a successful final status, a released supervisor lock, eight matching committed measurements, the committed 08 skip linked to the exact 15 result, three root documents and a matching remote v4 head. The waiting process and study 03 have CUDA hidden.

Keep the GPU working whenever an eligible experiment is ready. While 03 runs on CPU, the watcher can run the registered seed-17 development panel for 11 under the same exclusive GPU lock used by the main queue. It checks the live CPU supervisor and release record, free storage and at least 22,000 MiB of free GPU memory. It finishes the current development round if 03 publishes during that round. The main supervisor then takes the lock and revalidates cached decisions. Only the main supervisor can freeze settings, open tests or publish, in order 03 → 11 → 05 → 10. A failed development gate is reported and leaves that test locked.

A separate low-priority CPU process can prepare kitchen partners for the four development layouts in 11, then the five behavior clones and 440 paired simulation records for the 05 development panel. Each study has its own source-specific staging directory. Only completed cache files are linked into the matching run, without overwriting existing files. This process performs no evaluation or selection. The helpers live outside the registered experiment sources. Their logs are `v5/logs/watch.log`, `overlap.log` and `prepare05.log` alongside `queue.log`. Reissuing the parallel launcher after a host restart reuses local receipts and checkpoints. Each worker has bounded retries or falls back to the main queue.

## Study 11 amendment during development

The experiment owner requested this resource decision after reviewing [generation 1 and the incomplete generation 2 fit evidence](11_CERT_RSI/results/interim_v5/README.md), before observing transfer. Complete generation 3 and the original development transfer evaluation on cooling and `counter_circuit`. If revision 0 fails, skip revisions 1 and 2, retain the failed checks, keep test locked, publish the development evidence, then continue to 05 and 10. If it passes, the original freeze and test procedure applies. The candidates, environments, thresholds and gate checks remain unchanged.

The first two CERT-RSI decisions are now available. Both generations proposed the same three edits and certified the same candidate on separate samples. Each row summarizes 64 matched trials per domain. Positive changes in risk indicate more repeated actions. These measurements precede transfer.

| Generation | Candidate | ALFWorld success change (pp) | ALFWorld risk change (pp) | Kitchen success change (pp) | First E-value crossing | CSCV instability | Decision |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `[1, 0, 0]` | -4.69 | +3.07 | +90.62 | 36/128 | 0.00 | Rejected |
| 2 | `[1, 0, 0]` | -1.56 | +1.77 | +98.44 | 28/128 | 0.00 | Rejected |

The amendment applies to seed 17 and source `9d16ac352c6be2238497` only. Use `bash run_v5_parallel.sh` for all restarts. The old `run_v5.sh` is part of the frozen source and would still request all revisions on failure. The supervisor uses `ops.v5_rev0` to verify the completed transfer panel and the explicit skip decision. The original public verifier expects three settings after ordinary failures. Use `source env_v5.sh` and `python -m ops.v5_rev0 verify 11` once the report is available. This verifier also accepts standard releases, and the summary uses the same checks.

## Decisions and statistical scope

The development panel starts at seed 17. Two additional registered settings are available after failure except under the study 11 amendment above. A failed prerequisite may end development immediately. Each active mechanism, all registered constraints and zero reversals against ablations on gate metrics are required. The first passing setting freezes the source digest, development receipt and seed panel. Stages 03, 11 and 05 use 42, 123, 2026, 777 and 999. Stage 10 uses 42, 123 and 2026. No test result feeds back into setting selection.

For 03, 11 and 05, two-sided paired t tests and 95% t intervals use training seeds as replicates. Exact sign flips provide sensitivity checks. For 10, aligned prompt differences are averaged over fitted seeds. Resampling whole users or independent prompt clusters 10,000 times gives pointwise percentile intervals. A paired cluster sign test uses 10,000 random sign assignments. These estimates condition on the three trained seeds. Holm correction spans all registered metric–comparator pairs in each study. The final evidence screen also corrects across all primary contrasts, treating unavailable tests as p = 1.

Each published report is regenerated from its JSON and checked against the seed records before push. Public verification uses `source env_v5.sh` and `python -m ops.v5_rev0 verify 03` with the appropriate stage codes. Full clustered inference is recomputed locally from restricted observation vectors. The public record omits those vectors, participant identifiers, raw model responses and model weights. Results include the failed checks even when aggregated point estimates appear favorable. The supervisor publishes the cross-study summary and verdict only after the four reports have verified.

## Release and review

The v4 supervisor records 08 as skipped after publishing 15. The recorded results for retired 12, 13 and 14 remain available. The v5 supervisor publishes 03, 11, 05 and 10 in order. It emits a review link for 03 and 10 immediately after each remote commit is verified, including when a failed development gate leaves the test locked. The status command shows these entries from the local review directory.

## Publication records

### 03 · Safe-Shield-RSI

[Dev only](03_NG_CVaR_SI/REPORT_v5.md) · Source `2ce6166c6fb3c06fa22c` · Metrics SHA-256 `aa59a6302dccdf31dc45ae9b459545e4911f6f9bc110095f6a5453ba8855ac8d`
