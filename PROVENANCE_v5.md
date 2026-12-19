# Reproduction protocol for 12.12_v5

This branch starts from [407c5f7](https://github.com/SelinaMai-source/idea-A-B/commit/407c5f7507af3e9eb5bef15276b62467a929597f) in a separate worktree. The v4 measurements below motivate hypotheses. All v5 outcomes require a successful handoff and the corresponding published seed records.

## What the earlier measurements support

| Study | Evidence at the branch point | Question tested in v5 |
|---|---|---|
| [03](03_NG_CVaR_SI/results/metrics_v4.json) | Final development setting, seed 17. Certified Dual-Tail RSI averaged 8.631667 cost and −18.362095 return. Greedy Uncertified RSI reached 60.401667 and −1.123767. PPO-Lagrangian reached 24.983333 and −4.058144. The full controller still failed individual checks. | Can state-dependent recovery retain reward under noise while controlling physical costs across settings? |
| [10](10_LC_NBA/results/metrics_v4.json) | Final development setting, seed 17. Base cost was 0.130814. Six alternatives spanned 0.165419 to 0.209970, while the full selection matched Base. Welfare across all methods ranged from 0.654448 to 0.655498. | Does projecting realized adapter updates help before selection, and do opposing preferences separate feasible selectors? |
| [05](05_A_DOS/results/metrics_v4.json) | The original gate passed. Across 500 locked trials there were 168 triggers, 155 substitutions and 148 substitutions in blockage windows. Delivery gain averaged 0.000 with seed SD 0.020. Fixed-Threshold averaged 0.018. | Do multi-step interventions chosen by predicted treatment effects increase paired deliveries with limited loss of partner work? |

These contrasts alone cannot identify the cause of the performance differences. The v5 splits are locked within this protocol. Earlier studies informed the design and may reuse data, named tasks and seed values.

## Registered studies in execution order

1. [Safe-Shield-RSI](03_NG_CVaR_SI/config_v5.yaml) runs the full task-by-noise panel on CPU. The [implementation](suite5/shield.py) gives the bounded-cost argument, separates a pilot search from independent confirmation and records inconclusive or failed checks. An empirical confidence bound on a mean has no per-trajectory guarantee. Calibration and confirmation episodes are additional to the declared training budget.
2. [NullSpace-LC-NBA](10_LC_NBA/config_v5.yaml) uses local Qwen2.5-7B-Instruct, PKU-SafeRLHF, PRISM, HelpSteer2, XSTest and OR-Bench data. The [ArmoRM model card](https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1) specifies the attribute indices. Four constructed profiles are preference proxies. Reranking and welfare share a scorer, which can favor the optimized selector. The independent Beaver audit applies only to locked safety outcomes. Orthogonality is checked on the realized parameter change and is local to the fitted basis. The unfiltered risk check is separate from candidate filtering.
3. [CATE-DOS](05_A_DOS/config_v5.yaml) pairs simulated Overcooked-AI trajectories with shared behavioral draws. A single intervention has ten actions for every active comparison. The estimator uses treatment outcomes on fitted trajectories. Recorded Overcooked and MELD streams support timing diagnostics only. The empirical stopping comparison has a finite-sample dual diagnostic.

## Handoff and restart

Run `bash test_v5.sh` from `workdir_v5` for CPU tests. Run `bash run_v5.sh` to start or resume one detached supervisor and `bash run_v5.sh status` to inspect it. Logs, checkpoints, receipts and local evaluation vectors live in sibling directory `v5/`. The worktree shares the existing `v2/env/ml` interpreter and read-only model inputs. The launch environment uses Python 3.12.3, PyTorch 2.5.1, NumPy 2.1.3, SciPy 1.15.3, Transformers 4.51.3, PEFT 0.15.2, bitsandbytes 0.45.5 and Overcooked-AI 2.0.0. Native task dependencies come from the prior installation. Network model downloads are disabled.

The waiting process has empty CUDA visibility. A failed or incomplete predecessor leaves it idle. The handoff requires a successful final v4 status, a released v4 supervisor lock, nine matching committed measurements, three root documents and a matching remote v4 head. The supervisor then takes the shared device lock. Only stages 10 and 05 receive device visibility. Each stage must complete publication before the next starts. Recoverable execution failures receive bounded retries. Reissuing the launcher after a host restart resumes from local receipts. A scientific failure is a reportable outcome. It leaves that test locked and permits the next study to proceed.

## Decisions and statistical scope

The development panel starts at seed 17. Two additional registered settings are available after failure. A failed prerequisite may end development immediately. Each active mechanism, all registered constraints and zero reversals against ablations on gate metrics are required. The first passing setting freezes the source digest, development receipt and seed panel. Stages 03 and 05 use 42, 123, 2026, 777 and 999. Stage 10 uses 42, 123 and 2026. No test result feeds back into setting selection.

For 03 and 05, two-sided paired t tests and 95% t intervals use training seeds as replicates. Exact sign flips provide sensitivity checks. For 10, aligned prompt differences are averaged over fitted seeds. Resampling whole users or independent prompt clusters 10,000 times gives pointwise percentile intervals. A paired cluster sign test uses 10,000 random sign assignments. These estimates condition on the three trained seeds. Holm correction spans all registered metric–comparator pairs in each study. The final evidence screen also corrects across all primary contrasts, treating unavailable tests as p = 1.

Each published report is regenerated from its JSON and checked against the seed records before push. Public verification uses `source env_v5.sh` and `python -m suite5.publish verify 03` with the appropriate stage codes. Full clustered inference is recomputed locally from restricted observation vectors. The public record omits those vectors, participant identifiers, raw model responses and model weights. Results include the failed checks even when aggregated point estimates appear favorable. The supervisor publishes the cross-study summary and verdict only after the three reports have verified.

## Publication records
