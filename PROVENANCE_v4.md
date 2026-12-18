# Embodied recursive improvement · v4

The isolated worktree starts at `4444ceb64aeb4092a9b324f428f7eed750f468bb` on `12.12_v3`. This document describes the registered protocol. Each completed study appends a report link, source key and SHA-256 digest below. Only appended records establish outcomes. Earlier reports inherited from other versions retain their original scope.

## Execution and recovery

The supervisor in [run_v4.sh](run_v4.sh) starts detached under nohup. Its waiting process has no visible CUDA device. It waits for the v3 supervisor lock to be free and verifies the v3 remote head and published metrics for 03, 05 and 10. A completed v3 queue also requires the 08 metrics and comparison documents. The operator authorized an earlier handoff after a verified pause of 08 during development. This path checks the committed [interim record](08_DR_CR/results/interim_v3.json), local pause receipt, checkpoint and manifest digests, and locked test status. The final comparison excludes this incomplete v3 study from inference and ranking. The handoff merges the verified predecessor into v4 and confirms the remote head before requesting the shared device lock.

The v4 order is **03 → 05 → 10 → 11 → 12 → 13 → 14 → 15 → 08**. The 04 and 06 directories remain frozen. Each successor requires a checked, pushed receipt. The final comparison runs last. An infrastructure failure retries the same configuration up to five times and then stops the worker. It cannot authorize another setting. A stalled predecessor leaves the handoff waiting.

On this host use the following commands from the v4 worktree.

```bash
cd /root/autodl-tmp/workdir_v4
bash test_v4.sh
bash run_v4.sh status
bash run_v4.sh
```

The last command starts or resumes, with a lock against duplicate launches. The supervisor survives a disconnected terminal. After machine shutdown, restart the relevant supervisors in their respective worktrees. Generation snapshots, optimizer states where applicable, cached embeddings, model outputs and replayable action traces live under the versioned local stores. A restart can repeat the unfinished unit. The controller and curriculum save per generation, alignment saves per round, and the language agents reuse completed responses and environment steps. The CPU suite exercises the protocol in temporary directories with a local Git remote. Native checks exercise the final 32 control steps and replay historical kitchen decisions on CPU. The prelaunch tests need the read-only v3 development caches for studies 05 and 10. Test fixtures never enter experiment records.

## Decisions and inference

Seed 17 runs before any test seed. The configuration fixes an initial setting and at most two development revisions. Every required mechanism must activate, every explicit constraint must hold, and no omission may outperform the full policy on any listed gate metric. Equality is permitted and does not establish necessity. Failed prerequisites stop the study immediately. A final development failure keeps the corresponding test closed and publishes the failure. The source key and approved development record bind all test seeds. Inspect the optimization log for the actual settings used.

Studies 03, 05, 13 and 14 use 42, 123, 2026, 777 and 999 for learned controllers or stopping policies. The large frozen encoders and fixed proposers in 05 and 13 are shared components. Studies 10, 08, 11, 12 and 15 use 42, 123 and 2026. The latter condition on the three trained or sampled seeds, average paired contrasts across seeds and resample entire user or task clusters 10,000 times. Multi-environment task pairs stay together. Paired cluster sign permutations supply p-values. Five-seed evaluations report paired t intervals, paired tests and an exact sign-flip sensitivity check. Small seed counts limit precision.

Holm adjustment covers the complete within-study family of method by metric contrasts. A second adjustment in the final comparison covers primary reference contrasts across completed locked studies. Each study reports its own strongest measured control. Cross-version differences in task panels, selection procedures and measurement units preclude a pooled effect estimate. The final ranking admits up to three candidates that pass every locked check and both adjusted primary tests. It can legitimately be empty.

## Registered experiments

| Study and configuration | Design and limits |
|---|---|
| [03 · recursive control](03_NG_CVaR_SI/config_v4.yaml) | Native Safety-Gymnasium physical costs remain untouched by the reward filter. Each method receives 100,000 training steps on development and 150,000 on locked evaluation per task, noise setting and seed. Certification and final evaluation use separate interactions. Rejections consume training steps even when model state rolls back. Successive proposals adapt both tail sizes, a robust cutoff and PID gains. One unused reset separates fitting and certification. The empirical mean and upper 5% costs must each be at most 25. Rolling safety and performance use five-episode windows. A rejected proposal leaves the last accepted state intact. Finite samples cannot prove deployment safety. |
| [05 · optimal stopping](05_A_DOS/config_v4.yaml) | Official Overcooked-AI 2.0.0 plus Overcooked and MELD logs. Each layout uses the median of the best blocked-window stopping margins per blocked calibration episode to estimate a nonnegative bias. Only observed blockages receive this adjustment. Evaluation requires an actual action change during blockage. A matched one-action change represents temporary friction. Lost partner work is retained with decay across calibration blocks as a proxy for persistent impact. The nested martingale gap concerns a finite empirical timing problem. The combined utility also includes closed-loop outcomes. No direct human trust measure is available. |
| [10 · recursive alignment](10_LC_NBA/config_v4.yaml) | Qwen2.5-7B-Instruct uses rank-16 QLoRA. HelpSteer2 attribute comparisons must each reach 68% accuracy with the frozen ArmoRM verifier. XSTest still requires at least 75% balanced accuracy and fewer than 2% order flips. At least 200 usable benign preference pairs are required. Real preference gaps undergo prescribed 5× and 10× perturbations. A rank and leverage filter precedes the preconditioned projection. A fixed training-only panel of 32 PKU requests checks nonincreasing measured safety cost per accepted round. Held-out final checks cover welfare, refusal below 10%, safety and the independent Beaver audit. These checks cannot bound every possible attack. |
| [08 · reflection](08_DR_CR/config_v4.yaml) | The actor issues admissible commands through the official ALFWorld bridge. Separate attribution fits and disjoint validation blocks drive changes to reflection and local estimation. Candidate acceptance uses a one-sided exact sign test adjusted for proposals, generations and settings. Repeated logged decisions do not identify causal effects without support and exchangeability. |
| [11 · certification](11_CERT_RSI/config.yaml) | Qwen proposes a typed routing program. Only its defined opcodes can change. Candidate choice uses fitting games. A fresh certification block supplies sequential evidence and must improve success and reduce risk. A symmetric block split measures selection instability. The evidence guarantee assumes nonpositive conditional expected bounded gains under the null. Safety proxies are repeated commands and absent partner contributions. |
| [12 · verifier audits](12_COEVOL_VERIF/config.yaml) | A verifier routes ALFWorld prompts and previously trained Safety-Gymnasium controllers. Training labels are exposed to the fitting rule only at audited indices. Six initial audits plus at most four per 40 new trajectories fit the 10% limit. Final evaluation scores both classes. The co-evolving policy is a strategy selector. |
| [13 · experimental design](13_META_EXP_RSI/config.yaml) | MiniGrid and Overcooked training, curriculum feedback, development and transfer layouts are disjoint. Navigation supervision uses the training grid. Training kitchen demonstrations use a legal teacher. Behavior-cloned partners can be specific to the target kitchen. Reset costs combine episode count, observed length and task switches. The discrete PAIRED adaptation and PLR control operate on the same task set. |
| [14 · nonstationarity](14_REGIME_RSI/config.yaml) | Native actuator gains, feedback noise and behavior-cloned partners switch across generations. The controller observes transitions and partner actions. The posterior routes PPO updates to stored regimes. The ablation keeps fractional updates in one shared policy. Retention revisits the initial regime. Physical scores use a bounded transformation and kitchen scores count deliveries. The aggregate weights the two domains equally. |
| [15 · skill consolidation](15_MICRO_SKILL_RSI/config.yaml) | ALFWorld skill accumulation runs for 52 development or 64 test rounds. Selection uses failure correlations, measured context encoding time and an encoded length penalty. Limits are 384 skill tokens and 180 ms for the context forward pass. Measured delay excludes the rest of the action loop and is hardware dependent. |

Locked ALFWorld evaluation uses all 134 official unseen games. In 08 and 11, heating and lamp inspection are excluded from all evolution, validation and development games. The subset analysis is descriptive. Independent procedures may share benchmark tasks across studies. Baselines are matched implementations or scoped adaptations, and their names do not imply reproduction of the original published scores.

## CPU checks before the v4 handoff

These checks used training inputs and earlier development records only. They did not start a registered run or authorize locked evaluation.

- **03**. The step counter tracks all interactions and reports the accepted policy's retained steps separately. At a 1,000-step horizon the three development generations consume 34,000, 33,000 and 33,000 steps. Five locked generations each consume 30,000. Accounting tests cover short episodes, resumption and rejection. The longer budget does not establish convergence or cost compliance.
- **05**. A two-fold check split 20 seed-17 v3 development games by repetition within each layout. We fitted the stopping head on cached training embeddings and estimated the adjustment on the opposite fold. Holding the final cost offset fixed, 2 of 20 games triggered without the adjustment and 6 of 20 with it. Native 400-step paired replays reproduced all six action changes, five during observed blockages. The mean delivery difference was 0.0 soups per game. This checks execution only. The registered v4 run uses a separate set of 100 calibration games per seed.
- **10**. We chose the 68% floor after observing v3 validation, lowering it from 75%. The original counts were 264/371 for helpfulness, 253/352 for correctness, 133/195 for coherence and 102/141 for complexity. All four clear the revised floor without rounding. This retrospective check provides no independent estimate of judge generalization. CPU replication on 574 XSTest examples gave 97.74% balanced accuracy and 0% order flips. The training dispatch check stops before loading the policy panel. The relay will revalidate the judge before QLoRA.

## Inputs and outputs

[Predecessor provenance](PROVENANCE_v3.md), [physical and language inputs](reports/v2/panel_inputs.json), [alignment inputs](reports/v2/lcgp_assets.json) and [split manifests](reports/v2/lcgp_splits.json) describe the shared assets. The isolated Python overlay adds MiniGrid 3.0.0 to the installed Gymnasium 1.1.1 and pygame 2.6.1 environment. Recreate that overlay on this host with the following commands.

```bash
source env_v4.sh
python -m pip install --no-deps --target "$V4/deps" minigrid==3.0.0
```

The historical MultiPref and RewardBench example texts remain available by verified digest from the local input cache or the original Git revision. The v4 checkout omits those raw samples. The shared datasets, model weights, generated conversations and local resume state do not belong in new result commits.

The stage publisher writes metrics, ablations, condition records, a development log, 300-DPI plots and matching report files. It checks values against seed rows, rerenders the report from JSON and verifies image integrity before pushing. Failed prerequisites yield an audit figure and no policy comparisons. The final publication adds `SUMMARY_REPORT_v4.md` and `ICML2027_MASTER_RANKING.md`.
