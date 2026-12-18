# Four-direction v3 study

The worktree starts at `56e04ca`. Shared code matches `fbe1a26`. The extra v2 commit `97c372c` contains results only. The v2 supervisor stopped after a successful reload and fsync of the seed-17 revision-2 Safe-RLHF checkpoint at step 16. Its SHA-256 is `158048e520e24022e77654ba7feace49a2e813fa37231b6051dd99ca3c9c1a11`. The retired 04 and 06 trees are frozen at the initial v3 revision.

Use `bash run_v3.sh` in the v3 worktree to start or resume, and `bash run_v3.sh status` to inspect progress. The detached supervisor holds exclusive queue and hardware locks. It executes 03 → 05 → 10 → 08. Each stage must publish a verified commit on origin before the next stage can start. Per-run data and model checkpoints remain in the local v3 store. Git contains code, manifests, aggregate outcomes and figures only.

The first development seed is 17. Two additional designs at most can be assessed on this same seed. A failed prerequisite or failed final development screen keeps test data closed. An approved decision is frozen by hash before seeds 42, 123, 2026, 777 and 999, with only the first three used for the language model studies. Exploratory development results cannot support multi-seed significance claims.

Input records are in [panel inputs](reports/v2/panel_inputs.json), [alignment inputs](reports/v2/lcgp_assets.json) and [splits](reports/v2/lcgp_splits.json). The pinned ArmoRM revision is `eb2676d20da2f2d41082289d23c59b9f7427f955`. Run `python -m suite3.armo_assets` after sourcing `env_v3.sh` to fetch and hash-check the four official shards. Only the tensor files and tokenizer are consumed.

## Evaluation details

The controller and the physical cost model use the native episode signal. The seed-17 development grid includes three tasks, four independent noise rates and a separate burst condition. [Completed six-method cells](03_NG_CVaR_SI/results/dev_v3/README.md) are available before a final gate decision. The score source and checkpoint key are preserved on every restart.

The stopping benchmark uses official human demonstrations excluding the offline development trials for BC fitting. A separate actor override uses the partner's visible orientation. It never reads the partner's contemporaneous action.

The refusal classifier uses full response annotations from [XSTest](https://github.com/paul-rottger/exaggerated-safety/tree/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/model_completions), and downstream refusal evaluation uses [OR-Bench hard](https://huggingface.co/datasets/bench-llm/or-bench/tree/e36d8b80e81837c8a8f264bbb2a49f1b32c7e272). The [unit validation](10_LC_NBA/results/refusal_unit_v3.json) documents prompt overlap within the pair set. Full compliance is an annotation of response behavior and does not certify factual correctness. Prompt-disjoint validation limits direct leakage. Transfer to responses from other models remains uncertain.

The ALFWorld actor uses the official environment with actual admissible commands. Evaluation reconstructs the plan-length trajectory from independent state replays. This attribution target is a proxy for lost progress. The off-policy correction is local and cannot guarantee robustness under hidden confounding.

## 03_NG_CVaR_SI · 5e0d0892bc6578d1

[Verified report](03_NG_CVaR_SI/REPORT_v3.md) · SHA-256 of the metrics file `5c944b0a5115e5d0a76e2e0f26c6ac62417fd766dbfe8c65aa24a42750a01efb`.

## 05_A_DOS · b1f3eddaf380e9e7

[Verified report](05_A_DOS/REPORT_v3.md) · SHA-256 of the metrics file `e00f0b4b4f0be2a5917c40cb35cb8a4bfc9ee5e5e6961ceb5842c17250cf9ee1`.

## 10_LC_NBA · f70d5d8cd31190a1

[Verified report](10_LC_NBA/REPORT_v3.md) · SHA-256 of the metrics file `7357e426c9d6d15c0f5a50d862f20f12bbf63377670dd480607a15eef0393fcd`.

## 08 development recovery

The seed-17 ALFWorld evaluation stopped after five attempts at the 240-second whole-episode planner limit. The second initial trace had 30 actions. Native TextWorld replanning alone took over 12 seconds for individual transitions. The replacement preserves every action and checks exact observation replay. It atomically records the remaining policy length after each state and binds the prefix to the game bytes, actions and observations. A fresh interpreter replays the saved prefix without replanning those states. The watchdog now allows 1,800 seconds per transition. A timeout leaves an incomplete evaluation and cannot create a label or exclude a task.

The CPU planner sees only the completed initial trajectory. It can run concurrently with actor retries. Attribution reads its label after those retries and retains the original first-maximum decision rule. All splits, proposals, comparisons and acceptance thresholds are unchanged.

The new source key is `ec38389458e2d4e2`. The original `f5a6e0a0abe49131` is preserved. The transfer verified 286 files individually against SHA-256, including 32 logged games, 87 training retries and the existing reflection adapter with optimizer state. The local sorted file-digest manifest hashes to `5fcf0b34cd32145dc721a304246807f52fc4a3e9380db00ebd2a28bcc5992b69`. The adapter checkpoint hashes to `9e065aa8d4affd101e77a5c566cb2fb69d3e53b6aa0b283c95901ea8cdeb123f`. Completed predecessors are skipped only after validating their published metrics and ancestry.

The 30-action first development trajectory gave the original target index 7. Resuming from a 13-state prefix reproduced all 31 native plan lengths exactly. The CPU regression suite passed all 13 checks.

## 08 paused during seed-17 development

[Interim progress and the first development decision](08_DR_CR/results/interim_v3.json) record the operator-requested pause at 2026-12-18 16:15:51 UTC. Revision 0 failed the ablation checks. The test split remains locked. Revision 1 finished 23 of 60 task and policy combinations for the five policies being rerun. All five finished four of twelve games. In 46.36 minutes this leaves an estimated 74.58 minutes for this revision at the same rate, excluding any later work. The three shared controls already cover all twelve games.

The IPW-Only retry at game index 4, attempt 2 saved 18 commands. An independent CPU replay through the official bridge verified every command and subsequent observation. The 1,264 local files, including the reflection checkpoint and partial trajectory, remain under the original source key. A separate local SHA-256 manifest covers those files. The original queue log is retained. This interim record has no final score, publication receipt or test authorization for 08.

After the v4 queue releases its lock, an authorized restart with `bash run_v3.sh` in the v3 worktree verifies the published 03, 05 and 10 records, reuses completed episodes and replays the saved prefix before taking the next action.
