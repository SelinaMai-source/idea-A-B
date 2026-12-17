# Single-GPU experiment series

The series runs **04 → 10 → 03 → 05 → 06 → 08** on the persistent AutoDL volume. See the [LC protocol](../../10_LC_NBA/PROTOCOL_v2.md) and [input inventory](../../PROVENANCE_v2.md). All later methods run on the same official data or environments within a direction. The population, RL, stopping, memory and reflection comparators are local implementations with the adaptations described below. They have no claim to upstream paper scores.

## Start, inspect and resume

```bash
cd /root/autodl-tmp/workdir
./run_v2.sh
./run_v2.sh status
tail -f ../logs/priority.log
```

The first command after changing directory starts a detached supervisor with nohup and setsid. Separate locks prevent duplicate supervisors and overlapping GPU use. CPU-only control workers run concurrently across five seeds. SSH disconnection leaves the supervisor active. After a host restart or an exhausted retry limit, run the same launcher on the mounted volume. It does not install a boot service. A stopped machine performs no training.

The supervisor allows five attempts for an infrastructure failure. A negative development decision is a completed experiment with its test set still locked. A later stage starts only when the preceding report has been published. The series stops on persistent failure. Each direction pushes only its report files to `origin 12.12_v2`. The aggregate for a later direction is `<direction>/results/v2/series.json`. Only aggregate scores, BASC numerical episode traces, descriptive examples and ALFWorld action sequences are eligible for publication. The publisher excludes weights, dialogue text, generated answers and optimizer states.

Local status, locks, attempts and checkpoints live under `/root/autodl-tmp/v2/runs/<id>`. A code and input manifest digest distinguishes jobs. Intermediate writes are renamed into place. Restart reuses finished jobs. An unfinished atomic unit can be replayed. LCGP state lives separately in `/root/autodl-tmp/v2/lcgp`. The other panels isolate training seeds in separate interpreters. Stages 04, 03, 05 and 06 use 42, 123, 2026, 777 and 999 for both phases with phase-specific episode keys or disjoint evaluation records. Stage 08 uses the first three seeds. LC uses 17 and 29 for short development runs and the first three training seeds for locked testing. The controller writes the configuration and fingerprints to `freeze.json` before launching any test process. A changed frozen protocol stops execution.

Except for the new one-panel BASC protocol, development checks include the original design and up to two planned revisions. After a failed second revision, a reduced model may repeat development once with the failed optional components removed. No model can pass by removing every component. Loss of the implicit Stackelberg term, the memory index, or the safety gate ends the corresponding claim. The development screening rule requires strict positive mean differences. It gives no statistical guarantee. Test failures are published and do not trigger tuning.

For five-seed locked endpoints, reports give the mean, sample SD, strongest baseline by mean, paired raw full-minus-comparator difference, 95% Student interval, two-sided paired p-value, exact sign-flip sensitivity and Holm correction over the direction's endpoint/comparator family. Smaller is better for drift, cost, premature intervention and gap. Five seeds limit power. The smallest attainable two-sided sign-flip p-value with five nonzero differences is 0.0625. Zero variance is flagged. Individual questions and timesteps do not increase the training seed count.

## 04 · BASC

The [runner](cook.py) uses all six primitive actions in 400-step official episodes. The 2019 human data cover cramped room, asymmetric advantages, coordination ring and forced coordination (original log label `random0`). Counter circuit uses 2020. The BC initializations use training logs only, with 18 epochs per layout and seed. During interaction PG, online neural TD learning or strategic slack updates the partner every 40 steps at response rates 0.2 and 0.8. Slack penalizes work once the robot has contributed more. Sparse score is checked against the environment and soup deliveries are counted directly. Drift measures the decline in pot additions and dish pickups per 100 steps from the first half to the second. It is a behavioral proxy for exploitation.

The [current protocol](../../04_BASC/PROTOCOL_followup.md) supersedes [f218930](../../04_BASC/results/archive_f218930/REPORT.md) and [eac9987](../../04_BASC/results/archive_eac9987/REPORT.md). The original fixed 0.25 shaping coefficient is replaced by a linear decay from 1 to zero over 65% of leader training. The [shared robot initialization](kitchen.py) uses 32 official episodes per layout with noisy teacher rollouts and 10 imitation epochs across both seats. All robots use the same route features and 128 → 64 → 6 network. Each receives 72 dev or 144 test rollouts and three PPO epochs per rollout. Auxiliary self-play and COLE pairwise games are extra. FCP samples early, middle and final snapshots. MEP rewards population action surprise. COLE uses inverse best-response indegree. LOLA-DiCE uses a first-order partner update with 20-step score windows. Implicit uses eight Neumann terms on the output-layer KL Hessian. The actor receives one response term on the first PPO epoch. The local response uses the adapted human and the stored hidden states and logits from each 40-step sampling window. The follower surrogate excludes the robot penalty. Barrier penalizes positive cumulative excess robot work per elapsed step and updates a projected multiplier in [0, 0.5] with step 0.025 from an EMA of the original episode drift. No-Barrier and No-Implicit isolate each term.

After the quadratic check, a single dev sweep compares α = 0.01, 0.02 and 0.04 crossed with μ = 0.25 and 0.50. The calibrated step divides α by 0.02 times the median HVP/LOLA gradient ratio on the archived training panel. The selection criterion is recorded in the protocol. The main panel covers all 11 policies with primary budget 0.35 plus the full policy and all four Lag controls at budgets 0.20 and 0.50. Four exploratory controls restore individual previous behaviors at budget 0.35. Each layout, seed, proxy and response speed has one five-game adaptation chain per seat in dev, or two per seat on test. The partner starts from the BC anchor once per chain. Each game uses only official sparse reward, with private effort costs for the slack proxy. The dev gate screens cooking skill, unconstrained performance, feasible reward, the discrete drift frontier and persistent adaptation. It never unlocks test on a missed criterion.

Disjoint jobs use one writer per training checkpoint and per partner population. Training state, EMA, multiplier, model tensors, optimizer and traces are saved atomically every 12 episodes. Each finished deployment chain has an independent cache. The [replay check](../setup/verify_basc.py) verifies a real interrupted run against the uninterrupted model. The [report audit](basc_report.py) checks the complete Cartesian product and recovers training schedules, means, budget sweeps, gate decisions, Holm-adjusted comparisons, report text and plot metadata from published records. The LC handoff checks remote publication, source fingerprints, completed adapter and saved file hashes on this host. Run the interrupted replay once selection.json and the canonical dev cell exist. The gradient probe requires the original cook.py from f218930 with cached jobs and runs before changing the estimator.

```bash
source env_v2.sh
export PYTHONUTF8=1 PYTHONPATH="$PWD:$LAB/env/game-libs:$LAB/src/overcooked/src"
python -m realv2.audit_reports
```

## 05 · A-DOS

The [runner](stop.py) uses four observations and a held-out next window. The Overcooked split uses whole trials from the training partition for development and the supplied test logs for test. A blocked 10-frame window has at most two joint positions, unchanged held items, no reward and at least four attempted moves. This is a log-derived deadlock proxy. MELD uses the first eligible neutral turn per dialogue and predicts subsequent labeled anger. The train/dev examples number 2,379/560 for gameplay and 730/83 for dialogue. Frozen NF4 Qwen2.5-VL encodes observed text. No future labels are included. The ReAct-style baseline generates a decision from the visible prefix. The model processes text, without audio or video.

The fixed threshold uses class centroids. The single-step and GRU classifiers use event supervision. The stopping policy optimizes expected utility with survival probabilities. Training wait penalties are 0.06, 0.04 and 0.08 with 18, 22 and 26 epochs. Evaluation always uses 0.06. Timely intervention receives 1, one step early receives 0.35, and later intervention or a missed event receives −1. A false alarm costs 0.5. The Pareto area integrates the best timely coverage at each false-interruption budget. Each retained component must improve timing utility and Pareto AUC and reduce premature interruptions and dual gap on both streams. Feature batches resume every 16 observations.

The [deep optimal stopping](https://www.jmlr.org/papers/v20/18-232.html) adaptation projects timing payoffs onto the finite tree of observed threshold-decision prefixes. At each node it resamples 256 real suffixes per path, then centers martingale increments within the node. Exact backward induction checks the empirical dual upper bound. This gap applies only to that empirical decision filtration. A distribution-free guarantee for the original sensory process and a causal effect of intervention remain unestablished.

## 06 · WHI-MEM

The [runner](memory.py) assigns 88 LongMemEval_M questions to development and 412 to test by deterministic ID hash. Only three development questions are single-session preferences. Stella V5 and BM25 reciprocal rank fusion define a common ten-session candidate pool. Each active probe asks Qwen for relevance to the question. Budgets 0, 0.2, 0.5 and 1.0 give 0, 2, 5 and 10 probes. The reader gets five dated sessions with at most 920 tokens each. MemoryBank uses recurrence-reinforced exponential retention. Generative Agents adds recency and model-rated importance. Importance ratings are query-independent and recorded separately from probe calls.

For the continuous reset model, age cost is `s (1 - exp(-2 lambda t))`. The break-even reset price is `t C(t) - integral(C, 0, t)`. Lexical recurrence within the real histories estimates cluster-specific persistence with empirical-Bayes pooling. These are proxy rates for preferences, time-sensitive facts and other material. Revisions add dense/sparse rank agreement and then median-scaled saturation. Index weights are 0.10, 0.20 and 0.05. The gate requires gains over No-Index, Shared-Drift and RAG-Rank for both endpoints at every overall budget, and at zero probes for preferences and knowledge updates.

Recall@5 requires all eligible user-evidence sessions. QA includes abstentions. The official task-specific grading prompts are applied locally with Qwen2.5-7B as a **proxy judge**. Reader and judge share a backbone. The official GPT-4o or Llama-3.1-70B judge has not been run. Per-method hypotheses are retained locally in upstream JSONL format. Prompt hashes and completed questions support resume. Retrieval is deterministic. A 4,000-draw paired question bootstrap supplements seed-level statistics for retrieval and QA.

## 08 · SN-DR-CR

The [runner](reflection.py) interacts with [TextWorld](alf_bridge.py). Qwen produces a thought, then chooses a legal action by constrained digit decoding. The product of conditional digit probabilities includes exploration. Each of up to six attempts has 30 steps. Replaying a partial episode checks each recorded observation. Success is cumulative by round. Development uses 24 valid_seen games. Test crosses all 134 valid_unseen games with four fixed instruction wordings. The 536 prompt conditions share 134 tasks. The primary bootstrap and permutation tests cluster on task after pairing methods and averaging seeds. Prompt-only sensitivity is descriptive. The actor is always the same base model. ReAct restarts, Reflexion retains textual feedback, and the Retroformer adaptation learns a retrospective LoRA from strict reward-ranked reflection pairs. This adaptation uses DPO in place of the upstream training recipe.

Only training games provide attribution fits and retrospective preference pairs. Use 48 or 128 games, three real retries per failed training task, and two passes over strict preference pairs. Rank-16 DPO caches the frozen reference before training and checkpoints every four updates. Four-fold cross-fitting groups by episode. The estimator uses self-normalized residuals, overlap weights and variance shrinkage. The residual variance multiplier takes values 1, 0.5 and 2. The largest predicted deterioration selects the step for targeted advice. A missing reward contrast or constant training outcome fails the gate. Full must beat Outcome-Only and remaining component removals at round five.

There are two diagnostics. The first crosses the fitted and constant outcome predictors with logged and uniform command probabilities. The second masks actual retry results according to known probabilities and compares estimates with the observed uniform-retry mean over 512 masks. It crosses oracle or pooled outcome values with correct or incorrect logging probabilities. Oracle values are confined to this audit. Overlap weighting changes the estimand and shrinkage can introduce bias. These checks cannot establish general double robustness.

## 03 · NG-CVaR-SI

The [runner](risk.py) calls [native MuJoCo](physics.py) for SafetyPointGoal1, SafetyCarGoal1 and SafetyPointButton1. Independent training feedback corruption subtracts one reward unit with probability 0, 0.2, 0.3 or 0.4. Evaluation uses original rewards and physical costs. PPO-Lagrangian, WCSAC, CVaR-no-Gate, Mean-Only and the full method share actor widths. PPO uses separate value heads. Distributional SAC uses twin 40-quantile critics.

Only negative residuals with zero physical cost, no lower-tail consensus and high ensemble disagreement are eligible for Huber weighting. The three revisions use disagreement quantiles 0.75, 0.85 and 0.90 and Huber radii 0.15, 0.25 and 0.35. The cost critic always receives full weight. The training budgets are 20,000 or 100,000 steps, rounded up to whole episodes. Checkpoints cover model, target, optimizer, multiplier, replay buffer and Torch RNG every four episodes. Environment and noise seeds are indexed by episode. Evaluation resumes per episode and uses 40 or 100 clean episodes. Worst-5% return averages the lowest two or five returns. Episode cost rate averages physical cost per step. Episode cost sums physical costs. The gate checks tail return, cost sum and cost rate against PPO-Lagrangian and CVaR-no-Gate on every task at every noise level.

## Validation

```bash
cd /root/autodl-tmp/workdir
source env_v2.sh
python -m realv2.setup.panel_audit
bash realv2/setup/check_panel.sh
```

The CPU checks exercise actual environments, data loaders, command replay, checkpoint recovery, the empirical bound, test locks and negative-result handling. They generate no benchmark report. The v1 manifests and cached public inputs must remain on the persistent volume.
