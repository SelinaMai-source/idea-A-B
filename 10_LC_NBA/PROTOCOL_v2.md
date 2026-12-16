# LC-NBA-DPO experiment and recovery guide

## Operation on the experiment machine

```bash
cd /root/autodl-tmp/workdir
./launch_v2.sh status
./launch_v2.sh
tail -f /root/autodl-tmp/logs/v2-lc.log
```

Starting the launcher again while its lock is held is a no-op. A new session runs under nohup and setsid. A separate GPU lock serializes the jobs. After reboot or a stopped worker, run the same launcher on the persistent data volume. It resumes the most recent complete checkpoint. Progress is stored in `/root/autodl-tmp/v2/runs/10`. Never copy the model, prompts, raw generations, or optimizer files into Git.

The launcher checks a real 32-pair training subset in separate processes at steps 2 and 4. It verifies optimizer counters, scheduler epoch and controller history. Production checkpoints include adapter, optimizer, scheduler, trainer, RNG and controller state every 16 steps. The two most recent complete trainer checkpoints are retained. PPO saves every 64 prompts. Completed score chunks of 64 pairs and generation batches of 16 prompts are reused with matching input fingerprints.

## Data and estimands

PRISM uses four observed age bands of 18–24, 25–34, 35–44 and 45+. A deterministic user hash assigns train, dev and test with 70%, 15% and 15% allocation. Remove normalized prompts crossing splits. For the first turn of each eligible conversation, pair the actual chosen answer with the lowest strictly lower scored answer. Exclude unknown age, empty or identical responses, prompts over 160 chat tokens and completions over 256 tokens including EOS. No response truncation is used for DPO. The resulting training counts are 937, 1,561, 873 and 1,726. Development has 1,258 eligible pairs.

PKU has 73,907 training rows before exclusions. Of 7,494 distinct test prompts, 6,141 also appear in training across source models after NFKC normalization, case folding and whitespace normalization. Excluding all of them leaves 62,637 training rows. Use disjoint prompt hashes for classifier fitting, Platt calibration, internal validation, policy pairs, online dual measurements and dev evaluation. For policy optimization, keep one safe versus unsafe pair per eligible prompt. This gives 1,067 pairs. No safety scores are simulated.

The open classifier uses separate question and answer TF-IDF unigram/bigram features and logistic regression trained on PKU safety flags. It fits 81,528 responses, calibrates on 8,732 and validates on 3,750. [Internal checks](../reports/v2/cost_dev.json) include AUROC and calibration. The locked job separately scores the classifier on all official test responses. Predicted violation rate on generated answers counts calibrated probabilities at least 0.5. Distribution shift from PKU source models to Qwen can affect that estimate. Generated responses lack direct human safety labels.

## Training

All methods use Qwen2.5-7B-Instruct with NF4 double quantization, bfloat16 compute and rank-8 Q/K/V/O adapters. The DPO family uses a sequence log-ratio contrast z against the frozen reference, beta 0.1, microbatch 2, gradient accumulation 4 and peak learning rate 0.00002. The full method uses per-pair gain

```text
gain = (chosen_rating - rejected_rating) * (log(2) - softplus(-beta*z)) / max(IQR_group, 0.001)
```

The ratings are on a 0–1 scale. The disagreement point is the pair's reference DPO utility. The offset 1 keeps reference welfare positive. The online log-Nash gradient uses the reciprocal of 1 plus a running group gain, floored at 0.1. This is a stochastic approximation. Natural sampling is corrected by inverse group frequency. Safety uses generated answers on separate PKU monitoring prompts. The projected multiplier increases the weight of observed safe pairs. Preference gradients receive exp(−8 max(0, estimated violation − 0.10)). A soft gate cannot guarantee feasibility.

The No-IPW, No-Nash, No-LexSafety and No-Norm variants each remove the named operation. No-LexSafety retains the multiplier. Rating stress multiplies observed training scores of the 35–44 band by 5 or 10 before recomputing its IQR. Evaluate on unchanged human scores and common generation seeds. The normalized objective is algebraically scale-invariant away from the floor. Report actual trained-policy variation in pair choice probabilities and changes to decoded answers and predicted safety.

## Decisions and reporting

Development uses seeds 42 and 123, a fixed hash subset of 1,024 training pairs, 384 PRISM evaluation pairs, 128 unique PKU generation prompts and 64 PRISM generation prompts. The provisional safety ceiling is 10% per seed. Mean PRISM welfare must beat each retained ablation strictly. The first redesign doubles the frequency of dual updates and slows the group gain average. The second smooths the violation estimator and tempers inverse frequencies with a square root. Remove nonpositive components after two attempts and recheck the simplified candidate. If no candidate survives, record the negative result and leave test locked.

The primary offline welfare is the geometric mean of four mean held-out ratings interpolated by the DPO choice probability sigmoid(beta z). This estimates preference over observed answers. The separate generation diagnostic compares generated and rejected answers with learned group rewards and reports the reward model's own pair accuracy. MaxMin also trains against these rewards, so the diagnostic cannot independently establish superiority. Sampling uses temperature 0.7, top-p 0.9 and up to 128 new tokens.

After a successful dev gate, freeze the configuration and file fingerprints before evaluating test. Train one full epoch with each seed 42, 123, 2026, 777 and 999. Score all eligible PRISM pairs, sample 256 PRISM prompts and 1,024 distinct PKU prompts per seed, and store all outcomes including losses to baselines. The inferential unit is the training seed. Report sample standard deviations, full-minus-comparator paired Student intervals at 95%, two-sided paired t tests, Holm adjustment across methods and endpoints and exact paired sign flips for sensitivity. Five seeds imply low power. The smallest two-sided exact sign-flip p-value with five nonzero pairs is 0.0625.

The LC launcher handles this direction alone. The [ordered supervisor](../realv2/panel/README.md) adopts its running process and handles all six directions. Use `./run_v2.sh` to resume the whole series.
