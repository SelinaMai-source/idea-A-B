# AFlow search adaptation

This experiment uses a local reimplementation of the workflow search described by [Zhang et al., ICLR 2025](https://openreview.net/forum?id=z5uVAKwmjf). The reference is the [FoundationAgents/AFlow revision 3f457218fc716093fe53f6df8a5d5e6379d66346](https://github.com/FoundationAgents/AFlow/tree/3f457218fc716093fe53f6df8a5d5e6379d66346). Both the Git main reference and GitHub commit metadata resolved to that revision during the audit. The comparison should be labeled **AFlow, matched-budget adaptation**.

## Search rule

We follow the [official selection code](https://github.com/FoundationAgents/AFlow/blob/3f457218fc716093fe53f6df8a5d5e6379d66346/scripts/optimizer_utils/data_utils.py) and [default sample count](https://github.com/FoundationAgents/AFlow/blob/3f457218fc716093fe53f6df8a5d5e6379d66346/run.py). For the highest-scoring four evaluated graphs, or all graphs if fewer exist, let `s_i` be mean fit success on the unit scale. Draw a parent with replacement using

$$
p_i=0.3/n + 0.7 \frac{\exp(20(s_i-s_{max}))}{\sum_j \exp(20(s_j-s_{max}))}.
$$

The multiplier combines the reference code's percentage conversion and softmax coefficient. This search variant directly samples from the ranked archive. It does not apply a UCT bonus. Ties use chronological order followed by graph identifier. Each graph represents one expansion, so evaluations sharing its ID are averaged.

The [optimizer](https://github.com/FoundationAgents/AFlow/blob/3f457218fc716093fe53f6df8a5d5e6379d66346/scripts/optimizer.py) expands a parent from its workflow, prior edits, performance and examples. The [experience logic](https://github.com/FoundationAgents/AFlow/blob/3f457218fc716093fe53f6df8a5d5e6379d66346/scripts/optimizer_utils/experience_utils.py) treats only a strict score improvement as a success. Here the parent receives up to eight recent child outcomes and up to three sampled fit examples. All past child titles remain available for duplicate detection. Scores and outcomes must be supplied by the fit evaluator. Certification and final test examples must stay out of the archive.

## Protocol differences

- Each batch requests five alternatives against the frozen history. The upstream implementation usually evaluates and updates the archive between individual expansions. We use the same local Qwen backbone as the other comparisons. An explicit seed controls parent, example and generation sampling.
- The available example logs describe the current best workflow. The prompt labels their origin when the sampled parent differs. Only a truncated problem statement, model answer, completion status and pass flag are shown.
- The [reference prompt](https://github.com/FoundationAgents/AFlow/blob/3f457218fc716093fe53f6df8a5d5e6379d66346/scripts/prompts/optimize_prompt.py) motivates one localized edit. Our prompts are inline in a synchronous Python function. The [MBPP operators](https://github.com/FoundationAgents/AFlow/blob/3f457218fc716093fe53f6df8a5d5e6379d66346/workspace/MBPP/workflows/template/operator.json) are adapted to bounded model requests for generation, review, revision and combining drafts. Workflows can check generated assertions only. Hidden evaluator tests remain separate.
- The proposal validator parses a restricted Python subset. It allows at most five model calls and two local checks in the entire graph. Validation does not execute model text. Execution still requires the experiment's isolated runtime. The limits exclude loops, external imports and arbitrary Python workflows.
- Each slot has at most three sampled attempts. A rejected proposal consumes tokens and elapsed time. Exhausted slots carry an explicit failure and must be excluded from selection. The trace stores sampling and attempt metadata. Retain aggregate costs from every slot when reporting compute.
