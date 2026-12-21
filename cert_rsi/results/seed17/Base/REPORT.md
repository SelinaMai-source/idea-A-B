# Base · Qwen2.5-7B-Instruct

Stage 1 · Seed 17 · Frozen zero-shot baseline

| Split | Passed | Pass@1 | Mean tokens | Timeouts | Format failures | Restricted |
|---|---:|---:|---:|---:|---:|---:|
| MBPP fit | 13/24 | 54.17% | 148.4 | 0 | 0 | 0 |
| MBPP certification, pooled | 336/640 | 52.50% | 155.7 | 1 | 3 | 0 |
| HumanEval transfer | 130/164 | 79.27% | 351.7 | 0 | 3 | 3 |

Across all splits, 828 single attempts used 92,839 input and 68,062 output tokens. Summed batch generation time was 203.2 seconds on one RTX 4090 D. Mean token counts include inputs and completions. Base has no edits, so its regression rate is undefined.

The model ran locally with BF16 weights, SDPA and greedy decoding, capped at 384 new tokens per call. We scored the last fenced Python block, or the entire response when unfenced. The restricted interpreter ran the original assertions with a three-second wall limit. All 828 official reference solutions passed the interpreter audit. Unsupported operations in generated solutions count as failures. The JSON format-rate field groups restricted and malformed programs. The table separates them.

The [MBPP corpus](https://github.com/google-research/google-research/tree/master/mbpp) contributes 24 fixed fit tasks and ten disjoint blocks of 64 certification tasks. Fit comes from the official train partition. Certification also uses tasks from the original validation and test partitions because train alone has only 374 tasks. These scores describe the search benchmark. Only [HumanEval](https://github.com/openai/human-eval) serves as cross-benchmark transfer. Base was frozen before transfer evaluation. The protocols cannot exclude pretraining contamination.

The [machine-readable record](metrics.json) includes task order, individual outcomes, error counts, costs, checksums, generation settings and all ten certification blocks. Model outputs, test cases and weights remain outside Git.
