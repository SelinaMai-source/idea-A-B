# 06_WHI_MEM · dev

negative development, test locked

LongMemEval_M. Session RRF uses official Stella V5 and BM25 ranking caches.
An active probe is a Qwen relevance check of one candidate. The Qwen reader
and local judge use separate calls. The upstream QA grading prompts are
unchanged but the Qwen judge is a proxy, not an official leaderboard score.
Retrieval repeats are deterministic. Uncertainty in QA reflects decoding.

Revision 2. Removed components none.

Values are arithmetic means across training or decoding seeds. See [per-seed metrics](results/metrics_v2.json) and the [development history](results/optimization_log_v2.md).

| Method | Seeds | qa | recall5 | all/0/qa | all/1.0/qa |
|---|---|---:|---:|---:|---:|
| WHI-MEM-v2 | 5 | 0.341477 | 0.714744 | 0.334091 | 0.354545 |
| Generative-Agents | 5 | 0.297159 | 0.464744 | 0.295455 | 0.325000 |
| MemoryBank | 5 | 0.290909 | 0.548077 | 0.275000 | 0.293182 |
| No-Index | 5 | 0.332386 | 0.708333 | 0.302273 | 0.331818 |
| RAG-Rank | 5 | 0.334659 | 0.711538 | 0.320455 | 0.343182 |
| Shared-Drift | 5 | 0.344318 | 0.717949 | 0.336364 | 0.354545 |

Failed checks on this split include No-Index all/0/recall5, No-Index all/0.2/recall5, No-Index all/1.0/recall5, No-Index all/0.2/qa, No-Index all/0.5/qa, No-Index knowledge-update/0/recall5, No-Index single-session-preference/0/recall5, Shared-Drift all/0/recall5, Shared-Drift all/0.2/recall5, Shared-Drift all/0.5/recall5, Shared-Drift all/1.0/recall5, Shared-Drift all/0/qa, Shared-Drift all/0.5/qa, Shared-Drift all/1.0/qa, Shared-Drift knowledge-update/0/recall5, Shared-Drift knowledge-update/0/qa, Shared-Drift single-session-preference/0/recall5, Shared-Drift single-session-preference/0/qa, RAG-Rank all/0/recall5, RAG-Rank all/0.2/recall5, RAG-Rank all/1.0/recall5, RAG-Rank all/0.5/qa, RAG-Rank knowledge-update/0/recall5, RAG-Rank single-session-preference/0/recall5.

The test set remains closed. Development results are exploratory and include model selection.

On qa, RAG-Rank had the best baseline mean of 0.334659. The signed method-minus-baseline difference was +0.006818.

On recall5, RAG-Rank had the best baseline mean of 0.711538. The signed method-minus-baseline difference was +0.003205.

![Seed estimates](results/plot_main_v2.png)

![Ablations](results/plot_ablation_v2.png)

![Conditions](results/plot_stress_v2.png)
