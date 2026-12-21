# Archive search on fit tasks

The labels **ADAS adaptation** and **DGM lightweight adaptation** identify two workflow proposal methods. They share the model, code interface and formal candidate count with the other searchers. Total model effort differs. The admission policies in [policy.py](policy.py) are separate decisions applied to frozen alternatives.

## ADAS adaptation

The reference is [ShengranHu/ADAS revision 2702bee8fefda42255efc5be9f60e3bd3db96ae4](https://github.com/ShengranHu/ADAS/tree/2702bee8fefda42255efc5be9f60e3bd3db96ae4). The [initial architectures and revision prompts](https://github.com/ShengranHu/ADAS/blob/2702bee8fefda42255efc5be9f60e3bd3db96ae4/_mgsm/mgsm_prompt.py#L492-L544) motivate seven translated seed workflows in [initial.py](initial.py). The searcher evaluates these plus Base on the same 24 fit tasks. Each workflow generates Python solutions in the bounded execution environment.

The [reference search](https://github.com/ShengranHu/ADAS/blob/2702bee8fefda42255efc5be9f60e3bd3db96ae4/_mgsm/search.py#L145-L240) iteratively evaluates designs. This implementation makes five proposals against each frozen archive. A model first proposes a graph, then revises it twice in separate calls. The first revision checks novelty and data flow. The second checks implementation and the call budget. Each receives the previous graph and validation feedback. The prompt prioritizes the best and latest entries, rotates other entries, and includes as many complete examples as fit. One leader fit example helps identify a recurring failure. The recorded parent is the fit leader used for reference. The proposal can combine several archive entries.

The [reference bootstrap](https://github.com/ShengranHu/ADAS/blob/2702bee8fefda42255efc5be9f60e3bd3db96ae4/_mgsm/utils.py#L88-L122) reports a median and 95% interval for each fit score. For binary results, a bootstrap draw of 24 observations has a binomial count with success probability equal to the observed pass fraction. We use that distribution's exact quantiles divided by 24. These descriptive fit summaries guide search. Repeated selection limits their use for inference.

Novelty checking compares parsed syntax after normalizing local variable names against the archive and sibling attempts. A second comparison masks prompt text and flags repeated topologies for review. A distinct prompt can survive the topology check. This procedure cannot establish semantic novelty.

The searcher allows three attempts including the second revision. It requests repairs for malformed or duplicate graphs and for evaluated drafts below 1% fit success. The latter means zero of 24 successes. Rejected evaluations remain private in `debug_attempts`. The fields `debug_fit_count`, `debug_fit_tokens` and `debug_fit_seconds` account separately for those calls. The final successful fit is reused from the evaluation cache. Report seed evaluations and debugging costs alongside proposal and candidate execution costs.

## DGM lightweight adaptation

The reference is [jennyzzt/dgm revision a565fd2d1dca504ef5104a7cc0f3bdc4ab9b4fd2](https://github.com/jennyzzt/dgm/tree/a565fd2d1dca504ef5104a7cc0f3bdc4ab9b4fd2). We use its [score and child-count sampling rule](https://github.com/jennyzzt/dgm/blob/a565fd2d1dca504ef5104a7cc0f3bdc4ab9b4fd2/DGM_outer.py#L49-L148). A graph with fit success `s` and `c` evaluated direct children has parent weight `sigmoid(10 * (s - 0.5)) / (1 + c)`. Sampling normalizes the weights over the archive and draws parents with replacement. Weak parents remain eligible.

A sampled parent's own fit logs supply one random unresolved problem. If all passed, a successful example is sampled. One model call formulates a change request. A second produces a replacement workflow. An unparseable change request falls back to a general repair instruction, recorded in the trace. Candidates have at most three attempts at a valid distinct rewrite. The external evaluator adds completed proposals to the next archive.

This adaptation operates on the workflow function only. The model cannot edit the repository or the evaluation harness. Repository patches, tool modification and the upstream staged software engineering benchmarks are outside this experiment. All three archive searchers use local inference. Their optimizer traces retain attempt metadata. No hidden certification or transfer tests enter proposal prompts.
