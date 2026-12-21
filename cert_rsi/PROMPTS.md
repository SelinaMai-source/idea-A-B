# Prompt optimizers in the shared code search

Both methods use the local Qwen2.5-7B-Instruct executor and the common fit evaluator. They optimize a single instruction for a solver that must return a complete Python implementation. The generated workflow has exactly one `llm` call and zero `test` calls. Every learned string is a quoted constant. The search protocol allows up to five model calls and two internal test calls per solved problem, so these methods may spend less than the permitted maximum.

Each round has five candidate slots. New scores become available together after all five proposals are frozen. The reported systems should be described as **DSPy MIPROv2 with external batched evaluation** and **TextGrad with replayed fit feedback**. Results apply to this evaluation regime and the local model.

## Replication

Use the existing CPython 3.12 Linux x86-64 benchmark environment. It supplies NumPy, SciPy and the other shared ML dependencies. The supplemental wheel hashes in [prompt_requirements.txt](prompt_requirements.txt) pin the optimizer imports for this host. Install them only in a fresh, dedicated target. Avoid adding this directory to the environment of the inference server.

```bash
P=/root/autodl-tmp/v2/env/ml/bin/python
export CERT_PROMPT_DEPS=/root/autodl-tmp/cert_run/prompt_deps
"$P" -m pip install --index-url https://pypi.org/simple --only-binary=:all: \
    --target "$CERT_PROMPT_DEPS" --no-deps --require-hashes --no-compile \
    -r cert_rsi/prompt_requirements.txt
CUDA_VISIBLE_DEVICES='' "$P" -m pytest -q -p no:cacheprovider tests/test_cert_prompts.py
```

The client imports the libraries lazily from this directory. The CPU fixtures replace the inference queue with deterministic strings and run the installed optimizers, including trial selection, feedback propagation, candidate insertion and malformed-response handling. They do not evaluate generated solutions. Without an installation, the two upstream integration checks are skipped.

## DSPy MIPROv2

The implementation calls [DSPy 3.5.1](https://pypi.org/project/dspy/3.5.1/) in `dspy/teleprompt/mipro_optimizer_v2.py`. It uses these operations directly.

1. `_bootstrap_fewshot_examples` runs DSPy's teacher and trace machinery. The adapter replays the incumbent's measured fit responses. A trace must pass its fit evaluator, have a nonempty answer, and fit a 1,400-character question-plus-answer cap. At most two bootstrapped demonstrations and zero labeled demonstrations enter each set. No reference solutions are supplied. The zero-shot option remains available. When the fit set has no successful eligible trace, the demonstration bank may contain only the empty set.
2. `_propose_instructions` invokes DSPy's grounded proposer with tips and task demonstrations enabled. Program summaries and dataset summaries are disabled. The first pass gathers independent queries, then the second uses the identical random state to insert their verified, ordered Qwen responses. DSPy reserves position zero for the incumbent, so that position spends no model generation. Up to five new instructions are requested together at a 256-token limit each.
3. `_get_param_distributions` and `_select_and_insert_instructions_and_demos` define and apply the official predictor-level categorical choices. The study uses [Optuna 4.5.0 TPESampler](https://optuna.readthedocs.io/en/v4.5.0/reference/samplers/generated/optuna.samplers.TPESampler.html) with multivariate sampling, constant liar for pending proposals, one startup observation and six expected-improvement candidates. The measured base score supplies the first observation. Each round reconstructs the categorical bank from all previously evaluated configurations and the new proposals, then inserts their measured scores into a fresh study. The trial history can use earlier evaluated instructions with newly bootstrapped examples and vice versa.

The shared experiment controls scoring and the number of proposal slots. This replaces the synchronous `compile` evaluation loop, minibatch schedule and independent teacher rollouts. Repeated parameter pairs are discarded before evaluation, with a cap of 250 local sampler draws per batch. Unfillable slots remain invalid. Every example is omitted when the query equals its own prompt. Reusing the same fit tasks for search can still lead to overfitting.

## TextGrad

[TextGrad 0.1.8](https://pypi.org/project/textgrad/0.1.8/) supplies `autograd/llm_ops.py`, `Variable.backward` and `optimizer/optimizer.py`. The adapter randomly partitions the incumbent's 24 fit outcomes into five shards of four or five items. Each shard starts an independent update of the same incumbent. The forward `LLMCall` replays the observed answer and pass signal, with question and answer excerpts capped at 380 and 480 characters. The instruction is the only differentiable variable.

TextGrad's own backward prompt builder serializes the feedback requests. Batched Qwen responses are fed to `Variable.backward`, which populates the textual gradient and context. Its native `TextualGradientDescent` optimizer constructs each update prompt and applies `step` with the returned tagged text. At both steps the adapter checks the upstream prompt against the exact request before replay. Gradient and update requests have separate 320-token caps. The system instructions are included in the user message so the common executor retains its fixed system role. Five parallel, one-step updates replace a sequential training loop. There is no external judge or gold-answer loss.

## Audit boundaries

The optimizer takes only the fit archive and rows with `prompt`, `answer`, `passed` and `status`. The data preparation step writes authenticated, seed-specific fit files for the search client. The scoring harness retains assertions outside the optimizer. Every historical MIPROv2 demonstration must have a question in the supplied fit set. Certification and HumanEval results are excluded from optimization. The caller is responsible for supplying the authenticated shard because plain strings alone cannot establish data provenance.

Optimizer token counts include input and output. Seconds are the inference time allocated by the shared executor. MIPROv2 distributes the batch totals across five slots with exact integer token conservation. TextGrad charges each slot for its own gradient and any attempted update. Truncated, empty and malformed updates, and duplicate workflows, remain charged. They receive no additional model queries. Errors in dependency loading, replay alignment or inference abort the step explicitly. The local request cache and the saved proposal archive support resumption.

Raw feedback, example text, textual gradients, upstream logs and local state remain on the host. A workflow containing demonstrations can embed fit outputs, so public reports should use aggregate statistics and instructions cleared for publication.
