"""DSPy and TextGrad adapters for the shared, outer-loop fit evaluator."""

import math
import os
import random
import sys
import warnings
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from . import math_adapter
from .infer import CODE, HOME, request

if math_adapter.ACTIVE:
    CODE = math_adapter.INSTRUCTION

PACKAGES = Path(os.environ.get("CERT_PROMPT_DEPS", HOME / "prompt_deps")).resolve()
VERSIONS = {"dspy": "3.5.1", "optuna": "4.5.0", "textgrad": "0.1.8"}


@contextmanager
def _environment(method):
    # Imports (including DSPy's lazy imports) are confined to the optimizer client.
    if not PACKAGES.is_dir():
        raise RuntimeError(
            "Install the isolated dependencies listed in cert_rsi/PROMPTS.md"
        )
    settings = {
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "LITELLM_TELEMETRY": "False",
        "TIKTOKEN_CACHE_DIR": str(PACKAGES / ".cache"),
        "TEXTGRAD_LOG_DIR": str(PACKAGES / "logs"),
        "DSPY_CACHEDIR": str(PACKAGES / ".cache"),
    }
    original = {k: os.environ.get(k) for k in settings}
    sys.path.insert(0, str(PACKAGES))
    os.environ.update(settings)
    try:
        deps = ("dspy", "optuna") if method == "MIPROv2" else ("textgrad",)
        for name in deps:
            if version(name) != VERSIONS[name]:
                raise RuntimeError(f"unexpected {name} version")
        yield
    finally:
        sys.path.remove(str(PACKAGES))
        for name, previous in original.items():
            if previous is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = previous


def _ask(prompts, seed, limit):
    if not prompts:
        return []
    replies = request(prompts, seed=seed, limit=limit, sample=True)
    if len(replies) != len(prompts):
        raise RuntimeError("missing optimizer response")
    return replies


def _cost(rows):
    return sum(int(r["input_tokens"]) + int(r["output_tokens"]) for r in rows), sum(
        float(r["seconds"]) for r in rows
    )


def _solver(instruction, demos):
    """Only strings from fit can enter this fixed AST, never model logic."""
    prefix = instruction.strip() + "\n\n"
    if not demos:
        return f"def solve(task):\n    return llm({prefix!r} + task)\n"
    body = ["def solve(task):", f"    prefix = {prefix!r}"]
    for prompt, answer in demos:
        demo = f"Solved example\n{prompt}\n{answer}\n\n"
        # A successful replay from the same fit item must not answer its own query.
        body.extend(
            [f"    if task != {prompt!r}:", f"        prefix = prefix + {demo!r}"]
        )
    return "\n".join([*body, "    return llm(prefix + task)", ""])


def _item(best, info, description, cost, reason=None):
    if reason:
        code = "def solve(task):\n    return ''\n"
        info["failure"] = reason
        description += f" ({reason})"
    else:
        code = _solver(info["instruction"], info.get("demos", []))
    return {
        "code": code,
        "parent": best["id"],
        "description": description,
        "valid": not reason,
        "prompt_state": info,
        "optimizer_tokens": cost[0],
        "optimizer_seconds": cost[1],
    }


class _Replay:
    """Serve a recorded local response only for the exact prompt that generated it."""

    def __init__(self, expected, text):
        self.expected = expected
        self.text = text

    def __call__(self, content, system_prompt=None):
        if self.expected != (system_prompt, content):
            raise RuntimeError("upstream TextGrad prompt drift")
        return self.text


_TEXTGRAD_DEFAULT = 320


def _textgrad_limit():
    """Use a separate CERT_HOME for the follow-up, since proposal caches omit caps."""
    limit = int(os.environ.get("CERT_TEXTGRAD_MAX_TOKENS", _TEXTGRAD_DEFAULT))
    if not _TEXTGRAD_DEFAULT <= limit <= 2048:
        raise ValueError("CERT_TEXTGRAD_MAX_TOKENS must be between 320 and 2048")
    original = Path(__file__).resolve().parents[2] / "cert_run"
    if limit != _TEXTGRAD_DEFAULT and HOME.resolve() == original.resolve():
        raise ValueError("Use a fresh CERT_HOME for larger TextGrad token limits")
    return limit


def _textgrad(best, feedback, seed, count):
    import textgrad as tg
    from textgrad.autograd.llm_ops import BACKWARD_SYSTEM_PROMPT, LLMCall

    limit = _textgrad_limit()
    instruction = best.get("prompt_state", {}).get("instruction", CODE)
    shuffled = list(feedback)
    random.Random(seed).shuffle(shuffled)
    shards = [shuffled[i::count] or [shuffled[i % len(shuffled)]] for i in range(count)]
    grads = []
    graphs = []
    for examples in shards:
        # Keep a bounded, disjoint shard of the actual fit transcript.
        inputs = "\n".join(
            f"Task {i}: {r['prompt'][:380]}" for i, r in enumerate(examples[:5])
        )
        outputs = "\n".join(
            f"Response {i}: {r['answer'][:480]}\nPassed: {r['passed']}, status: {r['status'][:45]}"
            for i, r in enumerate(examples[:5])
        )
        parameter = tg.Variable(
            instruction,
            role_description=(
                "general competition math instruction"
                if math_adapter.ACTIVE
                else "general Python code generation instruction"
            ),
            requires_grad=True,
        )
        query = tg.Variable(
            inputs,
            role_description="math problems"
            if math_adapter.ACTIVE
            else "programming tasks",
            requires_grad=False,
        )
        forward = _Replay((instruction, inputs), outputs)
        response = LLMCall(engine=forward, system_prompt=parameter)(
            query,
            response_role_description=(
                "batch of proposed math solutions with observed fit outcomes, aiming to maximize task pass rate"
                if math_adapter.ACTIVE
                else "batch of generated Python answers with observed fit outcomes, aiming to maximize task pass rate"
            ),
        )
        arguments = {
            "response_desc": response.get_role_description(),
            "response_value": response.get_value(),
            "prompt": inputs,
            "system_prompt": instruction,
            "variable_desc": parameter.get_role_description(),
            "variable_short": parameter.get_short_value(),
        }
        # Materialize the library's native prompts for one batched Qwen request.
        msg = LLMCall._construct_llm_base_backward_prompt(arguments)
        grads.append((BACKWARD_SYSTEM_PROMPT, msg))
        graphs.append((parameter, response))
    gradients = _ask([s + "\n\n" + m for s, m in grads], seed, limit)
    update_requests = []
    for i, ((parameter, response), gradient) in enumerate(
        zip(graphs, gradients, strict=True)
    ):
        if not gradient["text"].strip() or gradient["truncated"]:
            continue
        engine = _Replay(grads[i], gradient["text"])
        response.backward(engine=engine)
        if not parameter.get_gradient_text().strip():
            raise RuntimeError("missing textual gradient")
        optimizer = tg.TextualGradientDescent(
            parameters=[parameter],
            engine=engine,
            constraints=[
                math_adapter.OPTIMIZER_CONSTRAINT
                if math_adapter.ACTIVE
                else "Write a reusable instruction under 100 words. Require one complete Python implementation matching the supplied signature in a python code block. Do not include example answers, test cases, or specific task names."
            ],
        )
        pair = (optimizer.optimizer_system_prompt, optimizer._update_prompt(parameter))
        update_requests.append((i, optimizer, pair))
    updates = _ask([s + "\n\n" + m for _, _, (s, m) in update_requests], seed + 1, limit)
    items = []
    by_index = {
        i: (opt, pair, r)
        for (i, opt, pair), r in zip(update_requests, updates, strict=True)
    }
    for i, ((parameter, _), gradient) in enumerate(zip(graphs, gradients, strict=True)):
        info = {
            "method": "TextGrad",
            "gradient": gradient["text"],
            "instruction": instruction,
            "version": VERSIONS["textgrad"],
            "shard": i,
        }
        costs = [gradient]
        error = "empty or truncated gradient"
        if i in by_index:
            optimizer, pair, reply = by_index[i]
            costs.append(reply)
            error = "invalid TextGrad update"
            if (
                not reply["truncated"]
                and reply["text"].count("<IMPROVED_VARIABLE>") == 1
                and reply["text"].count("</IMPROVED_VARIABLE>") == 1
                and reply["text"].find("<IMPROVED_VARIABLE>")
                < reply["text"].find("</IMPROVED_VARIABLE>")
            ):
                optimizer.engine = _Replay(pair, reply["text"])
                optimizer.step()
                fresh = parameter.get_value().strip()
                if fresh and len(fresh) <= 1500 and fresh != instruction:
                    info["instruction"] = fresh
                    error = None
                else:
                    error = "unchanged, empty or oversized update"
        if limit != _TEXTGRAD_DEFAULT:
            info["max_tokens"] = limit
            for stage, row in zip(("gradient", "update"), costs):
                info[f"{stage}_tokens"] = int(row["output_tokens"])
                info[f"{stage}_truncated"] = bool(row["truncated"])
        items.append(
            _item(best, info, f"TextGrad 0.1.8 fit shard {i}", _cost(costs), error)
        )
    return items


class _Adapter:
    """DSPy task adapter replaying fit traces and batching independent proposals."""

    def __init__(self, feedback):
        self.fit = {x["prompt"]: x for x in feedback}
        self.prompts = []
        self.replies = None
        self.index = 0

    def __call__(self, lm, lm_kwargs, signature, demos, inputs):
        (field,) = signature.output_fields
        if field == "answer":
            return [{"answer": self.fit[inputs["task"]]["answer"]}]
        if field != "proposed_instruction":
            raise ValueError(f"unexpected proposal field {field}")
        context = "\n".join(
            f"{k}: {str(inputs[k])[:3900]}" for k in signature.input_fields
        )
        prompt = (
            signature.instructions
            + "\n"
            + context
            + (
                math_adapter.PROPOSAL
                if math_adapter.ACTIVE
                else "\nPropose one reusable Python solver instruction under 100 words. "
                "Require one complete implementation in a python code block matching the given signature. "
                "Output only the instruction, without task-specific names, code, answers or tests."
            )
        )
        if self.replies is None:
            self.prompts.append(prompt)
            return [{field: inputs["basic_instruction"]}]
        if self.prompts[self.index] != prompt:
            raise RuntimeError("upstream DSPy prompt drift")
        reply = self.replies[self.index]
        self.index += 1
        return [{field: reply["text"]}]


def _ground(dspy, best, feedback, seed, n):
    current = best.get("prompt_state", {}).get("instruction", CODE)
    lm = dspy.BaseLM("local/Qwen2.5-7B-Instruct", cache=False)
    adapter = _Adapter(feedback)
    program = dspy.Predict(dspy.Signature("task -> answer", current))
    train = [
        dspy.Example(
            task=r["prompt"],
            ok=bool(
                r["passed"]
                and r["answer"].strip()
                and len(r["answer"]) + len(r["prompt"]) <= 1400
            ),
        ).with_inputs("task")
        for r in feedback
    ]
    opt = dspy.MIPROv2(
        metric=lambda e, p, t: e.ok and p.answer == adapter.fit[e.task]["answer"],
        prompt_model=lm,
        task_model=lm,
        auto=None,
        num_candidates=n,
        max_bootstrapped_demos=2,
        max_labeled_demos=0,
        seed=seed,
    )
    opt.rng = random.Random(seed)
    with dspy.context(lm=lm, adapter=adapter):
        sets = opt._bootstrap_fewshot_examples(
            program,
            train,
            seed,
            None,
            num_fewshot_candidates=n,
            max_bootstrapped_demos=2,
            max_labeled_demos=0,
            max_errors=1,
            metric_threshold=None,
        )
        # The grounded proposer does not use proposal history. The first pass
        # serializes its queries, the second injects actual responses by position.
        state = opt.rng.getstate()
        args = (program, train, sets, 4, False, False, True, True, n)
        opt._propose_instructions(*args)
        # Upstream unconditionally replaces proposal zero with the incumbent.
        # Replay it directly so this does not spend an extra Qwen completion.
        adapter.replies = [{"text": current}, *_ask(adapter.prompts[1:], seed, 256)]
        opt.rng.setstate(state)
        instructions = opt._propose_instructions(*args)[0]
        if adapter.index != n:
            raise RuntimeError("unexpected grounded proposal count")
    return opt, program, sets[0], instructions[1:], adapter.replies[1:]


def _config(row):
    if row.get("parent") is None:
        return CODE, []
    state = row.get("prompt_state", {})
    if state.get("method") != "MIPROv2":
        raise ValueError("expected a single MIPROv2 search lineage")
    return state["instruction"], state["demos"]


def _mipro(best, history, feedback, seed, count):
    import dspy
    import optuna

    opt, program, sets, generated, replies = _ground(
        dspy, best, feedback, seed, count + 1
    )
    instructions = []
    demos = []

    def index(pool, value):
        if value not in pool:
            pool.append(value)
        return pool.index(value)

    observations = []
    for row in history:
        if not row.get("valid", True):
            continue
        instruction, examples = _config(row)
        observations.append(
            (
                index(instructions, instruction),
                index(demos, examples),
                float(row["score"]),
            )
        )
    for item, reply in zip(generated, replies, strict=True):
        if not reply["truncated"] and item.strip() and len(item) <= 1500:
            index(instructions, item.strip())
    for group in sets:
        index(demos, [[d.task, d.answer] for d in group])
    # Re-encode all historical trials against this round's growing categorical bank.
    space = {0: instructions}
    examples = {
        0: [[dspy.Example(task=q, answer=a) for q, a in batch] for batch in demos]
    }
    distributions = opt._get_param_distributions(program, space, examples)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = optuna.samplers.TPESampler(
            seed=seed % (2**32),
            multivariate=True,
            constant_liar=True,
            n_startup_trials=1,
            n_ei_candidates=6,
        )
    study = optuna.create_study(direction="maximize", sampler=sampler)
    used = set()
    for ins, demo, value in observations:
        params = {"0_predictor_instruction": ins, "0_predictor_demos": demo}
        study.add_trial(
            optuna.trial.create_trial(
                params=params, distributions=distributions, value=value
            )
        )
        used.add((ins, demo))
    records = []
    for _ in range(250):
        if len(records) == count or len(used) == len(instructions) * len(demos):
            break
        trial = study.ask()
        instance = program.deepcopy()
        _, params = opt._select_and_insert_instructions_and_demos(
            instance, space, examples, trial, {trial.number: {}}, trial.number
        )
        pair = (params["0_predictor_instruction"], params["0_predictor_demos"])
        if pair in used:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            continue
        used.add(pair)
        predictor = instance.predictors()[0]
        cases = [[d.task, d.answer] for d in predictor.demos]
        records.append(
            {
                "method": "MIPROv2",
                "instruction": predictor.signature.instructions,
                "demos": cases,
                "version": VERSIONS["dspy"],
                "optuna": VERSIONS["optuna"],
                "indices": params,
                "observations": len(observations),
                "bank": [len(instructions), len(demos)],
                "bootstrap_sets": len(sets),
                "nonempty_sets": sum(bool(group) for group in sets),
                "invalid_instructions": sum(
                    int(
                        r["truncated"] or not r["text"].strip() or len(r["text"]) > 1500
                    )
                    for r in replies
                ),
                "trial": trial.number,
            }
        )
    tokens, seconds = _cost(replies)
    out = []
    for i in range(count):
        info = records[i] if i < len(records) else {"method": "MIPROv2"}
        cost = (tokens // count + int(i < tokens % count), seconds / count)
        out.append(
            _item(
                best,
                info,
                f"MIPROv2 3.5.1 TPE slot {i}",
                cost,
                None if i < len(records) else "distinct proposal space exhausted",
            )
        )
    return out


def propose(
    method: str, history: list[dict], feedback: list[dict], seed: int, count: int = 5
) -> list[dict]:
    """Ask for one fixed batch. Only completed fit scores and fit traces enter."""
    if (
        method not in ("MIPROv2", "TextGrad")
        or not history
        or not feedback
        or count <= 0
    ):
        raise ValueError("missing fit history or unsupported prompt optimizer")
    if any(not math.isfinite(row["score"]) for row in history):
        raise ValueError("invalid fit score")
    if len({r["prompt"] for r in feedback}) != len(feedback):
        raise ValueError("duplicate feedback items")
    if any(
        set(r) != {"prompt", "passed", "status", "answer"}
        or type(r["passed"]) is not bool
        or any(not isinstance(r[key], str) for key in ("status", "prompt", "answer"))
        for r in feedback
    ):
        raise ValueError("only fit responses can enter proposal generation")
    # Only the fit archive can supply instruction state. Do not carry arbitrary
    # outer metadata, evaluations or task collections across this boundary.
    allowed = {"id", "parent", "code", "valid", "prompt_state", "score"}
    history = [{key: r[key] for key in allowed if key in r} for r in history]
    best = max((r for r in history if r.get("valid", True)), key=lambda r: r["score"])
    if method == "MIPROv2":
        fit_prompts = {r["prompt"] for r in feedback}
        for r in history:
            if any(
                q not in fit_prompts
                for q, _ in r.get("prompt_state", {}).get("demos", [])
            ):
                raise ValueError("demo outside the shared fit set")
    with _environment(method):
        if method == "TextGrad":
            candidates = _textgrad(best, feedback, seed, count)
        else:
            candidates = _mipro(best, history, feedback, seed, count)
    seen = {row["code"] for row in history}
    for candidate in candidates:
        code = candidate["code"]
        if candidate["valid"] and code in seen:
            candidate["valid"] = False
            candidate["description"] += " (duplicate)"
            candidate["prompt_state"]["failure"] = "duplicate"
        seen.add(code)
    return candidates
