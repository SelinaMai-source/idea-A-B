"""Interactive ALFWorld with Qwen thought and constrained command decoding.
The logged policy mixes 15% uniform mass per legal digit and deployment uses 2%.
Round scores are cumulative success within the first r+1 attempts. Train-only
Qwen reflection pairs are ranked by actual retry success. Retroformer uses
a reward-ranked retrospective LoRA objective. Four nuisance regimes are
sensitivity checks. Shrinkage and overlap change the DR estimand, so no
unqualified double-robustness guarantee is made."""

import gc
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from torch.nn import functional as F

from realv2.core import (
    LAB,
    chat,
    digest,
    generate,
    qwen,
    read,
    score,
    scored,
    tokenizer,
    write,
)
from realv2.paired import inference

from .common import restore, save, seed_all

FULL = "SN-DR-CR"
BASELINES = ("ReAct", "Reflexion", "Retroformer", "Outcome-Only")
METRICS = {f"sr{r}": 1 for r in range(6)}
OPTIONAL = ("Shrinkage", "Overlap")
DATA = LAB / "data/alfworld/json_2.1.1"


class Bridge:
    def __init__(self):
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        self.proc = subprocess.Popen(
            [
                LAB / "env/alf/bin/python",
                "-u",
                Path(__file__).with_name("alf_bridge.py"),
            ],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )

    def ask(self, **cmd):
        print(json.dumps(cmd), file=self.proc.stdin, flush=True)
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("ALFWorld bridge stopped")
        return json.loads(line)

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=20)
        self.proc.stdout.close()


def games(split):
    files = sorted(
        (DATA / split).glob("*/*/game.tw-pddl"), key=lambda x: digest(str(x))
    )
    if not files or split == "valid_unseen" and len(files) != 134:
        raise ValueError(f"Missing games for {split}")
    return files


def featurize(obs, goal, action, history, t):
    words = set(action.lower().split())
    return [
        t / 30,
        len(history) / 30,
        len(words & set(goal.lower().split())),
        len(words & set(obs.lower().split())),
        history.count(action),
        int("nothing happens" in obs.lower()),
        int("you are carrying" in obs.lower()),
        *[
            int(action.startswith(k))
            for k in (
                "go",
                "take",
                "put",
                "open",
                "close",
                "clean",
                "heat",
                "cool",
                "use",
                "look",
                "examine",
            )
        ],
    ]


def crossfit(episodes, seed):
    x, y, group, p = [], [], [], []
    for i, e in enumerate(episodes):
        for step in e["steps"]:
            x.append(step["x"])
            y.append(int(e["won"]))
            group.append(i)
            p.append(step["p"])
    x, y, group, p = map(np.asarray, (x, y, group, p))
    if not x.size:
        raise ValueError("No logged interactions")
    q = np.zeros(len(x))
    for fit, hold in GroupKFold(4).split(x, y, group):
        est = ExtraTreesRegressor(
            n_estimators=80, min_samples_leaf=5, random_state=seed, n_jobs=2
        )
        q[hold] = est.fit(x[fit], y[fit]).predict(x[hold])
    return q, y, p


def dr(q, y, p, overlap=True, shrink=True, regularizer=1.0):
    raw = (y - q) / np.maximum(p, 1e-8)
    lam = (
        float(np.var(q) / (np.var(q) + regularizer * np.var(raw) + 1e-12))
        if shrink
        else 1.0
    )
    w = p * (1 - p) if overlap else np.ones_like(p)
    inv = w / np.maximum(p, 1e-8)
    z = max(1e-8, float(inv.mean()))
    return q + lam * inv * (y - q) / z, lam, z


def fit_models(episodes, seed, rev):
    q, y, p = crossfit(episodes, seed)
    uniform = np.array([1 / s["n"] for e in episodes for s in e["steps"]])
    regimes = {}
    for qname, mu in (("crossfit", q), ("constant", np.full_like(q, float(y.mean())))):
        for name, b in (("logged", p), ("uniform", uniform)):
            values, lam, z = dr(mu, y, b)
            regimes[qname + "_" + name] = {
                "mean": float(values.mean()),
                "variance": float(values.var()),
                "mse_to_logged_outcome": float(np.mean((values - y) ** 2)),
                "lambda": lam,
            }
    regularizer = (1.0, 0.5, 2.0)[rev]
    stats = {}
    for overlap in (False, True):
        for shrink in (False, True):
            _, lam, z = dr(q, y, p, overlap, shrink, regularizer)
            stats[overlap, shrink] = (lam, z)
    x = [s["x"] for e in episodes for s in e["steps"]]
    model = ExtraTreesRegressor(
        n_estimators=80, min_samples_leaf=5, random_state=seed, n_jobs=2
    ).fit(x, y)
    return model, stats, regimes


def retry_audit(outcomes, seed, rev):
    """Finite-sample policy evaluation on the three actual reflection retries.

    Fix the realized attempts (including environment and decoding randomness).
    Reveal one attempt per task according to a known randomized logging design.
    Uniform policy value is known from the complete set of interventions.
    Oracle outcomes are used solely for this offline audit.
    """
    if not outcomes:
        return {
            "trials": 0,
            "target": 0.0,
            **{
                a + "/" + b + d: 0.0
                for a in ("oracle", "pooled")
                for b in ("logged", "uniform")
                for d in ("/aipw_bias", "/aipw_rmse", "/shrunk_bias", "/shrunk_rmse")
            },
        }
    y = np.asarray(outcomes, dtype=float)
    n, k = y.shape
    logging = np.array([0.6, 0.3, 0.1])
    # Repeated random masking uses only real, complete retry outcomes.
    a = np.random.default_rng(seed).choice(k, size=(512, n), p=logging)
    observed = y[np.arange(n), a]
    report = {"trials": n, "target": float(y.mean())}
    # Leave one entire task out when forming the misspecified predictor.
    pooled = (y.sum() - y.sum(1, keepdims=True)) / max(1, k * (n - 1))
    for qname, mu in (("oracle", y), ("pooled", np.broadcast_to(pooled, y.shape))):
        base = mu.mean()
        selected = mu[np.arange(n), a]
        for pname, prob in (
            ("logged", logging[a]),
            ("uniform", np.full_like(observed, 1 / k)),
        ):
            raw = (observed - selected) / prob
            var = selected.var(1)
            lam = var / (var + (1.0, 0.5, 2.0)[rev] * raw.var(1) + 1e-12)
            weight = prob * (1 - prob)
            aipw = base + raw.mean(1) / k
            adjusted = base + lam * (raw * weight).sum(1) / (weight / prob).sum(1)
            for method, scores in (("aipw", aipw), ("shrunk", adjusted)):
                err = scores - report["target"]
                key = f"{qname}/{pname}/{method}"
                report[key + "_bias"] = float(err.mean())
                report[key + "_rmse"] = float(np.sqrt((err**2).mean()))
    return report


def root_step(model, stats, episode, method, removed):
    q = model.predict([s["x"] for s in episode["steps"]])
    p = np.array([s["p"] for s in episode["steps"]])
    idx = np.arange(len(q))
    if method == "Outcome-Only":
        value = q
    else:
        overlap = "Overlap" not in removed
        lam, z = stats[overlap, "Shrinkage" not in removed]
        w = p * (1 - p) if overlap else np.ones_like(p)
        value = q + lam * w * (float(episode["won"]) - q) / (z * p.clip(1e-8))
    # Largest deterioration after a command, with the observed terminal outcome.
    return int(idx[np.argmax(value - np.r_[value[1:], float(episode["won"])])])


def transcript(e):
    return "\n".join(
        f"{j}: {s['action']} -> {s['after'][:120]}" for j, s in enumerate(e["steps"])
    )


def advice_prompt(e, root=None):
    focus = (
        ""
        if root is None
        else f"Focus on step {root}: {e['steps'][root]['action']}. Identify its consequence and a better action. "
    )
    return f"Household task failed. {focus}Give a concrete revised plan for the next attempt in under 60 words.\n{e['goal']}\n{transcript(e)[-2200:]}\n{focus}"


@torch.inference_mode()
def text(model, tok, prompt, seed, n=64):
    y = generate(model, tok, [chat(tok, prompt)[-1200:]], seed, n)
    return tok.decode(y[0], skip_special_tokens=True).strip()


@torch.inference_mode()
def act(model, tok, prompt, legal, seed, epsilon=0.02):
    if not legal or len(legal) > 999:
        raise ValueError("Invalid action set")
    width = len(str(len(legal) - 1))
    codes = [str(i).zfill(width) for i in range(len(legal))]
    choices = "\n".join(f"{code} {cmd}" for code, cmd in zip(codes, legal, strict=True))
    prompt = prompt + "\nAllowed actions:\n" + choices
    thought = text(
        model, tok, prompt + "\nThink briefly about the next action.", seed, 20
    )
    ids = chat(
        tok,
        prompt
        + "\nThought: "
        + thought
        + "\nReply only with the number of the best action.",
    )

    def digit_dist(prefix, digits):
        x = torch.tensor(
            [ids + tok.encode(prefix, add_special_tokens=False)], device="cuda"
        )
        tokens = [tok.encode(d, add_special_tokens=False) for d in digits]
        if any(len(t) != 1 for t in tokens):
            raise ValueError("Tokenizer must support individual digits")
        logits = (
            model(x, use_cache=False, logits_to_keep=1)
            .logits[0, -1, [t[0] for t in tokens]]
            .float()
        )
        return (logits / 0.65).softmax(0).cpu().numpy().astype(float)

    j, propensity = choose_code(codes, digit_dist, seed, epsilon)
    return legal[j], propensity, thought


def choose_code(codes, digit_dist, seed, epsilon=0.02):
    # Qwen splits multi-digit numbers. Sample a legal prefix at each position
    # and log the product of the actual conditional sampling probabilities.
    rng = np.random.default_rng(seed)
    prob = 1.0
    prefix = ""
    for i in range(len(codes[0])):
        digits = sorted({code[i] for code in codes if code.startswith(prefix)})
        p = (1 - epsilon) * digit_dist(prefix, digits) + epsilon / len(digits)
        p /= p.sum()
        j = rng.choice(len(digits), p=p)
        prob *= float(p[j])
        prefix += digits[j]
    return int(prefix), prob


INSTRUCTIONS = (
    "Solve this household task by reasoning and taking one legal action at a time.",
    "Complete the household goal. Choose one admissible next action at each step.",
    "Work through this household task step by step using the available commands.",
    "Achieve the specified household goal. Reason about the observation and choose a legal command.",
)


def play(env, model, tok, game, memory, seed, file, variant=0):
    if file.exists():
        return read(file)
    # Deliberately change the real legal-action sampling policy between logging and deployment.
    epsilon = 0.15 if file.parent.name in ("fit", "retry") else 0.02
    s = env.ask(game=str(game))
    goal = s["obs"]
    partial = file.with_suffix(".steps")
    steps = read(partial) if partial.exists() else []
    for record in steps:
        s = env.ask(act=record["action"])
        if s["obs"] != record["after"]:
            raise RuntimeError("Different observation on trajectory replay")
    for t in range(len(steps), 30):
        if s["won"] or s["done"]:
            break
        history = [r["action"] for r in steps]
        trace = "\n".join(r["action"] + " -> " + r["after"][:140] for r in steps[-8:])
        prompt = f"{INSTRUCTIONS[variant]}\n{goal}\nPrior reflection: {memory}\nHistory:\n{trace}\nCurrent observation: {s['obs']}"
        a, p, thought = act(model, tok, prompt, s["legal"], seed + t, epsilon)
        f = featurize(s["obs"], goal, a, history, t)
        n = len(s["legal"])
        s = env.ask(act=a)
        steps.append(
            {
                "x": f,
                "action": a,
                "thought": thought,
                "p": p,
                "n": n,
                "epsilon": epsilon,
                "after": s["obs"],
            }
        )
        write(partial, steps)
    obj = {"goal": goal, "steps": steps, "won": bool(s["won"])}
    write(file, obj)
    partial.unlink(missing_ok=True)
    return obj


def train_adapter(model, tok, pairs, folder, seed):
    if not pairs:
        print("No strict reward-ranked pairs. No DPO update is possible.", flush=True)
        return 0
    path = folder / "reflection.pt"
    from peft import get_peft_model_state_dict, set_peft_model_state_dict

    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-5)
    begin = 0
    if path.exists():
        state = restore(path)
        set_peft_model_state_dict(model, state["adapter"])
        opt.load_state_dict(state["opt"])
        begin = state["step"]
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    rows = [
        {
            "prompt_input_ids": chat(tok, prompt)[-512:],
            "chosen_input_ids": tok.encode(pos)[:96] + [tok.eos_token_id],
            "rejected_input_ids": tok.encode(neg)[:96] + [tok.eos_token_id],
        }
        for prompt, pos, neg in pairs
    ]
    with model.disable_adapter():
        scored(model, rows, tok.pad_token_id, folder / "reference")
    model.train()
    for i in range(begin, 2 * len(pairs)):
        row = rows[i % len(rows)]
        a, b = row["ref_chosen_logps"], row["ref_rejected_logps"]
        x, y = score(model, [row], tok.pad_token_id)
        loss = -F.logsigmoid(0.1 * (x - y - a + b)).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % 4 == 0 or i + 1 == 2 * len(pairs):
            save(
                path,
                {
                    "adapter": get_peft_model_state_dict(model),
                    "opt": opt.state_dict(),
                    "step": i + 1,
                },
            )
    model.eval()
    return len(pairs)


def run(job, smoke=False):
    env = Bridge()
    try:
        return conduct(job, env, smoke)
    finally:
        env.close()


def method_dir(job, m):
    if m in BASELINES:
        return job.base / job.key / job.phase / str(job.seed) / "controls" / m
    return job.folder / m


def paired_test(jobs):
    names = list(read(jobs[0].folder / "metrics.json"))
    design = [
        (str(g.relative_to(DATA)), v) for g in games("valid_unseen") for v in range(4)
    ]
    scores = {}
    for m in names:
        panel = []
        for job in jobs:
            rows = read(method_dir(job, m) / "paired.json")
            if [(r["task"], r["variant"]) for r in rows] != design:
                raise ValueError("ALFWorld unmatched prompts")
            panel.append([r["first"] for r in rows])
        scores[m] = np.asarray(panel)
    return inference(
        {
            f"{m}/sr{r}": (scores[FULL] <= r).mean(0) - (scores[m] <= r).mean(0)
            for m in names
            if m != FULL
            for r in range(6)
        },
        clusters=[g for g, _ in design],
    )


def examples(job):
    root = job.base / job.key / job.phase / str(job.seed)
    folder = method_dir(job, FULL)
    rows = read(folder / "paired.json")
    examples = []
    for i, r in enumerate(rows[:4]):
        final = min(5, r["first"])
        attempt = read(
            root / f"initial/{i}.json"
            if not final
            else folder / f"attempts/{i}-{final}.json"
        )
        examples.append(
            {
                **r,
                "first": r["first"] if r["first"] < 6 else None,
                "seed": job.seed,
                "actions": [s["action"] for s in attempt["steps"]],
                "won": attempt["won"],
            }
        )
    return examples


def conduct(job, env, smoke=False):
    tok = tokenizer()
    model = qwen().eval()
    games_fit = games("train")[: 128 if job.testing else 48]
    tasks = games("valid_unseen") if job.testing else games("valid_seen")[:24]
    root = job.base / job.key / job.phase / str(job.seed)
    logged = [
        play(env, model, tok, file, "", job.rng("fit" + str(i)), root / f"fit/{i}.json")
        for i, file in enumerate(games_fit)
    ]
    if not all(s["epsilon"] == 0.15 for e in logged for s in e["steps"]):
        raise RuntimeError("Incorrect behavior propensities")
    q, stats, regimes = fit_models(logged, job.seed, job.rev)
    variation = len({e["won"] for e in logged}) > 1
    if not variation:
        print(
            "No return variation. Attribution is unidentified and the gate must fail.",
            flush=True,
        )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    out = {}
    names = (
        [FULL, "Outcome-Only"]
        if smoke
        else [*BASELINES, FULL, *["No-" + k for k in OPTIONAL if k not in job.removed]]
    )
    for m in names:
        folder = method_dir(job, m)
        if (folder / "result.json").exists():
            out[m] = read(folder / "result.json")
            continue
        job.event(m)
        seed_all(job.seed)
        model = get_peft_model(
            qwen(),
            LoraConfig(
                r=16,
                lora_alpha=32,
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "up_proj",
                    "down_proj",
                    "gate_proj",
                ],
                task_type="CAUSAL_LM",
            ),
        ).eval()
        disabled = set(job.removed) | {m.removeprefix("No-")}

        def critique(e, m=m, disabled=disabled):
            if m in ("Reflexion", "Retroformer"):
                return advice_prompt(e)
            return advice_prompt(e, root_step(q, stats, e, m, disabled))

        pairs = []
        retries = []
        if m not in ("ReAct", "Reflexion"):
            for i, e in enumerate(logged):
                if e["won"]:
                    continue
                prompt = critique(e)
                ranked = []
                for trial in range(3):
                    seed = job.rng(f"fit-{i}-{trial}")
                    memory = text(model, tok, prompt, seed)
                    retry = play(
                        env,
                        model,
                        tok,
                        games_fit[i],
                        memory,
                        job.rng(f"retry-{i}"),
                        folder / f"retry/{i}-{trial}.json",
                    )
                    ranked.append((retry["won"], memory))
                retries.append([int(hit) for hit, _ in ranked])
                ranked.sort()
                if ranked[0][0] != ranked[-1][0]:
                    pairs.append((prompt, ranked[-1][1], ranked[0][1]))
            train_adapter(model, tok, pairs, folder, job.seed)
        won = []
        panel = [(game, v) for game in tasks for v in range(4 if job.testing else 1)]
        for i, (game, variant) in enumerate(panel):
            history = []
            first = 6
            for r in range(6):
                seed = job.rng(f"eval-{i}-{r}")
                # Every method uses the same unmodified base actor.
                with model.disable_adapter():
                    e = play(
                        env,
                        model,
                        tok,
                        game,
                        "\n".join(history[-3:]),
                        seed,
                        root / f"initial/{i}.json"
                        if r == 0
                        else folder / f"attempts/{i}-{r}.json",
                        variant=variant,
                    )
                if not all(s["epsilon"] == 0.02 for s in e["steps"]):
                    raise RuntimeError("Incorrect evaluation propensities")
                if e["won"]:
                    first = r
                    break
                if m != "ReAct" and r < 5:
                    history.append(text(model, tok, critique(e), seed + 77))
            won.append(first)
        write(
            folder / "paired.json",
            [
                {"task": str(g.relative_to(DATA)), "variant": v, "first": hit}
                for (g, v), hit in zip(panel, won, strict=True)
            ],
        )
        result = {f"sr{r}": float(np.mean(np.array(won) <= r)) for r in range(6)}
        result.update(
            {
                "tasks": len(tasks),
                "prompts": len(won),
                "reward_pairs": len(pairs),
                "train_variation": int(variation),
                "has_pairs": int(bool(pairs)),
            }
        )
        if m == FULL:
            audit = retry_audit(retries, job.seed, job.rev)
            result.update({"replay/" + key: v for key, v in audit.items()})
            result.update(
                {f"regime/{k}/{j}": v for k, a in regimes.items() for j, v in a.items()}
            )
        write(folder / "result.json", result)
        out[m] = result
        del model
        gc.collect()
        torch.cuda.empty_cache()
    return out


def gate(means, removed):
    failed = [
        k
        for k in OPTIONAL
        if k not in removed and means[FULL]["sr5"] <= means["No-" + k]["sr5"]
    ]
    if means[FULL]["sr5"] <= means["Outcome-Only"]["sr5"]:
        failed.append("Outcome-Only")
    if means[FULL]["train_variation"] < 1:
        failed.append("No train return variation")
    if (
        min(v["has_pairs"] for m, v in means.items() if m not in ("ReAct", "Reflexion"))
        < 1
    ):
        failed.append("No reward contrast")
    return failed
