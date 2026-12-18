"""Task-cross-fitted conditional DR correction in the official interactive ALFWorld environment."""

import os, json, subprocess, gc
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from peft import LoraConfig, get_peft_model
from realv2.core import LAB, read, write, chat, digest, qwen, tokenizer
from realv2.panel import reflection as old
from realv2.panel.common import seed_all
from .base import allow

STAGE = "08"
FULL = "SN-DR-CR-v3"
ABLATIONS = ["No-Overlap", "No-Shrinkage", "Outcome-Only", "IPW-Only"]
BASE = ["ReAct", "Reflexion", "Retroformer"]
METHODS = [*BASE, *ABLATIONS, FULL]
METRICS = {"sr5": 1, "attribution": 1}
PRIMARY = "sr5"
ABL_METRICS = list(METRICS)
CHECK_FIELDS = ("scores", "active")
ROUNDS = [
    "Use the nearest 96 cross-fitted logged states with overlap weights and plug-in shrinkage.",
    "Broaden local support to 192 states to reduce residual variance.",
    "Expand the mixed-policy log and use 256 neighbors to address support gaps.",
]
PROTOCOL = """The official ALFWorld TextWorld bridge executes legal Qwen2.5-7B-Instruct actions for up to 30 commands per attempt. Development uses 12 valid_seen games. Locked evaluation uses all 134 valid_unseen games. Round success is cumulative through the indicated attempt, from round 0 through round 5. Action codes are greedy at deployment. During logging, temperature and exploration depend on the observed failure history and episode. The probabilities include every digit of the selected command.

Outcome models are cross-fitted by training game. Local overlap weights multiply one-step greedy target ratios. The Hájek residual divides by their sum. The shrinkage coefficient is the empirical variance of the direct contributions divided by the sum of the empirical direct and importance contribution variances. Unsupported neighborhoods fall back to the direct estimate. The estimand is a local one-step intervention under the logging continuation. These corrections cannot identify a whole greedy trajectory under arbitrary hidden confounding. Four nuisance regimes report sensitivity to degraded outcome and propensity inputs. They do not constitute a proof of double robustness.

A rank-16 QLoRA reflection adapter learns from strict reward-ranked retries on training games only. Retroformer uses the same retrospective DPO implementation without an attributed step. ReAct has no reflection. Reflexion uses an untrained reflection prompt. Initial greedy attempts are shared. For failed initial episodes, a separate TextWorld planner replays the executed commands after action selection. The reference is the first maximal increase in remaining plan length plus elapsed action cost. Accuracy measures exact agreement with this operational proxy, not expert human root-cause annotations. The three baselines receive a post-hoc prompted step estimate for this diagnostic only. Planner outputs never enter actor, reflection or fitting prompts."""

# Executed in the isolated ALFWorld interpreter. Evaluation only.
PLANNER = """
import contextlib, json, os, signal, sys
from pathlib import Path
# The native planner can spend several minutes on a single state.
signal.signal(signal.SIGALRM, signal.SIG_DFL)
signal.alarm(1800)
with contextlib.redirect_stdout(sys.stderr):
 import textworld
 from alfworld.agents.environment.alfred_tw_env import AlfredDemangler,AlfredInfos
 d=json.load(sys.stdin)
 dest=Path(d['progress'])
 dist=d['prefix']
 saved=len(dist)
 def record(index,s):
  if index<saved:
   return
  dist.append(len(s.policy_commands))
  tmp=dest.with_suffix('.writing')
  with tmp.open('w') as f:
   json.dump(dict(trace=d['trace'],lengths=dist),f)
   f.flush()
   os.fsync(f.fileno())
  tmp.replace(dest)
  print('planner',dest.stem,index,'of',len(d['steps']),file=sys.stderr,flush=True)
 env=textworld.start(d['game'],textworld.EnvInfos(won=True,admissible_commands=True,policy_commands=(saved==0),extras=['gamefile']),wrappers=[AlfredDemangler(shuffle=False),AlfredInfos])
 try:
  s=env.reset()
  record(0,s)
  for index,a in enumerate(d['steps'],1):
   signal.alarm(1800)
   if a['action'] not in s.admissible_commands:
    raise ValueError('inadmissible replay command')
   env.request_infos.policy_commands=index>=saved
   s,_,_=env.step(a['action'])
   if s.feedback!=a['after']:
    raise ValueError('planner observation drift')
   record(index,s)
 finally:
  env.close()
signal.alarm(0)
print(json.dumps(dist))
"""


def planner_input(game, e, progress):
    import hashlib

    steps = [{k: r[k] for k in ("action", "after")} for r in e["steps"]]
    trace = digest(
        json.dumps(
            [hashlib.sha256(game.read_bytes()).hexdigest(), steps], sort_keys=True
        )
    )
    progress.parent.mkdir(parents=True, exist_ok=True)
    prefix = []
    if progress.exists():
        state = read(progress)
        prefix = state["lengths"]
        if (
            state["trace"] != trace
            or not isinstance(prefix, list)
            or len(prefix) > len(steps) + 1
            or any(type(x) is not int or x < 0 for x in prefix)
        ):
            raise ValueError("invalid planner checkpoint")
    return dict(
        game=str(game), steps=steps, trace=trace, prefix=prefix, progress=str(progress)
    )


def plan(game, e, progress):
    payload = planner_input(game, e, progress)
    out = subprocess.run(
        [LAB / "env/alf/bin/python", "-c", PLANNER],
        input=json.dumps(payload),
        text=True,
        env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        | {"CUDA_VISIBLE_DEVICES": ""},
        stdout=subprocess.PIPE,
        timeout=1800 * (len(e["steps"]) + 2),
        check=True,
    )
    raw = out.stdout.strip().splitlines()[-1]
    d = json.loads(raw)
    if len(d) != len(e["steps"]) + 1 or d != planner_input(game, e, progress)["prefix"]:
        raise ValueError("planner replay failed")
    return plan_target(d)


def plan_target(d):
    if not d[0]:
        return None
    # An absent plan after a nonterminal action has maximal regret.
    regret = np.diff(np.asarray(d)) + 1
    for i, n in enumerate(d[1:]):
        if not n:
            return i
    return int(np.argmax(regret))


def sn(q, reward, p, matched, overlap=True, shrink=True):
    q, y, p, a = map(lambda z: np.asarray(z, dtype=float), (q, reward, p, matched))
    if not np.isfinite([q, y, p, a]).all() or np.any((p <= 0) | (p > 1)):
        raise ValueError("bad support")
    weights = p * (1 - p) if overlap else np.ones_like(p)
    rho = weights * a / p
    if rho.sum() == 0:
        return 0.0, 0.0, 0.0, 0.0
    norm = rho / rho.mean()
    vq = float(np.var(q))
    vi = float(np.var(norm * y))
    lam = vq / (vq + vi) if vq + vi else 0.0
    if not shrink:
        lam = 1.0
    return (
        float(lam * np.mean(norm * (y - q))),
        float(np.mean(norm * y)),
        float(lam),
        float(rho.sum() ** 2 / (rho @ rho)),
    )


class Attribution:
    def __init__(self, episodes, seed, rev):
        entries = [(i, e["won"], s) for i, e in enumerate(episodes) for s in e["steps"]]
        self.x = np.asarray([s["x"] for _, _, s in entries], float)
        self.y = np.asarray([float(y) for _, y, _ in entries])
        self.groups = np.array([g for g, _, _ in entries])
        self.p = np.asarray([s["p"] for _, _, s in entries])
        self.agree = np.array([s["matched"] for _, _, s in entries])
        self.uniform = np.array([1.0 / s["n"] for _, _, s in entries])
        self.q = np.zeros(len(entries))
        self.flat = np.zeros(len(entries))

        def estimator():
            return ExtraTreesRegressor(
                n_estimators=64, min_samples_leaf=5, random_state=seed, n_jobs=1
            )

        for fit, test in GroupKFold(4).split(self.x, self.y, self.groups):
            self.q[test] = (
                estimator().fit(self.x[fit], self.y[fit]).predict(self.x[test])
            )
            self.flat[test] = self.y[fit].mean()
        self.model = estimator().fit(self.x, self.y)
        self.scale = np.maximum(0.1, self.x.std(0))
        self.neighbors = NearestNeighbors(
            n_neighbors=min(len(self.x), [96, 192, 256][rev]), algorithm="kd_tree"
        ).fit(self.x / self.scale)

    def rank(self, e, method, poor_q=False, poor_p=False):
        x = np.array([s["x"] for s in e["steps"]])
        q = self.flat if poor_q else self.q
        dm = np.full(len(x), self.y.mean()) if poor_q else self.model.predict(x)
        p = self.uniform if poor_p else self.p
        stats = []
        for ids in self.neighbors.kneighbors(x / self.scale, return_distance=False):
            stats.append(
                sn(
                    q[ids],
                    self.y[ids],
                    p[ids],
                    self.agree[ids],
                    method != "No-Overlap",
                    method != "No-Shrinkage",
                )
            )
        correction, ipw, lam, ess = np.array(stats).T
        if method == "Outcome-Only":
            v = dm
        elif method == "IPW-Only":
            v = ipw
        else:
            v = dm + correction
        j = int(np.argmax(v - np.r_[v[1:], float(e["won"])]))
        return j, dict(
            shrinkage=float(lam.mean()),
            ess=float(ess.mean()),
            active=float(np.mean(np.abs(correction) > 1e-10)),
        )


@torch.inference_mode()
def choose(
    net, tok, prompt, legal, rng=None, temperature=0.8, epsilon=0.1, reason=True
):
    if not legal:
        raise ValueError("no commands")
    width = len(str(len(legal) - 1))
    codes = [str(j).zfill(width) for j in range(len(legal))]
    choices = "\n".join(c + " " + a for c, a in zip(codes, legal, strict=True))
    text = prompt + "\nAvailable choices\n" + choices
    thought = ""
    if reason:
        tokens = torch.tensor(
            [chat(tok, text + "\nThink briefly about the next action.")[-1800:]],
            device="cuda",
        )
        thought = tok.decode(
            net.generate(
                tokens,
                do_sample=False,
                max_new_tokens=8,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )[:, tokens.size(1) :][0],
            skip_special_tokens=True,
        )
    ids = chat(
        tok,
        text + "\nThought " + thought + "\nReturn just the number of the best choice.",
    )[-2600:]
    p = 1.0
    match = True
    code = ""
    for i in range(width):
        digits = sorted({c[i] for c in codes if c.startswith(code)})
        if len(digits) == 1:
            code += digits[0]
            continue
        tokens = [tok.encode(d, add_special_tokens=False) for d in digits]
        if max(map(len, tokens)) != 1:
            raise ValueError("digit segmentation")
        x = torch.tensor(
            [ids + tok.encode(code, add_special_tokens=False)], device="cuda"
        )
        logits = (
            net(x, use_cache=False, logits_to_keep=1)
            .logits[0, -1, [a[0] for a in tokens]]
            .float()
        )
        greedy = int(logits.argmax())
        if rng is None:
            j = greedy
        else:
            probs = (1 - epsilon) * (logits / temperature).softmax(
                0
            ).cpu().numpy().astype(float) + epsilon / len(digits)
            probs /= probs.sum()
            j = int(rng.choice(len(digits), p=probs))
            p *= float(probs[j])
        match = match and j == greedy
        code += digits[j]
    return legal[int(code)], p, match


def play(bridge, net, tok, game, memory, seed, file, logging=False, variant=0):
    if file.exists():
        return read(file)
    state = bridge.ask(game=str(game))
    goal = state["obs"]
    partial = file.with_suffix(".steps")
    steps = read(partial) if partial.exists() else []
    for rec in steps:
        state = bridge.ask(act=rec["action"])
        if state["obs"] != rec["after"]:
            raise ValueError("replay drift")
    for t in range(len(steps), 30):
        if state["won"] or state["done"]:
            break
        history = [s["action"] for s in steps]
        log = "\n".join(s["action"] + " -> " + s["after"][:120] for s in steps[-8:])
        prompt = (
            old.INSTRUCTIONS[variant]
            + "\n"
            + goal
            + "\nPrevious reflection "
            + memory
            + "\nActions\n"
            + log
            + "\nObservation "
            + state["obs"]
        )
        hard = (
            len(history) != len(set(history))
            or "nothing happens" in state["obs"].lower()
        )
        epsilon = 0.22 if hard else 0.04
        temp = (1.1 if hard else 0.55) + 0.1 * (seed % 3)
        rng = np.random.default_rng(seed + t) if logging else None
        a, p, hit = choose(net, tok, prompt, state["legal"], rng, temp, epsilon)
        features = old.featurize(state["obs"], goal, a, history, t)
        n = len(state["legal"])
        state = bridge.ask(act=a)
        steps.append(
            dict(
                action=a,
                after=state["obs"],
                x=features,
                n=n,
                p=p,
                matched=hit,
                temperature=temp if logging else 0.0,
                epsilon=epsilon if logging else 0.0,
            )
        )
        write(partial, steps)
    out = dict(goal=goal, steps=steps, won=bool(state["won"]))
    write(file, out)
    partial.unlink(missing_ok=True)
    print(file.parent.name, file.name, len(steps), out["won"], flush=True)
    return out


def conduct(root, phase, seed, rev, bridge, planner):
    seed_all(seed)
    tok = tokenizer()
    net = get_peft_model(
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
    path = root / phase / str(seed)
    games = old.games("train")[: (128 if phase == "test" else (48 if rev == 2 else 32))]
    tasks = (
        old.games("valid_unseen") if phase == "test" else old.games("valid_seen")[:12]
    )

    def rnd(name):
        return int(digest(f"{phase}/{seed}/{name}")[:8], 16)

    with net.disable_adapter():
        logged = [
            play(
                bridge,
                net,
                tok,
                g,
                "",
                rnd("log" + str(i)),
                path / f"fit/{i}.json",
                True,
            )
            for i, g in enumerate(games)
        ]
        attr = Attribution(logged, seed, rev)
        pairs = []
        for i, e in enumerate(logged):
            if e["won"]:
                continue
            prompt = old.advice_prompt(e)
            ranked = []
            for attempt in range(3):
                mem_file = path / f"memory/{i}-{attempt}.json"
                if not mem_file.exists():
                    write(
                        mem_file, old.text(net, tok, prompt, rnd(f"crit-{i}-{attempt}"))
                    )
                memory = read(mem_file)
                outcome = play(
                    bridge,
                    net,
                    tok,
                    games[i],
                    memory,
                    rnd(f"retry-{i}"),
                    path / f"retry/{i}-{attempt}.json",
                )
                ranked.append((int(outcome["won"]), memory))
            ranked.sort()
            if ranked[0][0] < ranked[-1][0] and ranked[0][1] != ranked[-1][1]:
                pairs.append((prompt, ranked[-1][1], ranked[0][1]))
    adapter = path / ("extended" if len(games) == 48 else "regular")
    if pairs:
        old.train_adapter(net, tok, pairs, adapter, seed)
    net.eval()
    result = {m: [] for m in METHODS}
    attribution = {m: [] for m in METHODS}
    diagnostics = []
    regimes = {str((q, p)): [] for q in (0, 1) for p in (0, 1)}
    identified = []
    for i, game in enumerate(tasks):
        with net.disable_adapter():
            initial = play(
                bridge,
                net,
                tok,
                game,
                "",
                rnd("eval" + str(i)),
                path / f"initial/{i}.json",
            )
        if initial["won"]:
            for m in METHODS:
                result[m].append(0)
            continue
        file = path / f"oracle/{i}.json"
        # Fit and deploy without planner feedback. The isolated CPU worker only
        # reads completed initial trajectories. Consume its label after retries.
        pending = (
            None
            if file.exists()
            else planner.submit(plan, game, initial, file.with_suffix(".progress"))
        )
        for m in METHODS:
            previous = initial
            memories = []
            first = 6
            folder = path / ("shared" if m in BASE and rev < 2 else f"r{rev}") / m
            for r in range(1, 6):
                if m != "ReAct":
                    idx = None if m in BASE else attr.rank(previous, m)[0]
                    prompt = old.advice_prompt(previous, idx)
                    f = folder / f"critique/{i}-{r}.json"
                    if not f.exists():
                        with (
                            net.disable_adapter() if m == "Reflexion" else nullcontext()
                        ):
                            write(f, old.text(net, tok, prompt, rnd(f"mem-{i}-{r}")))
                    memories.append(read(f))
                with net.disable_adapter():
                    previous = play(
                        bridge,
                        net,
                        tok,
                        game,
                        "\n".join(memories[-3:]),
                        rnd(f"eval-{i}-{r}"),
                        folder / f"episodes/{i}-{r}.json",
                        variant=r % 4,
                    )
                if previous["won"]:
                    first = r
                    break
            result[m].append(first)
        if pending is not None:
            write(file, pending.result())
        target = read(file)
        if target is not None:
            identified.append(i)
            for q in (0, 1):
                for p in (0, 1):
                    pred, diag = attr.rank(initial, FULL, q, p)
                    regimes[str((q, p))].append(int(pred == target))
                    if not q and not p:
                        diagnostics.append(diag)
        for m in METHODS:
            if target is not None:
                if m in BASE:
                    prompt = (
                        initial["goal"]
                        + "\n"
                        + old.transcript(initial)
                        + "\nWhich step most damaged progress?"
                    )
                    with net.disable_adapter() if m != "Retroformer" else nullcontext():
                        answer, _, _ = choose(
                            net,
                            tok,
                            prompt,
                            [str(j) for j in range(len(initial["steps"]))],
                            reason=False,
                        )
                        pred = int(answer)
                else:
                    pred = attr.rank(initial, m)[0]
                attribution[m].append(int(pred == target))
    if not identified:
        raise RuntimeError("No labelable round-zero failures")
    rounds = {
        m: [float((np.array(v) <= r).mean()) for r in range(6)]
        for m, v in result.items()
    }
    scores = {
        m: dict(sr5=rounds[m][-1], attribution=float(np.mean(attribution[m])))
        for m in METHODS
    }
    clusters = {
        "sr5": {
            "ids": list(range(len(tasks))),
            **{m: [int(i < 6) for i in v] for m, v in result.items()},
        },
        "attribution": {"ids": identified, **attribution},
    }
    diag = {k: float(np.mean([r[k] for r in diagnostics])) for k in diagnostics[0]}
    diag.update(
        tasks=len(tasks),
        labelled=len(identified),
        training_games=len(logged),
        retry_pairs=len(pairs),
        successes=sum(int(e["won"]) for e in logged),
    )
    active = int(
        bool(pairs)
        and 0 < diag["successes"] < len(logged)
        and diag["active"] > 0
        and 0 < diag["shrinkage"] < 1
        and len(identified) > 1
    )
    return dict(
        scores=scores,
        active=active,
        clusters=clusters,
        rounds=rounds,
        diagnostics=diag,
        stress={
            "regime_order": ["degraded outcome", "uniform propensity"],
            "accuracy": {k: float(np.mean(v)) for k, v in regimes.items()},
        },
    )


def panel(root, seed, rev):
    phase = allow(root, seed, rev)
    bridge = old.Bridge()
    try:
        with ThreadPoolExecutor(max_workers=1) as planner:
            return conduct(root, phase, seed, rev, bridge, planner)
    finally:
        bridge.close()
        gc.collect()
        torch.cuda.empty_cache()


def fail(row):
    scores = row["scores"]
    return (
        [] if row["active"] == 1 else ["inactive correction, attribution or adapter"]
    ) + [
        m + "/" + k
        for m in ABLATIONS
        for k in METRICS
        if scores[FULL][k] <= scores[m][k]
    ]
