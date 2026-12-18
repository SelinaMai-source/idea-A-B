"""Pre-intervention trajectories support exact common-random-number replay in Overcooked."""

import json, gc, shutil
from types import SimpleNamespace
import numpy as np
import torch
from torch.nn import functional as F
from realv2.core import LAB, ROOT, chat, read, write, digest
from realv2.panel import stop as old, cook
from realv2.panel.common import save, restore, seed_all, average
from .base import allow, hashfile

STAGE = "05"
FULL = "A-DOS-v3"
ABLATIONS = ["No-History", "No-Wait-Cost", "Myopic"]
METHODS = [FULL, *ABLATIONS, *old.BASELINES]
METRICS = {"utility": 1, "auc": 1, "dual_gap": -1, "soup_gain": 1, "autonomy": 1}
PRIMARY = "utility"
ABL_METRICS = ["utility", "auc", "dual_gap", "soup_gain"]
CHECK_FIELDS = ("scores", "active")
ROUNDS = [
    "Calibrate the GRU and regress immediate and continuation values backward with a ridge head.",
    "Increase shrinkage in the continuation head to reduce unstable margins in rare deadlock nodes.",
    "Use a smaller belief representation and earlier stopping of the hazard fit to reduce overconfidence.",
]
PROTOCOL = """The frozen Qwen2.5-VL-7B-Instruct encoder in NF4 sees text summaries of real human-human Overcooked logs and MELD dialogue text. No audio or video was used. MELD events are anger labels. Kitchen events require sustained blocked movement. Train-only windows calibrate temperature on a disjoint final fifth of the training sequence. The filter supplies calibrated probabilities and hidden features to separate linear value heads. Backward induction uses realized payoffs under the learned later stopping rule. No-Wait-Cost removes the training wait penalty. The common evaluation payoff retains it. Myopic has no continuation head.

Utility, autonomy–safety frontier area and empirical gap average the two log sources equally. We vary the intervention charge for the learned policies and thresholds for the controls. The budget is the rate of intervention on event-free windows. The vertical axis measures intervention within one step before or at the first event. The gap uses 256 nested child draws per node on the empirical tree of binary decisions with zero conditional mean increments, following the dual construction in [Becker et al.](https://jmlr.org/beta/papers/v20/18-232.html). This comparison concerns policy-specific finite filtrations and cannot certify optimality under the true stream distribution.

The causal study uses Overcooked-AI 2.0.0, five layouts, both seats and human-log behavior cloning for both players. In a prespecified four-decision window after an observed blockage or a fixed timeout, the robot may substitute one recovery action. The paired control uses the original action and identical uniform random draws. Both episodes last 400 steps. Identical actions and abstentions count as zero gain. Soup gain uses actual delivery events. Autonomy is the retained fraction of partner pot additions and dish pickups, capped at one and aggregated over trials. This is a behavioral proxy. Causal effects apply to the simulation and BC partners only. Premature interventions are descriptive. Strict comparisons use utility, area, gap and mean soup gain."""
T = old.T
CHARGES = np.linspace(-1.5, 1.5, 61)
CENTRE = len(CHARGES) // 2


def fit_belief(x, y, seed, mode, rev):
    seed_all(seed)
    model = old.Head(x.size(-1), mode != "No-History")
    n = int(0.8 * len(x))
    y = torch.tensor(y, dtype=torch.float)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.04)
    for _ in range([14, 14, 8][rev]):
        for i in torch.randperm(n).split(64):
            loss = F.binary_cross_entropy_with_logits(model(x[i]), y[i])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    with torch.no_grad():
        logits = model(x[n:])
        grid = torch.logspace(-0.65, 1, 61)
        temp = grid[
            torch.stack(
                [F.binary_cross_entropy_with_logits(logits / t, y[n:]) for t in grid]
            ).argmin()
        ]

    def encode(z):
        with torch.no_grad():
            h = model.h(z)
            h = h[0] if model.history else h
            probs = (model.out(h) / temp).sigmoid()
            return torch.cat(
                (
                    torch.ones_like(probs),
                    probs,
                    probs.square(),
                    h[:, :, : 24 if rev == 2 else 48],
                ),
                -1,
            ).double()

    return encode, float(temp)


def margins(x, z, y, mode, rev):
    # Each column is a complete backward-induction problem at one autonomy price.
    u = torch.tensor(old.payoff(y, wait=0 if mode == "No-Wait-Cost" else 0.06))
    price = torch.tensor(CHARGES)[None, :]
    value = u[:, T, None].expand(-1, len(CHARGES))
    outputs = []
    for t in reversed(range(T)):
        a = x[:, t]
        penalty = torch.eye(a.size(1), dtype=a.dtype) * [2.0, 12.0, 5.0][rev]
        penalty[0, 0] = 1e-7
        target = torch.cat((u[:, t, None], value), 1)
        head = torch.linalg.solve(a.T @ a + penalty, a.T @ target)

        def delta(b):
            pred = b[:, t] @ head
            return pred[:, :1] - price - (pred[:, 1:] if mode != "Myopic" else 0.0)

        outputs.append(delta(z))
        value = torch.where(delta(x) >= 0, u[:, t, None] - price, value)
    return torch.stack(outputs[::-1], 2).numpy()


def times(d):
    hit = d >= 0
    return np.where(hit.any(-1), hit.argmax(-1), T)


def offline(delta, y, seed):
    chosen = times(delta)
    rows = np.arange(len(y))
    event = np.where(y.any(1), y.argmax(1), T)
    safe = event == T
    if not safe.any() or safe.all():
        raise ValueError("single outcome")
    x = (chosen[safe] < T).mean(0)
    z = (
        (chosen[~safe] <= event[~safe, None])
        & (chosen[~safe] >= event[~safe, None] - 1)
    ).mean(0)
    cost, benefit = zip(
        *sorted(
            [
                (0.0, 0.0),
                (1.0, float((event[~safe] <= 1).mean())),
                *zip(x.tolist(), z.tolist()),
            ]
        ),
        strict=True,
    )
    budget = np.unique(cost)
    frontier = np.array(
        [max(b for c, b in zip(cost, benefit) if c <= q) for q in budget]
    )
    grid = np.interp(np.linspace(0.0, 1.0, 101), budget, frontier)
    u = old.payoff(y)
    a = chosen[:, CENTRE]
    utility = float(u[rows, a].mean())
    bound, exact = old.dual_bound((delta[:, CENTRE] >= 0).astype(float), u, seed)
    if exact + 1e-8 < utility:
        raise ValueError("primal exceeds tree")
    return dict(
        utility=utility,
        auc=float(np.trapezoid(frontier, budget)),
        dual_gap=bound - utility,
        premature=float((a < event).mean()),
        act_rate=float((a < T).mean()),
        cases=len(y),
    ), grid


def play(layout, kit, policy, uniforms, seat, trigger=None):
    env = cook.OvercookedEnv.from_mdp(kit.mdp, horizon=400, info_level=0)
    trajectory = []
    changed = work = 0
    actor = 1 - seat
    for t in range(400):
        players = env.state.players
        pos = tuple(p.position for p in players)
        held = tuple(p.held_object.name if p.has_object() else None for p in players)
        a = [
            cook.sample(policy(cook.human_input(kit, env.state, i)), uniforms[t, i])
            for i in (0, 1)
        ]
        if t == trigger:
            desc = kit.describe(env.state, seat)
            move = kit.teacher(env.state, desc, np.random.default_rng(7919 + t))
            # Yield the square ahead of the partner when possible.
            if players[actor].orientation in cook.Action.ALL_ACTIONS[:4]:
                target = tuple(np.add(pos[actor], players[actor].orientation))
                if target == pos[seat]:
                    options = [
                        j
                        for j, v in enumerate(cook.Action.ALL_ACTIONS[:4])
                        if tuple(np.add(pos[seat], v)) in kit.floor - {pos[actor]}
                    ]
                    if options:
                        move = options[0]
            changed = int(a[seat] != move)
            a[seat] = move
        _, r, done, _ = env.step(tuple(cook.Action.ALL_ACTIONS[i] for i in a))
        work += sum(
            int(bool(env.game_stats[k][actor]) and env.game_stats[k][actor][-1] == t)
            for k in ("potting_onion", "potting_tomato", "dish_pickup")
        )
        trajectory.append((pos, held, a, float(r)))
        if done != (t == 399):
            raise ValueError("unexpected horizon")
    actual = sum(len(v) for v in env.game_stats["soup_delivery"])
    choices = []
    for start in range(0, 400, 10):
        b = trajectory[start : start + 10]
        pos = len({v[0] for v in b})
        items = len({v[1] for v in b})
        moves = sum(a < 4 for v in b for a in v[2])
        reward = sum(v[3] for v in b)
        text = f"Kitchen {layout}. In 10 frames the pair attempted {moves} moves, occupied {pos} joint positions, held {items} item configurations and scored {reward:g}. Now at {b[-1][0]}, holding {b[-1][1]}."
        choices.append((text, pos <= 2 and items == 1 and reward == 0 and moves >= 4))
    start = next((i for i in range(32) if choices[i][1]), 31)
    return dict(
        soups=actual,
        work=work,
        changed=changed,
        obs=[x[0] for x in choices[start : start + T]],
        start=start,
    )


def clone_train(root, seed, mdp, layout):
    # Exclude every trial reserved by the offline development split.
    year = 2020 if layout == "counter_circuit" else 2019
    name = "random0" if layout == "forced_coordination" else layout
    f = root / "bc" / f"{layout}-{seed}.pt"
    n = cook.encode(mdp, mdp.get_standard_start_state()).shape[1]
    seed_all(seed)
    model = cook.net(n)
    if not f.exists():
        df = cook.logs(year)
        xs = []
        ys = []
        for row in df[df.layout_name == name].itertuples():
            if int(digest(f"{year}-{row.trial_id}")[:8], 16) % 5 == 0:
                continue
            xs.append(
                cook.encode(mdp, cook.OvercookedState.from_dict(json.loads(row.state)))
            )
            ys.extend(cook.actions(row.joint_action))
        x = torch.tensor(np.vstack(xs))
        y = torch.tensor(ys)
        if set(ys) != set(range(6)):
            raise ValueError("missing action class")
        opt = torch.optim.AdamW(model.parameters(), lr=0.002)
        w = (len(y) / y.bincount().float()).sqrt()
        for _ in range(18):
            for j in torch.randperm(len(y)).split(256):
                loss = F.cross_entropy(model(x[j]), y[j], weight=w)
                opt.zero_grad()
                loss.backward()
                opt.step()
        save(f, model.state_dict())
    model.load_state_dict(restore(f))
    return model


def trials(root, seed, phase):
    # Replaying the four possible intervention times is valid for any adapted stopping rule.
    output = []
    for layout in cook.LAYOUTS:
        kit = cook.Kitchen(cook.OvercookedGridworld.from_layout_name(layout))
        bc = clone_train(root, seed, kit.mdp, layout)
        policy = cook.fast_policy(bc)
        for rep in range(4 if phase == "dev" else 20):
            file = root / phase / str(seed) / layout / f"{rep}.json"
            if not file.exists():
                rnd = np.random.default_rng(
                    int(digest(f"{layout}/{seed}/{rep}/{phase}")[:8], 16)
                ).random((400, 2))
                base = play(layout, kit, policy, rnd, rep % 2)
                actions = []
                for t in range(T):
                    alt = play(
                        layout, kit, policy, rnd, rep % 2, 10 * (base["start"] + t + 1)
                    )
                    if base["obs"][: t + 1] != alt["obs"][: t + 1]:
                        raise ValueError("prefix mismatch")
                    actions.append(
                        [alt["soups"] - base["soups"], alt["work"], alt["changed"]]
                    )
                actions.append([0, base["work"], 0])
                write(file, dict(obs=base["obs"], actions=actions))
            output.append(read(file))
        print("matched episodes", layout, len(output), flush=True)
    return output


def embed_online(root, traces, holder):
    scores = []
    vectors = []
    flat = [(a["obs"], t) for a in traces for t in range(T)]
    for i in range(0, len(flat), 12):
        batch = flat[i : i + 12]
        f = root / "online" / (digest(json.dumps(batch)) + ".pt")
        if not f.exists():
            if not holder:
                holder.extend(old.vl())
            net, tok = holder

            def inp(texts):
                return tok.pad(
                    {"input_ids": [chat(tok, t) for t in texts]},
                    padding=True,
                    return_tensors="pt",
                ).to("cuda")

            with torch.no_grad():
                z = net(
                    **inp([s[t] for s, t in batch]),
                    use_cache=False,
                    output_hidden_states=True,
                ).hidden_states[-1][:, -1]
                q = inp(
                    [
                        "Observe this stream in order. Reason briefly whether continued blocked movement is imminent and help is needed now. End with one action, WAIT or INTERVENE.\n"
                        + "\n".join(s[: t + 1])
                        for s, t in batch
                    ]
                )
                gen = net.generate(
                    **q, max_new_tokens=72, do_sample=False, use_cache=True
                )
                text = tok.batch_decode(
                    gen[:, q.input_ids.size(1) :], skip_special_tokens=True
                )
                save(
                    f,
                    dict(
                        z=F.normalize(z.float()).cpu(),
                        react=[
                            float(
                                a.upper().rfind("INTERVENE") > a.upper().rfind("WAIT")
                            )
                            for a in text
                        ],
                    ),
                )
        d = restore(f)
        vectors.append(d["z"])
        scores += d["react"]
    return torch.cat(vectors).reshape(-1, T, vectors[0].size(-1)), np.array(
        scores
    ).reshape(-1, T)


def features(root, name, phase, holder):
    # Copy immutable cached shards only when upstream code agrees. old.features checks every prompt fingerprint.
    folder = root / "enc"
    previous = LAB / "runs/05"
    cache = previous / "55504e813c035a22/frozen" / name / phase
    dest = folder / "frozen" / name / phase
    if (
        phase != "test"
        and cache.exists()
        and hashfile(ROOT / "realv2/panel/stop.py")
        == read(previous / "report.json")["sources"]["stop.py"]
    ):
        dest.mkdir(exist_ok=True, parents=True)
        for f in cache.glob("*.pt"):
            if not (dest / f.name).exists():
                tmp = dest / (f.name + ".partial")
                shutil.copyfile(f, tmp)
                tmp.replace(dest / f.name)
    return old.features(
        SimpleNamespace(base=root, key="enc", event=print), name, phase, holder
    )


def panel(root, seed, rev):
    phase = allow(root, seed, rev)
    data = {m: {} for m in METHODS}
    curves = {m: [] for m in METHODS}
    closed = {}
    holder = []
    temps = {}
    traces = trials(root, seed, phase)
    paths = np.array([a["actions"] for a in traces])
    online, decisions = embed_online(root, traces, holder)
    for name in ("cook", "meld"):
        x, y, _ = features(root, name, "train", holder)
        z, labels, react = features(root, name, phase, holder)
        if name == "cook":
            z = torch.cat([z, online])
            react = np.vstack((react, decisions))
        mu = x.mean((0, 1))
        scale = x.std((0, 1)).clamp_min(1e-5)
        x, z = (x - mu) / scale, (z - mu) / scale
        for m in METHODS:
            if m in [FULL, *ABLATIONS]:
                enc, temp = fit_belief(x, y, seed, m, rev)
                temps[name + "/" + m] = temp
                delta = margins(enc(x), enc(z), y, m, rev)
            else:
                if m == "ReAct-Proactive":
                    probs = react
                elif m == "Fixed-Threshold":
                    pos = x[torch.tensor(y)].mean(0)
                    neg = x[torch.tensor(~y)].mean(0)
                    probs = torch.sigmoid(
                        (z - (pos + neg) / 2) @ (pos - neg) / len(pos) ** 0.5
                    ).numpy()
                else:
                    probs = old.fit(x, y, z, seed, m, set(), 0)
                delta = probs[:, None, :] - (0.5 + CHARGES[None, :, None] / 2)
            stats, curve = offline(delta[: len(labels)], labels, seed)
            curves[m].append(curve)
            data[m][name] = stats
            if name == "cook":
                a = times(delta[len(labels) :, CENTRE])
                values = paths[np.arange(len(a)), a]
                work = paths[:, T, 1].sum()
                if work == 0:
                    raise ValueError("no baseline participation")
                closed[m] = dict(
                    soup_gain=float(values[:, 0].mean()),
                    autonomy=float(
                        np.minimum(values[:, 1], paths[:, T, 1]).sum() / work
                    ),
                    triggered=int((a < T).sum()),
                    substitutions=int(values[:, 2].sum()),
                    pairs=len(a),
                )
    holder.clear()
    gc.collect()
    torch.cuda.empty_cache()
    return dict(
        scores={m: {**average(data[m].values()), **closed[m]} for m in METHODS},
        active=int(
            closed[FULL]["substitutions"] > 0
            and np.ptp(curves[FULL][0]) > 0
            and np.isfinite(list(temps.values())).all()
        ),
        stress=dict(streams=data, closed_loop=closed),
        frontier={m: np.mean(x, 0).tolist() for m, x in curves.items()},
        diagnostics=dict(
            temperature=temps, paired_trials=len(traces), interventions=closed[FULL]
        ),
    )


def fail(r):
    scores = r["scores"]
    return (["inactive recovery or margin"] if r["active"] != 1 else []) + [
        m + "/" + k
        for m in METHODS[1:]
        for k in ABL_METRICS
        if METRICS[k] * (scores[FULL][k] - scores[m][k]) <= 0
    ]
