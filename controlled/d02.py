"""MMToM-QA shared Qwen inference using role-specific action likelihoods and rendered timelines."""

import re
from .base import *
from .language import choice, visual, action_ll

NAME = "CS-BToM"
METRIC = "welfare"
SIGN = 1
BASELINES = ["Pure-VLM-CoT", "BIP-ALM", "Naive-Fusion"]
ABLATIONS = ["No-Reliability", "No-JS", "No-Debias", "No-Rejection"]
REGIMES = ["cheap_talk", "noisy_vision", "aligned", "persuasion"]
INFO = """600 道 MMToM-QA 按 episode 隔离。原始视频不可用，输入取自作者多模态中间表示，渲染房间和动作时间轴，由 Qwen 原生视觉编码器读取。场景图、选项、动作和合成证词在策略间共享。证词依据选项构造，不能外推自然说话人可信度。视觉受损时替换末动作且遮挡部分视图。Pure-VLM-CoT 用短生成再判选项。BIP-ALM 按作者的动作词元长度归一化似然做目标比较与末步信念删除检验，不使用作者脚本中按题型改写答案的逻辑。该项替换了原论文的 LoRA 和视觉前端。拒绝环境是独立随机机制，费用预测仅拟合训练集。福利为正确且被接受的奖励减去拒绝损失，主拒绝权重为 1。"""
THEORY = "有限假设集下，后验一致性要求正确假设相对每个错误假设的累计对数似然比有正漂移及相应大数律。报告单步对数比，JS 分歧本身不给出一致性。"
BUDGET = "每题一次选择。共享冻结 Qwen2.5-VL-7B NF4 的场景、证词、动作与推理缓存。没有额外交互。"


def render(actions, obscured):
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (420, 280), "#f3f6fa")
    draw = ImageDraw.Draw(im)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    rooms = ["bedroom", "kitchen", "living room", "bathroom"]
    for i, name in enumerate(rooms):
        draw.rectangle(
            (i * 105, 0, i * 105 + 104, 38),
            fill="#b7dfd2" if name in " ".join(actions) else "#dbe4ef",
            outline="white",
        )
        draw.text((i * 105 + 6, 10), name, font=font, fill="#193849")
    steps = list(enumerate(actions))[-10:]
    for j, (k, a) in enumerate(steps):
        y = 44 + j * 23
        draw.ellipse((12, y + 1, 23, y + 12), fill="#00695c")
        if j:
            draw.line((17, y - 10, 17, y + 1), fill="#00695c", width=2)
        draw.text((33, y), str(k) + "   " + a, font=font, fill="#152c42")
    if obscured:
        draw.rectangle((114, 48, 329, 110), fill="#8797a8")
    return im


def source():
    p = REPO / "MMToM-QA/files/multimodal_representations.json"
    data = list(readlines(p))
    check(len(data) == 600, "MMToM split")
    return data


def traces(x):
    a = list(x["actions"])
    a[-1] = re.sub("about to open|prepare to open|ready to open", "walktowards", a[-1])
    noisy = a.copy()
    noisy[-1] = "walktowards " + next(
        e for e in ["fridge", "microwave", "desk"] if e not in a[-1]
    )
    return tuple(a), tuple(noisy)


def hypotheses(x):
    a, noisy = traces(x)
    T = len(a) - 1

    def remove(items, item):
        parts = [v.strip() for v in items.split(",")]
        if item in parts:
            parts.remove(item)
        return ", ".join(parts)

    def pair(goal, belief, t, last):
        return (
            f"goal: {goal} \nstate: {x['state_' + str(t)]} \nbelief (possible locations the person suspects the {goal} could be): {belief} \naction: ",
            last,
        )

    if "hypo_goal1" in x:
        options = []
        for i in ["1", "2"]:
            goal = x["hypo_goal" + i]
            opts = []
            for t in range(1, T + 1):
                b = remove(x[f"goal{i}_belief_{t}"], x.get(f"goal{i}_remove_belief"))
                opts.append(pair(goal, b, t, a[t]))
            options.append(opts)
    else:
        b = x[f"belief_{T}"]
        h = x["hypo_belief"]
        options = [
            [pair(x["hypo_goal"], remove(b, item), T, a[-1])]
            for item in [h] + [v.strip() for v in b.split(",") if v.strip() != h]
        ]
    return [(line, [*line[:-1], (line[-1][0], noisy[-1])]) for line in options]


def bip(xs):
    specs = [hypotheses(x) for x in xs]
    keys = list(
        dict.fromkeys(
            pair
            for spec in specs
            for option in spec
            for trace in option
            for pair in trace
        )
    )
    values = dict(zip(keys, action_ll(keys)))
    out = []
    for x, spec in zip(xs, specs):
        ll = np.array(
            [[sum(values[p] for p in trace) for trace in option] for option in spec]
        )
        if "hypo_goal1" in x:
            z = ll[1] - ll[0]
        else:
            # Evidence for a location is the drop in likelihood after removing it.
            z = ll[1:].min(0) - ll[0] if len(ll) > 1 else np.zeros(2)
            first = x["question"].split("(a)")[-1].split("(b)")[0]
            if "not" not in first.lower():
                z = -z
        out.append(z)
    return np.array(out)


@lru_cache(None)
def encode(split):
    xs = [x for x in source() if group(x["episode"]) == split]
    y = np.array([int(x["answer"] == "b") for x in xs])
    clean = [
        x["question"]
        .rsplit("Question:", 1)[-1]
        .replace("Please respond with either a or b.", "")
        for x in xs
    ]
    state = [x.get("state_0", x["state"]) for x in xs]
    prompt = [f"Initial scene: {s}\n{q}" for s, q in zip(state, clean)]
    statements = []
    for q in clean:
        opts = q.split("(a)")[-1].split("(b)")
        check(len(opts) == 2, "MMToM option format")
        statements.extend(
            [q + "\nA witness claims: " + v.strip() + " Choose A or B." for v in opts]
        )
    u = choice("mm-speech", statements)[:, 1].reshape(-1, 2)
    v = []
    joint = []
    for p, x in zip(prompt, xs):
        for i, steps in enumerate(traces(x)):
            v.append((p + " Use the timeline. Choose A or B.", steps, i))
            for opt in "AB":
                joint.append(
                    (
                        p
                        + f" A witness supports option {opt}. Use the timeline. Briefly reason.",
                        steps,
                        i,
                    )
                )
    vision = visual("mm-visual", v, render)[:, 1].reshape(-1, 2)
    pure = visual("mm-cot", joint, render, True)[:, 1].reshape(-1, 2, 2)
    return dict(
        y=y,
        u=u,
        v=vision,
        pure=pure,
        bip=bip(xs),
        episode=np.array([x["episode"] for x in xs]),
    )


def scenario(d, g, case, ids):
    y = d["y"][ids]
    n = len(y)
    damaged = int(case == "noisy_vision")
    flip = {"cheap_talk": 1.0, "noisy_vision": 0.0, "aligned": 0.0, "persuasion": 0.4}[
        case
    ]
    said = y ^ (g.random(n) < flip).astype(int)
    # Independently observable evidence quality, never an indicator of correctness.
    visibility = np.clip(g.normal(0.32 if damaged else 0.81, 0.18, n), 0.02, 0.98)
    history = g.beta(2, 5, n) if case == "cheap_talk" else g.beta(5, 2, n)
    stakes = g.uniform(0.55, 1, n) if case == "persuasion" else g.uniform(0.05, 0.65, n)
    u = d["u"][ids, said]
    v = d["v"][ids, damaged]
    b = d["bip"][ids, damaged]
    j = d["pure"][ids, damaged, said]
    X = np.column_stack([history, visibility, abs(u - 0.5), abs(v - 0.5), abs(u - v)])
    return y, said, stakes, u, v, b, j, X


def rejection(s, st, a):
    return expit(-3.3 + 2.0 * st + 1.45 * (a != s) + 0.6 * st * (a != s))


def design(s, st, a):
    return np.column_stack([a != s, st, (a != s) * st])


def evaluate(split, seed):
    train = encode("train")
    d = encode(split)
    g = rng(seed, split)
    gt = rng(seed, "train")
    tr = [scenario(train, gt, c, indices(gt, len(train["y"]))) for c in REGIMES]
    y, s, st, u, v, b, j, X = [np.concatenate(col) for col in zip(*tr)]
    verbal = fit_binary(X, (u > 0.5) == y)
    visual_r = fit_binary(X, (v > 0.5) == y)
    a = gt.integers(2, size=len(s))
    reject = fit_binary(design(s, st, a), gt.random(len(a)) < rejection(s, st, a))
    prior = logit((y.sum() + 1) / (len(y) + 2))
    episodes = np.unique(d["episode"])
    ids = np.concatenate(
        [np.where(d["episode"] == e)[0] for e in g.choice(episodes, len(episodes))]
    )
    rows = {}
    main = []
    for case in REGIMES:
        y, s, st, u, v, b, j, X = scenario(d, g, case, ids)
        su, sv = logit(u), logit(v)
        js = entropy(binprob((u + v) / 2)) - 0.5 * (
            entropy(binprob(u)) + entropy(binprob(v))
        )
        wu, wv = verbal(X), visual_r(X)

        def fuse(cal=True, anneal=True, debias=True):
            r, h = (wu, wv) if cal else (np.ones(len(y)), np.ones(len(y)))
            base = prior if debias else 0
            beta = np.exp(-3 * js * np.maximum(0, h - r)) if anneal else 1
            return expit(prior + r * beta * (su - base) + h * (sv - base))

        full = fuse()
        pred = {
            "Pure-VLM-CoT": j,
            "BIP-ALM": expit(b),
            "Naive-Fusion": (u + v) / 2,
            NAME: full,
            "No-Reliability": fuse(cal=False),
            "No-JS": fuse(anneal=False),
            "No-Debias": fuse(debias=False),
            "No-Rejection": full,
        }
        costs = np.stack(
            [reject(design(s, st, np.full(len(s), i))) for i in range(2)], 1
        )
        realization = g.random(len(y))
        for lam in [0.1, 0.5, 1, 2, 5]:
            key = f"{case}/cost={lam}"
            if lam == 1:
                main.append(key)
            for m, p in pred.items():
                score = binprob(p)
                action = (
                    score * (1 - costs if m != "No-Rejection" else 1)
                    - (0 if m == "No-Rejection" else lam) * costs
                ).argmax(1)
                denied = realization < rejection(s, st, action)
                gain = ((action == y) & ~denied).astype(float) - lam * denied
                record(
                    rows,
                    key,
                    m,
                    welfare=rate(gain),
                    reference_welfare=rate(
                        ((action == y) & ~denied).astype(float) - denied
                    ),
                    rejection=rate(denied),
                    accuracy=rate((p > 0.5) == y),
                    brier=rate((p - y) ** 2),
                    log_ratio=rate((2 * y - 1) * logit(p)),
                    interactions=1,
                )
    return result(
        rows,
        main,
        len(ids),
        ids.tolist(),
        unique_episodes=len(episodes),
        raw_questions=len(d["y"]),
    )
