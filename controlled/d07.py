import ast, csv
from collections import defaultdict
from .base import *
from .language import choice

NAME = "AW-EVOI"
METRIC = "net_success"
SIGN = 1
BASELINES = [
    "Max-Entropy",
    "DialFRED Uniform-Cost",
    "KnowNo-Ask",
    "Budget-Aware KnowNo",
    "Cost-Aware Max-Entropy",
]
ABLATIONS = ["Uniform-Cost EVOI", "Depth-1", "No-Stop"]
INFO = """使用全部 53,004 条人工问答，按轨迹、子任务与指令分组。目标是识别子任务最后一个高层动作，非导航成功率。选问前只输入指令和候选问题。提问后才允许状态更新读取对应回答。冻结 Qwen 预先编码指令及单条问答，第二次回答按条件独立似然比合并。训练集拟合答复收益和情绪成本，真实标注没有情绪成本，使用回答冗长度与非必要打扰生成隐含摩擦代理。投入统一上限两问，最坏摩擦 0.36。预算策略使用共同预测，测试时无真实摩擦输入。"""
THEORY = "深度二值递推保留停止动作，按预期成功增量减去累计成本比较，不把两步收益除以第一步成本。第二问期望基于训练集增量和条件独立近似，不主张一般自适应次模性。"
BUDGET = "每个子任务至多两个回答。相同候选集、成本上限 0.36、最大单问代价 0.18。"
ACTIONS = [
    "PutObject",
    "PickupObject",
    "GotoLocation",
    "CloseObject",
    "OpenObject",
    "ToggleObjectOn",
    "ToggleObjectOff",
    "SliceObject",
    "HeatObject",
    "CleanObject",
    "CoolObject",
]
TYPES = ["location", "appearance", "direction", "other"]


@lru_cache(None)
def dataset(split):
    path = REPO / "DialFRED-code/data/dialfred_human_qa.csv"
    with path.open() as f:
        src = [
            r
            for r in csv.DictReader(f)
            if r["split"]
            == dict(train="train", dev="valid_seen", test="valid_unseen")[split]
        ]
    check(
        len(src) == dict(train=49029, dev=1998, test=1977)[split], "incomplete DialFRED"
    )
    opts = " ".join(chr(65 + i) + " " + v for i, v in enumerate(ACTIONS))

    def prompt(r, asked):
        s = "Household instruction: " + r["instruction"]
        if asked:
            s += "\nClarification: " + r["question"] + " Response: " + r["answer"]
        return s + "\nWhich final subgoal action? " + opts + ". Return the letter only."

    base = choice("dial-act", [prompt(r, False) for r in src], 11, bs=24)
    update = choice("dial-qa", [prompt(r, True) for r in src], 11, bs=20)
    # Infer perceived affect before clarification, using the same frozen backbone.
    affect = choice(
        "dial-affect",
        [
            "Does this request suggest urgency or impatience? A calm B impatient. "
            + r["instruction"]
            + " Letter only."
            for r in src
        ],
        2,
        bs=24,
    )[:, 1]
    groups = defaultdict(list)
    y = []
    X = []
    cost = []
    for i, r in enumerate(src):
        k = (r["trial"], r["subgoal_idx"], r["instruction"])
        groups[k].append(i)
        y.append(ACTIONS.index(ast.literal_eval(r["verb"])[-1]))
        X.append(
            [
                len(r["instruction"].split()),
                len(r["question"].split()),
                affect[i],
                *np.eye(4)[TYPES.index(r["question_type"])],
                entropy(base[i]),
                max(base[i]),
                *base[i],
            ]
        )
        cost.append(
            0.015
            + 0.085 * (r["necessary"] == "FALSE")
            + 0.08 * min(1, len(r["answer"].split()) / 20)
        )
    y = np.array(y)
    check(
        all(len(set(y[v])) == 1 for v in groups.values()), "inconsistent action label"
    )
    return (
        normal(base),
        normal(update),
        np.array(X),
        np.array(cost),
        y,
        list(groups.values()),
    )


@lru_cache(None)
def fitted():
    b, u, x, c, y, gs = dataset("train")
    gain = (u.argmax(1) == y).astype(float) - (b.argmax(1) == y).astype(float)
    # Held-out instruction groups for the conformal cutoff.
    calibration = np.array([z[0] for z in gs[::5]])
    train = np.array([i for k, r in enumerate(gs) if k % 5 for i in r])
    return (
        ridge(x[train], c[train]),
        ridge(x[train], gain[train]),
        ridge(x[train], entropy(b[train]) - entropy(u[train])),
        finite_quantile(1 - b[calibration, y[calibration]], 0.1),
        float(c[train].mean()),
    )


def plan(values, costs, depth, stop=True):
    net = values - costs
    scores = net.copy()
    if depth > 1 and len(net) > 1:
        for j in range(len(net)):
            # No repeated actions. Residual information after the first response.
            residual = 0.6 * np.delete(values, j) - np.delete(costs, j)
            scores[j] += max(0, residual.max())
    k = int(scores.argmax())
    return None if stop and scores[k] <= 0 else k


def evaluate(split, seed):
    b, u, x, c, y, groups = dataset(split)
    g = rng(seed, split)
    ids = indices(g, len(groups))
    cost, gain, information, threshold, avg = fitted()
    expected_reduction = information(x)
    actual = np.clip(c * g.lognormal(-0.02, 0.2, len(c)), 0.005, 0.18)
    estimated = cost(x).clip(0.005, 0.18)
    gains = gain(x).clip(-0.4, 0.5)
    rows = {}
    for error in [-0.4, -0.2, 0, 0.2, 0.4]:
        predicted = np.clip((1 + error) * estimated, 0.005, 0.18)
        for method in BASELINES + [NAME] + ABLATIONS:
            out = []
            for number in ids:
                indices0 = groups[number]
                idx = indices0[0]
                p = b[idx].copy()
                candidates = list(indices0)
                spent = 0.0
                asked = 0
                while candidates and asked < (1 if method == "Depth-1" else 2):
                    cc = predicted[candidates]
                    h = float(entropy(p))
                    v = gains[candidates] * (1 if asked == 0 else 0.6)
                    uncertain = np.count_nonzero(p >= 1 - threshold) != 1
                    if method in [NAME, "Depth-1", "No-Stop", "Uniform-Cost EVOI"]:
                        k = plan(
                            v,
                            cc
                            if method != "Uniform-Cost EVOI"
                            else np.full_like(cc, avg),
                            2 - asked if method != "Depth-1" else 1,
                            method != "No-Stop",
                        )
                    elif method == "DialFRED Uniform-Cost":
                        k = int(v.argmax()) if max(v) > avg else None
                    elif method.startswith("KnowNo") or method.startswith(
                        "Budget-Aware"
                    ):
                        k = int(np.argmin(cc)) if method.startswith("Budget") else 0
                        if not uncertain or (
                            method.startswith("Budget") and 1 - p.max() < cc[k]
                        ):
                            k = None
                    else:
                        proxy = expected_reduction[candidates].clip(1e-6, np.log(11))
                        k = int(
                            np.argmax(
                                proxy / (cc if method.startswith("Cost-") else 1.0)
                            )
                        )
                        if h < 0.45 or (
                            method.startswith("Cost-") and h / np.log(11) < cc[k]
                        ):
                            k = None
                    if k is None:
                        break
                    j = candidates.pop(k)
                    p = normal(p * u[j] / b[j])
                    spent += actual[j]
                    asked += 1
                correct = float(p.argmax() == y[idx])
                out.append([correct - spent, correct, spent, asked])
            v = np.array(out)
            check(v[:, 2].max() <= 0.360001 and v[:, 3].max() <= 2, "question budget")
            record(
                rows,
                f"error={error:g}",
                method,
                interactions_cap=2,
                **dict(
                    zip(["net_success", "success", "friction", "questions"], v.mean(0))
                ),
                cost_mae=rate(abs(predicted - actual)),
            )
    return result(
        rows,
        ["error=0"],
        len(ids),
        ids.tolist(),
        qa_rows=len(y),
        actions=len(ACTIONS),
        train_rows=49029,
        threshold=threshold,
    )
