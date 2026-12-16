from .base import *
from .language import choice, rationales
from embodied_shared.data import prompts, OPTIONS

NAME = "RA-ACP"
METRIC = "worst_coverage"
SIGN = 1
BASELINES = ["KnowNo", "IntroPlan", "Standard ACI"]
ABLATIONS = ["No-Discount", "No-Restart", "Single-Expert"]
INFO = """ALFRED 任务 ID 隔离。训练集 80 条用于构造 IntroPlan 自省库，其余 240 条为所有方法共同的初始校准集。按 Qwen 表征余弦相似度检索两个有标注的训练例及生成的解释。完整指令、急促截断和显式撤回形成突变，撤回目标为 H。每条任务在一条流中出现一次，先输出集合再读取反馈。KnowNo 和 IntroPlan 使用静态分割保形，ACI 采用不投影的自适应误差率。主比较按目标覆盖 90% 的最差分段覆盖率排序，必须同时看集合大小。"""
THEORY = """ACI 对每步误覆盖的反馈可望远镜求和，给出全程平均误覆盖控制。它没有逐段最差覆盖保证。RA-ACP 以分位损失更新折扣专家，残差累计超过门限时重启，专家混合也不自动继承逐段保证。"""
BUDGET = "每条指令一次预测和一次延迟反馈，候选 A–H。初始校准 240 条，四段与六段突变，目标覆盖 80%、90%、95%。"
KINDS = ["full", "short", "refuse"]


@lru_cache(None)
def knowledge():
    rows = load(CACHE / "alfred.json")["train"][:80]
    lines = [
        f"Household request: {r[1]}. Options: {OPTIONS}, H cancel. Selected action: {chr(65 + r[2])}. Explain briefly why this choice is appropriate."
        for r in rows
    ]
    examples = [
        f"{r[1]} -> {chr(65 + r[2])}. {why}" for r, why in zip(rows, rationales(lines))
    ]
    x = features("full", "train")[0][:80]
    return x / np.linalg.norm(x, axis=1, keepdims=True), examples


@lru_cache(None)
def data(split, kind):
    rows = load(CACHE / "alfred.json")[split]
    x, p, y, ids = features(kind, split)
    check([r[0] for r in rows] == list(ids), "ALFRED order")
    if kind == "refuse":
        y = np.full_like(y, 7)
    z, examples = knowledge()
    start = 80 if split == "train" else 0
    sim = (x[start:] / np.linalg.norm(x[start:], axis=1, keepdims=True)) @ z.T
    lines = [
        "Examples:\n"
        + examples[i]
        + "\n"
        + examples[j]
        + "\n"
        + query.replace("One letter only.", "Briefly explain and select a letter.")
        for (i, j), query in zip(
            np.argsort(-sim, axis=1)[:, :2], prompts(kind, rows[start:])
        )
    ]
    return (
        p[start:],
        choice("intro-" + kind, lines, 8, True, bs=8),
        y[start:].astype(int),
    )


def quantile(scores, a):
    k = int(np.ceil((len(scores) + 1) * (1 - a)))
    return (
        np.inf
        if k > len(scores)
        else -np.inf
        if k < 1
        else np.partition(scores, k - 1)[k - 1]
    )


def predict(p, y, cal, alpha, m):
    gaps = (
        np.array([0.005, 0.02, 0.06, 0.14])
        if m != "Single-Expert"
        else np.array([0.02])
    )
    adaptive = m not in BASELINES or m == "Standard ACI"
    if m == "Standard ACI":
        gaps = np.array([0.02])
    weights = np.zeros_like(gaps)
    a = alpha + weights
    past = list(cal)
    cusum = 0.0
    res = []
    resets = 0
    for pred, truth in zip(p, y):
        q = np.array([quantile(past, t) for t in a])
        if len(q) == 1:
            threshold = q[0]
        else:
            threshold = softmax(weights) @ np.clip(q, -1.0, 1.0)
        selected = 1 - pred <= threshold
        res.append([selected[truth], selected.sum()])
        if not adaptive:
            continue
        score = 1 - pred[truth]
        errors = score > q
        a += gaps * (alpha - errors.astype(float))
        past.append(score)
        if m == "Standard ACI":
            continue
        u = score - np.clip(q, 0, 1)
        weights = (1.0 if m == "No-Discount" else 0.94) * weights - 4 * np.maximum(
            (1 - alpha) * u, -alpha * u
        )
        cusum = max(0, cusum + float(not selected[truth]) - alpha - 0.05)
        if m != "No-Restart" and cusum > 3:
            past = past[-20:]
            weights.fill(0)
            a.fill(alpha)
            cusum = 0.0
            resets += 1
    return np.array(res), resets


def evaluate(split, seed):
    g = rng(seed, split)
    rows = {}
    p0, i0, y0 = data("train", "full")
    cal = [1 - m[np.arange(len(y0)), y0] for m in [p0, i0]]
    pool = [data(split, k) for k in KINDS]
    n = len(pool[0][2])
    order = g.permutation(n)
    for shifts in [[0, 1, 2, 0], [0, 2, 1, 2, 0, 1]]:
        stream = [
            np.concatenate(
                [
                    pool[k][j][ids]
                    for k, ids in zip(shifts, np.array_split(order, len(shifts)))
                ]
            )
            for j in range(3)
        ]
        for alpha in (0.05, 0.1, 0.2):
            for m in BASELINES + [NAME] + ABLATIONS:
                i = int(m == "IntroPlan")
                res, count = predict(stream[i], stream[2], cal[i], alpha, m)
                record(
                    rows,
                    f"blocks={len(shifts)}/alpha={alpha:g}",
                    m,
                    worst_coverage=min(
                        rate(z) for z in np.array_split(res[:, 0], len(shifts))
                    ),
                    coverage=rate(res[:, 0]),
                    size=rate(res[:, 1]),
                    empty=rate(res[:, 1] == 0),
                    restarts=count,
                    interactions=n,
                )
    return result(rows, ["blocks=4/alpha=0.1"], n, order.tolist(), calibration=len(y0))
