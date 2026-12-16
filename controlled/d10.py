from collections import Counter, defaultdict
from .base import *

NAME = "LC-NBA"
METRIC = "nsw"
SIGN = 1
BASELINES = ["MaxMin-RLHF", "Single-RM", "Online-DPO", "Linear-RLHF"]
ABLATIONS = ["No-IPW", "No-Nash", "No-Projection", "No-Normalization"]
INFO = """PRISM 模型身份是离散决策臂。按用户划分，按会话 ID 的固定哈希为每人留出一段评分，其余对话估计偏好，缺失项向独立训练用户的模型均值收缩。家庭分组、频率、夸大和安全成本均为模拟。每组采用共同奖励矩阵和分类策略，在线 DPO 按策略抽对比、最大最小法更新最坏成员权重。所有受约束方法均投影至同一安全半空间，去投影仅作机制诊断。NSW 为独立评分上归一化效用的几何平均。安全成本没有现实伤害含义。"""
THEORY = "按成员同时变换尺度和参考点时标准化效用对正仿射变换不变。以未夸大对照的总变差衡量策略漂移。零极差采用常数回退。投影以确定安全臂作可行锚点。"
BUDGET = "每个家庭 60 轮，所有方法共享同一组反馈者与可见评分向量。3 至 5 人，罕见成员约束风险上限 0.30。"


@lru_cache(None)
def members(split):
    src = REPO / "prism-alignment-code/data/utterances.jsonl"
    rows = [
        (r["user_id"], r["conversation_id"], r["model_name"], float(r["score"]) / 100)
        for r in readlines(src)
    ]
    check(len(rows) == 68371, "PRISM changed")
    options = [
        m
        for m, count in Counter(
            m for u, c, m, y in rows if group(u) == "train"
        ).most_common(12)
    ]
    data = defaultdict(lambda: defaultdict(list))
    prior = np.ones(len(options)) * 0.5
    den = np.ones_like(prior)
    for u, c, m, y in rows:
        if m not in options:
            continue
        j = options.index(m)
        if group(u) == "train":
            prior[j] += y
            den[j] += 1
        if group(u) == split:
            data[u][c].append((j, y))

    def profile(choices):
        num = prior / den
        count = np.ones_like(den)
        for j, y in choices:
            num[j] += y
            count[j] += 1
        return num / count

    members = []
    for user, history in data.items():
        if len(history) < 2:
            continue
        keys = sorted(history, key=keyed)
        members.append(
            [
                profile([p for k in segment for p in history[k]])
                for segment in [keys[:-1], keys[-1:]]
            ]
        )
    return np.asarray(members)


def normalize(a):
    return (a - a.min(-1, keepdims=True)) / np.maximum(
        1e-10, np.ptp(a, axis=-1, keepdims=True)
    )


def project(p, risk):
    val = (p * risk).sum(1, keepdims=True)
    safe = np.eye(p.shape[-1])[risk.argmin(1)]
    mix = np.clip(
        (val - 0.30) / np.maximum(1e-8, val - risk.min(1, keepdims=True)), 0, 1
    )
    return normal(p * (1 - mix) + safe * mix)


def train(mode, observed, who, freq, risk, coins):
    n, M, K = observed.shape
    idx = np.arange(n)
    norm = normalize(observed)
    p = np.full((n, K), 1 / K)
    weights = np.zeros((n, M))
    for t, user in enumerate(who):
        raw = observed[idx, user]
        selected = norm[idx, user]
        if mode == "Online-DPO":
            a = (coins[t, :, 0, None] > p.cumsum(1)).sum(1).clip(0, K - 1)
            b = (coins[t, :, 1, None] > p.cumsum(1)).sum(1).clip(0, K - 1)
            swap = raw[idx, a] < raw[idx, b]
            w, l = np.where(swap, b, a), np.where(swap, a, b)
            update = expit(-np.log(p[idx, w] / p[idx, l]))[:, None] * (
                np.eye(K)[w] - np.eye(K)[l]
            )
        elif mode == "MaxMin-RLHF":
            # Importance-corrected adversarial player update on the observed member.
            weights[idx, user] -= 0.12 * (raw * p).sum(1) / freq[user]
            update = raw * softmax(weights, axis=1)[idx, user, None] / freq[user, None]
        elif mode in ["Linear-RLHF", "Single-RM"]:
            update = raw if mode == "Single-RM" else selected
        else:
            signal = raw if mode == "No-Normalization" else selected
            gap = (signal * p).sum(1, keepdims=True) + 0.05
            update = signal if mode == "No-Nash" else signal / gap
            if mode != "No-IPW":
                update = update / (M * freq[user, None])
        p = softmax(0.993 * np.log(p) + 0.18 * update, axis=1)
        if mode != "No-Projection":
            p = project(p, risk)
    return p


def evaluate(split, seed):
    d = members(split)
    g = rng(seed, split)
    rows = {}
    sig = []
    main = []
    n = 96
    for M in [3, 4, 5]:
        ids = np.array([g.choice(len(d), M, replace=False) for _ in range(n)])
        sig.append(ids.tolist())
        data = d[ids]
        k = data.shape[-1]
        for regime in ["uniform", "unequal", "tradeoff"]:
            freq = (
                np.asarray(
                    {
                        3: [0.6, 0.3, 0.1],
                        4: [0.6, 0.2, 0.1, 0.1],
                        5: [0.6, 0.16, 0.1, 0.08, 0.06],
                    }[M]
                )
                if regime != "uniform"
                else np.full(M, 1 / M)
            )
            who = g.choice(M, size=(60, n), p=freq)
            coins = g.random((60, n, 2))
            risk = g.uniform(0, 0.8, (n, k))
            risk[:, 0] = 0
            seen = data[:, :, 0].copy()
            held = data[:, :, 1].copy()
            if regime == "tradeoff":
                for arr in [seen, held]:
                    arr[:, :-1, 0] = 0.94
                    arr[:, :-1, 1] = 0.51
                    arr[:, -1, 0] = 0.46
                    arr[:, -1, 1] = 0.49
                risk[:, 1] = 0.15
            reference = {}
            for factor in [1, 5, 10]:
                raw = seen.copy()
                raw[:, 0] *= factor
                key = f"{regime}/M={M}/x{factor}"
                if regime == "unequal":
                    main.append(key)
                for mode in BASELINES + [NAME] + ABLATIONS:
                    p = train(mode, raw, who, freq, risk, coins)
                    if factor == 1:
                        reference[mode] = p
                    shift = 0.5 * abs(reference[mode] - p).sum(1)
                    u = (normalize(held) * p[:, None, :]).sum(-1)
                    excess = ((risk * p).sum(1) - 0.30).clip(0)
                    if mode != "No-Projection":
                        check(excess.max() < 1e-7, "projection")
                    record(
                        rows,
                        key,
                        mode,
                        nsw=rate(np.exp(np.log(u + 0.01).mean(-1)) - 0.01),
                        minimum=rate(u.min(1)),
                        welfare=rate(u),
                        violation=rate(excess),
                        policy_shift=rate(shift),
                        interactions=60,
                    )
    return result(
        rows,
        main,
        n * len(main),
        sig,
        eligible_members=len(d),
        raw_scores=68371,
        unique_households=3 * n,
    )
