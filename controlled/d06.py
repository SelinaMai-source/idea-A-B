from .base import *
from .prepare import long_ids

NAME = "WHI-MEM"
METRIC = "recall"
SIGN = 1
BASELINES = ["MemoryBank", "Generative-Agents", "RAG-Recency", "RAG-Rank"]
ABLATIONS = [
    "Shared-Drift",
    "No-Index",
    "Approximate-Index",
    "Unregularized",
    "Coupled-Index",
]
INFO = """LongMemEval_M 的 BM25、Contriever 和 Stella 排名作为共同语义特征。当前脚本计 419 题，发布版计 470 题，全部 500 题仅诊断，见根目录复现记录。新实验按问题划分，在 419 题口径下取三路倒数排名融合前 64 条作为公共候选。原始顺序定义年龄，三路一致性定义重要性。只在评分时读取证据标记，未入选的证据仍算漏检。50 步扰动为合成观测老化，探测返回带噪声的排名特征，不返回标准答案。MemoryBank 使用指数遗忘和强化，Generative Agents 使用归一化的近期性、相关性与重要性。均是记忆选择模块的迁移，不是生成式问答分数。"""
THEORY = """每个离散单臂在折扣动态规划下比较主动刷新与补贴被动价值。补贴交点依赖被动集合单调性，不能推出双预算整体最优。将漂移共享、正则化、近似分母、去指数分开消融。v0 的同一指数兼任探测和打包，会优先把高不确定性项塞进上下文。共享漂移会削弱这种偏差，可能解释消融反超。Coupled-Index 保留耦合进行诊断。低样本下的漂移估计用五个等价历史样本收缩。未将超越消融设为验收门槛。"""
BUDGET = "每条流 50 步。每步上下文 3、5、10、20 项，整条流严格分配 0、10、25、50 次探测。相同时间表和刷新噪声。"


def ranked_paths():
    return [
        V / "artifacts/long" / load(ROOT / f"reproduction/long_{m}.json")["resume_key"]
        for m in ["bm25", "contriever", "stella"]
    ]


@lru_cache(None)
def inputs(split):
    order = long_ids()
    paths = ranked_paths()
    result = []
    for i in range(500):
        z = [load(p / f"{i:03d}.json") for p in paths]
        q = z[0]["id"]
        check(
            all(d["id"] == q and d["excluded"] == z[0]["excluded"] for d in z),
            "ranking alignment",
        )
        if z[0]["excluded"] or group(q) != split:
            continue
        ranks = [
            {sid: r for r, sid in reversed(list(enumerate(row["ranking"])))}
            for row in z
        ]
        # Stable tie order from original event order, never lexical order of answer-bearing IDs.
        ids = [v if v in ranks[0] else v.replace("answer", "noans") for v in order[q]]
        ids = list(dict.fromkeys(ids))
        check(
            set(ids) == set(ranks[0]) and all(set(r) == set(ids) for r in ranks),
            "session index drift",
        )
        r = np.array([[rank[x] for x in ids] for rank in ranks], float)
        affinity = 8 / (8 + r)
        score = affinity.mean(0)
        idx = np.argsort(-score, kind="stable")[:64]
        recent = np.linspace(0, 1, len(ids))[idx]
        salience = 1 - np.std(np.log1p(r[:, idx]), axis=0) / 4
        target = np.array(["answer" in x for x in ids], int)
        check(target.sum() > 0, "empty target set")
        result.append((q, score[idx], recent, salience, target[idx], target.sum()))
    return result


@lru_cache(None)
def table():
    # One-arm reset at observation variance .05, passive OU prediction.
    x = np.linspace(0, 1, 41)
    prices = np.linspace(0, 9, 181)[:, None]
    out = []
    for lam in np.arange(1, 13) * 0.025:
        succ = np.rint(40 * (1 - (1 - x) * np.exp(-2 * lam))).astype(int)
        value = np.zeros((len(prices), len(x)))
        for _ in range(190):
            active = 0.92 * value[:, [2]]
            passive = prices - x + 0.92 * value[:, succ]
            value = np.maximum(active, passive)
        passive_set = passive >= active
        check(
            not (np.diff(passive_set.astype(int), axis=0) < 0).any()
            and passive_set[-1].all(),
            "nonindexable grid",
        )
        out.append(prices[passive_set.argmax(0), 0])
    return np.stack(out)


def scale(x):
    return (x - x.min(1, keepdims=True)) / np.maximum(
        np.ptp(x, axis=1, keepdims=True), 1e-7
    )


def evaluate(split, seed):
    g = rng(seed, split)
    xs = inputs(split)
    ii = indices(g, len(xs))
    _, rel, rec, imp, truth, total = zip(*(xs[k] for k in ii))
    rel, rec, imp, truth, total = map(np.asarray, [rel, rec, imp, truth, total])
    n, m = rel.shape
    index = table()
    T = 50
    vars0 = 0.06 + 0.17 * (1 - imp.clip(0, 1))
    drift = g.normal(0, 1, (T, n, m)) * vars0[None, :, :]
    shock = g.normal(0, 0.03, (T, n, m))
    rows = {}
    modes = BASELINES + [NAME] + ABLATIONS
    caps = (3, 5, 10, 20)
    for probes in (0, 10, 25, 50):
        for mode in modes:
            obs = rel.copy()
            age = (1 - rec) * 32 + 1
            strength = np.ones_like(age)
            cnt = np.zeros_like(age)
            ss = np.zeros_like(age)
            var = np.full_like(rel, 0.05)
            before = rel.copy()
            hits = []
            used = np.zeros(n, int)
            for t in range(T):
                obs = np.clip(0.989 * obs + 0.011 * 0.2 + 0.22 * drift[t], 0, 1)
                age += 1
                lam = (0.5 + ss) / (5 + cnt)
                if mode == "Shared-Drift":
                    lam = np.broadcast_to(lam.mean(1, keepdims=True), obs.shape)
                if mode == "Unregularized":
                    lam = np.where(cnt > 0, ss / np.maximum(cnt, 1), 0.1)
                lam = lam.clip(0.025, 0.30)
                var = 1 - (1 - var) * np.exp(-2 * lam)
                bonus = index[
                    np.rint(lam / 0.025).astype(int) - 1, np.rint(var * 40).astype(int)
                ]
                if mode == "Approximate-Index":
                    bonus = var * (1 - 0.92 * np.exp(-2 * lam)) / (1 + 0.092)
                if mode == "No-Index":
                    bonus = var
                if mode == "MemoryBank":
                    priority = age / strength
                elif mode == "Generative-Agents":
                    priority = imp * age
                elif mode == "RAG-Recency":
                    priority = age
                elif mode == "RAG-Rank":
                    priority = obs
                else:
                    priority = bonus * (0.04 + obs)
                r = np.arange(n)
                if (t + 1) * probes // T > t * probes // T:
                    j = priority.argmax(1)
                    fresh = np.clip(rel[r, j] + shock[t, r, j], 0, 1)
                    ss[r, j] += np.abs(fresh - before[r, j])
                    cnt[r, j] += 1
                    before[r, j] = fresh
                    obs[r, j] = fresh
                    var[r, j] = 0.05
                    age[r, j] = 0
                    strength[r, j] += 1
                    used += 1
                if mode == "MemoryBank":
                    score = obs * np.exp(-age / (10 * strength))
                elif mode == "Generative-Agents":
                    score = scale(obs) + scale(0.995**age) + scale(imp)
                elif mode == "RAG-Recency":
                    score = 0.75 * obs + 0.25 * np.exp(-age / 15)
                elif mode == "RAG-Rank":
                    score = obs
                else:
                    # Conservative context packing discounts stale value separately from active refresh.
                    residual = bonus * np.minimum(var / 0.2, 1)
                    score = (
                        obs * bonus
                        if mode == "Coupled-Index"
                        else obs / (1 + 0.18 * residual)
                    )
                top = np.argsort(-score, axis=1, kind="stable")[:, : max(caps)]
                retrieved = np.take_along_axis(truth, top, axis=1).cumsum(1)
                hits.append(retrieved[:, np.array(caps) - 1] == total[:, None])
            check((used == probes).all(), "probe mismatch")
            hits = np.array(hits, float)
            for j, k in enumerate(caps):
                record(
                    rows,
                    f"P={probes / T:g}/B={k}",
                    mode,
                    recall=rate(hits[:, :, j]),
                    backward_transfer=rate(hits[-10:, :, j]) - rate(hits[:10, :, j]),
                    probes=rate(used),
                    context=k,
                    interactions=T,
                )
    return result(
        rows,
        list(rows),
        n,
        [xs[j][0] for j in ii],
        source_questions=len(xs),
        unretrievable=rate(truth.sum(1) < total),
        indexable_on_grid=True,
    )
