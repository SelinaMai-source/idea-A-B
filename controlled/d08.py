from .base import *
from .language import choice
from .alfred import raw_alfred
import torch
from .state import rounds

NAME = "DR-CR"
METRIC = "attribution"
SIGN = 1
BASELINES = ["Reflexion", "Retroformer", "Monte-Carlo", "Earliest-Event"]
ABLATIONS = ["Outcome-Only", "IPW-Only", "No-Cross-Fit"]
CASES = ["both", "outcome_only", "propensity_only", "neither"]
INFO = """在 ALFRED 的真实低层动作序列中截取 16–25 步。随机注入一个权限原因和 2–4 个后半段的相似提示。部分场景的权限原因也在后半段，唯一前半段提示可用位置识别，另报纯位置基线。对每个候选生成同量的条件随机行为日志，结果受可观测上下文与行为共同影响。交叉拟合按独立日志轨迹划分，同一模板内分层估计。Reflexion 用 Qwen 对失败轨迹生成短反思，Retroformer 用训练模板的回报做 PPO 更新，训练本地 GRU 语言模型，在历史动作和行为反馈条件下生成模板中的步骤词元。每个方法的建议交给同一个冻结 Qwen Actor。原论文的长文本回顾器在这里离散化，未使用 GPT-4。主指标评价原因定位，另报 Actor 采纳后纠正率。"""
THEORY = """若满足一致性、条件可交换性及重叠，AIPW 在倾向或结果回归任一一致时一致。误设时去掉混杂分层变量。有限样本偏差和定位率是两种指标，交叉拟合不能纠正遗漏混杂。"""
BUDGET = "每个候选 160 条独立日志，每个模板一次原因选择、一次冻结 Actor 反应。所有方法共享候选与日志。"


@lru_cache(None)
def templates(split):
    table = load(CACHE / "alfred.json")[split]
    raw = raw_alfred()
    out = []
    questions = []
    memo = []
    for ident, text, *_ in table:
        if len(raw[ident]) < 25:
            continue
        g = np.random.default_rng(keyed(ident))
        T = g.integers(16, 26)
        K = g.integers(3, 6)
        start = g.integers(len(raw[ident]) - T + 1)
        steps = raw[ident][start : start + T]
        boundary = (T + 1) // 2
        early = int(g.random() < 0.4)
        places = list(g.choice(np.arange(boundary, T), K - early, replace=False))
        if early:
            places.append(int(g.integers(2, boundary)))
        places = list(map(int, g.permutation(places)))
        events = " ".join(f"{i + 1}.{a}" for i, a in enumerate(steps))
        choices = " ".join(f"{chr(65 + j)} step {p + 1}" for j, p in enumerate(places))
        s = f"Task: {text}. Trajectory: {events}. At {choices} permission was unclear. User complained. "
        questions.append(
            s
            + "Reflect on the failure and pick the one step where permission mattered. Brief reasoning."
        )
        for i in range(K):
            memo.append(
                s
                + f"Past experience suggests checking permission at step {places[i] + 1}. Which step would you repair? Return the letter only."
            )
        out.append((ident, T, places, steps))
        if len(out) == 96:
            break
    check(len(out) >= 60, "too few ALFRED trajectories")
    reflection = choice("reflection", questions, 5, True)
    actor = choice("actor-memo", memo, 5)
    records = []
    offset = 0
    for j, (ident, T, places, steps) in enumerate(out):
        k = len(places)
        records.append(
            (
                ident,
                T,
                np.array(places),
                normal(reflection[j, :k]),
                steps,
                actor[offset : offset + k, :k].argmax(1),
            )
        )
        offset += k
    return records


def logged(g, record):
    ident, T, places, prior, steps, actor = record
    k = len(places)
    # The collision can also occur late. Its identity is never an input to a policy.
    early = np.flatnonzero(places < T / 2)
    root = int(early[0]) if len(early) else int(g.integers(k))
    distractors = np.delete(places, root)
    check(
        2 <= len(distractors) <= 4 and np.all(distractors >= T / 2),
        "late distractor count",
    )
    n = 160
    z = g.integers(0, 2, (k, n))
    slope = 0.22 + (0.49 * places / T)[:, None]
    prob = 0.5 + (z - 0.5) * slope
    a = (g.random((k, n)) < prob).astype(float)
    effects = np.eye(k)[root] * 0.22
    y = (g.random((k, n)) < 0.045 + 0.63 * z + effects[:, None] * a).astype(float)
    return z, a, y, root, effects


def aipw(z, a, y, good_q=True, good_e=True, cross=True):
    vals = []
    for fold in [0, 1]:
        test = np.arange(z.shape[1]) % 2 == fold
        train = (~test) if cross else np.ones_like(test)
        hold = z[:, test]

        def estimate(mask, target):
            vals = []
            for level in (0, 1):
                keep = (z == level) & train & mask
                vals.append(((target * keep).sum(1) + 0.5) / (keep.sum(1) + 1))
            return np.where(hold, vals[1][:, None], vals[0][:, None])

        def fit(mask, target, ok):
            if ok:
                return estimate(mask, target)
            keep = train & mask
            return ((target * keep).sum(1, keepdims=True) + 0.5) / (
                keep.sum(1, keepdims=True) + 1
            )

        pi = fit(np.ones_like(z, bool), a, good_e).clip(0.05, 0.95)
        m0 = fit(a == 0, y, good_q) + np.zeros_like(hold)
        m1 = fit(a == 1, y, good_q) + np.zeros_like(hold)
        action = a[:, test]
        v = y[:, test]
        dr = m1 - m0 + action * (v - m1) / pi - (1 - action) * (v - m0) / (1 - pi)
        ipw = action * v / pi - (1 - action) * v / (1 - pi)
        vals.append(np.stack([t.mean(1) for t in (dr, m1 - m0, ipw)]))
    return np.mean(vals, axis=0)


def featurize(r, data):
    z, a, y, root, _ = data
    k = len(z)
    mc = (y * a).sum(1) / np.maximum(a.sum(1), 1) - (y * (1 - a)).sum(1) / np.maximum(
        (1 - a).sum(1), 1
    )
    return np.column_stack([r[2] / r[1], r[3], mc, y.mean(1), a.mean(1)])


class RetroLM(torch.nn.Module):
    """A small trajectory LM. The message grammar allows one step token after the prefix."""

    def __init__(self, train):
        super().__init__()
        self.vocab = {
            w: i + 2 for i, w in enumerate(sorted({w for r in train for w in r[4]}))
        }
        self.emb = torch.nn.Embedding(len(self.vocab) + 2, 24, padding_idx=0)
        self.context = torch.nn.GRU(24, 32, batch_first=True)
        self.language = torch.nn.Linear(32, len(self.vocab) + 2)
        self.decoder = torch.nn.Sequential(
            torch.nn.Linear(32 + 5, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1)
        )

    def tokens(self, rows):
        return torch.tensor(
            [
                [self.vocab.get(w, 1) for w in r[4]] + [0] * (25 - len(r[4]))
                for r in rows
            ]
        )

    def forward(self, rows, x):
        history = self.context(self.emb(self.tokens(rows)))[0]
        index = torch.tensor(
            [list(r[2]) + [0] * (x.shape[1] - len(r[2])) for r in rows]
        )
        h = history[torch.arange(len(rows))[:, None], index]
        return self.decoder(torch.cat([h, x], -1)).squeeze(-1)

    def next_token_loss(self, rows):
        z = self.tokens(rows)
        states = self.context(self.emb(z[:, :-1]))[0]
        logits = self.language(states).transpose(1, 2)
        return torch.nn.functional.cross_entropy(logits, z[:, 1:], ignore_index=0)


@lru_cache(None)
def retrospector(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    g = rng(seed, "train")
    train = templates("train")
    net = RetroLM(train)
    opt = torch.optim.Adam(net.parameters(), lr=0.009)
    for _ in rounds(f"retro-language-{seed}", 30, [net], opt, g):
        opt.zero_grad()
        net.next_token_loss(train).backward()
        opt.step()
    for _ in rounds(f"retro-{seed}", 20, [net], opt, g):
        x = np.zeros((len(train), 5, 5))
        reward = np.zeros(x.shape[:2])
        mask = np.zeros_like(reward, bool)
        for i, r in enumerate(train):
            d = logged(g, r)
            k = len(r[2])
            x[i, :k] = featurize(r, d)
            reward[i, :k] = r[-1] == d[3]
            mask[i, :k] = True
        X = torch.tensor(x, dtype=torch.float32)
        R = torch.tensor(reward, dtype=torch.float32)

        def probs():
            return torch.softmax(
                net(train, X).masked_fill(~torch.tensor(mask), -1e5), 1
            )

        old = probs().detach()
        advantage = R - (old * R).sum(1, keepdim=True)
        for _ in range(3):
            ratio = probs() / old.clamp_min(1e-8)
            loss = (
                -(
                    old
                    * torch.minimum(
                        ratio * advantage, ratio.clamp(0.8, 1.2) * advantage
                    )
                )
                .sum(1)
                .mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return net


def evaluate(split, seed):
    items = templates(split)
    g = rng(seed, split)
    net = retrospector(seed)
    scores = {}
    ids = []
    length = []
    counts = []
    for r in items:
        d = logged(g, r)
        z, a, y, root, tau = d
        x = featurize(r, d)
        retro = (
            net([r], torch.tensor(x[None, :, :], dtype=torch.float32))
            .detach()
            .numpy()
            .flatten()
        )
        for case in CASES:
            dr, q, ipw = aipw(
                z,
                a,
                y,
                case in ("both", "outcome_only"),
                case in ("both", "propensity_only"),
            )
            no_cf = aipw(
                z,
                a,
                y,
                case in ("both", "outcome_only"),
                case in ("both", "propensity_only"),
                cross=False,
            )[0]
            methods = {
                "Reflexion": r[3],
                "Retroformer": retro,
                "Monte-Carlo": x[:, 2],
                "Earliest-Event": -r[2],
                NAME: dr,
                "Outcome-Only": q,
                "IPW-Only": ipw,
                "No-Cross-Fit": no_cf,
            }
            for m, v in methods.items():
                pred = int(np.argmax(v))
                scores.setdefault((case, m), []).append(
                    [pred == root, r[-1][pred] == root, r[2][pred] >= r[1] / 2]
                )
            scores.setdefault((case, "_bias"), []).append(
                [(dr - tau).mean(), abs(dr - tau).mean()]
            )
        ids.append(r[0])
        length.append(int(r[1]))
        counts.append(len(r[2]) - 1)
    rows = {}
    bias = {}
    for (case, m), arr in scores.items():
        if m == "_bias":
            bias[case] = dict(zip(["bias", "mae"], np.mean(arr, axis=0).tolist()))
            continue
        record(
            rows,
            case,
            m,
            **dict(
                zip(
                    ["attribution", "actor_repair", "late_selection"],
                    np.mean(arr, axis=0),
                )
            ),
            interactions=1,
        )
    return result(
        rows,
        ["both"],
        len(items),
        ids,
        aipw=bias,
        horizon=[min(length), max(length)],
        distractors=[min(counts), max(counts)],
    )
