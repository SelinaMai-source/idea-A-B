"""Online normalization adaptation on fixed MELD utterance features."""

import csv, torch
from .state import rounds
from torch.nn import functional as F
from .base import *
from .language import choice
from embodied_shared.data import prompts, EMOTIONS

NAME = "DE-TTA"
METRIC = "accuracy"
SIGN = 1
BASELINES = ["Source-Only", "TENT", "CoTTA", "EATA", "SAR"]
ABLATIONS = ["No-Reset", "No-Temporal", "No-Aleatoric"]
INFO = """使用 MELD 全部台词。按说话人分块，块内保留原顺序，另设交错流。冻结 Qwen，训练集拟合 LayerNorm 和线性头。在线只更新归一化参数。TENT 做熵最小化，CoTTA 使用 EMA 教师、低置信预测的特征扰动集成和随机恢复，EATA 使用熵与冗余筛选及 Fisher 正则，SAR 两次筛选并使用 SAM 和塌缩复位。迁移时将图像增强替换为特征噪声。DE-TTA 用训练集五票熵学习可靠性，切换说话人即清空 Dirichlet 历史。评估标签始终为 MELD。额外的人类熵来自 EmotionX 2019 Friends 五人票数，按说话人和台词归一化后唯一匹配。仅对匹配样本报告熵，未把外部投票当作 MELD 官方原始票数。"""
THEORY = """对独立给定的分类软计数，Dirichlet 伪计数更新给出后验均值。折扣历史和估计精度构成经验滤波，不满足独立同分布的精确贝叶斯保证。跨说话人复位不能保证同一人的情绪持久。"""
BUDGET = "每条台词一次在线预测，批次至多 32 条，仅适配共享头的归一化参数。评估投票与真实类别不进入在线更新。"


@lru_cache(None)
def data(split):
    with (BASE / f"datasets/meld/{split}.csv").open() as f:
        rows = list(csv.DictReader(f))
    y = np.array([EMOTIONS.index(r["Emotion"]) for r in rows])
    speaker = np.array([r["Speaker"] for r in rows])
    lines = list(
        prompts(
            "meld",
            [(i, r["Utterance"], None, r["Speaker"]) for i, r in enumerate(rows)],
        )
    )
    p = choice("meld", lines, 7, bs=24)
    votes = npz(CACHE / f"votes-{split}.npz")["votes"]
    check(
        len(p) == len(votes) == len(y) and (votes[votes[:, 0] >= 0].sum(1) == 5).all(),
        "votes alignment",
    )
    H = np.where(votes[:, 0] >= 0, entropy(np.maximum(votes, 0)), np.nan)
    return torch.tensor(np.log(p.clip(1e-8)), dtype=torch.float32), y, speaker, H


def head(x, t, w):
    return F.linear(F.layer_norm(x, (7,), t[0], t[1]), *w)


def h(p):
    return -(p * p.clamp_min(1e-10).log()).sum(-1)


@lru_cache(None)
def source():
    x, y, _, H = data("train")
    t = torch.stack([torch.ones(7), torch.zeros(7)]).requires_grad_()
    w = [torch.eye(7, requires_grad=True), torch.zeros(7, requires_grad=True)]
    opt = torch.optim.Adam([t, *w], lr=0.02)
    for _ in rounds("emotion", 80, [t, *w], opt):
        loss = F.cross_entropy(head(x, t, w), torch.tensor(y))
        opt.zero_grad()
        loss.backward()
        opt.step()
    w = [z.detach() for z in w]
    out = head(x, t, w)
    # Empirical diagonal Fisher, source pseudo-labels.
    diff = out.softmax(-1) - F.one_hot(out.argmax(1), 7)
    grad = diff @ w[0]
    fisher = torch.stack([grad * F.layer_norm(x, (7,)), grad]).square().mean(1).detach()
    good = np.isfinite(H)
    f = ridge(x.numpy()[good], H[good])
    return t.detach(), w, fisher, f


def adapt(x, method, g):
    init, w, fisher, f = source()
    t = init.clone().requires_grad_()
    ema = init.clone()
    avg = None
    running = None
    out = []
    updates = 0
    opt = torch.optim.SGD([t], lr=0.01, momentum=0.9)

    def step(loss):
        nonlocal updates
        opt.zero_grad()
        loss.backward()
        opt.step()
        updates += 1

    for z in x.split(32):
        p = head(z, t, w).softmax(-1)
        prediction = p.detach()
        if method == "TENT":
            step(h(p).mean())
        if method == "CoTTA":
            with torch.no_grad():
                if head(z, init, w).softmax(-1).amax(1).mean() < 0.92:
                    noise = torch.tensor(
                        g.normal(0, 0.28, (16, *z.shape)), dtype=z.dtype
                    )
                    prediction = head(z + noise, ema, w).softmax(-1).mean(0)
                else:
                    prediction = head(z, ema, w).softmax(-1)
            step(-(prediction * p.clamp_min(1e-9).log()).sum(1).mean())
            with torch.no_grad():
                ema.lerp_(t, 0.001)
                t.copy_(torch.where(torch.tensor(g.random(t.shape) < 0.01), init, t))
        if method in ["SAR", "EATA"]:
            ent = h(p)
            cut = 0.4 * np.log(7)
            ok = ent < cut
            if method == "EATA":
                if avg is not None:
                    ok = ok & (F.cosine_similarity(p, avg[None, :]).abs() < 0.05)
                if ok.any():
                    cur = p.detach()[ok].mean(0)
                    avg = cur if avg is None else 0.9 * avg + 0.1 * cur
                    step(
                        (ent[ok] * torch.exp(cut - ent[ok].detach())).mean()
                        + 2e3 * ((t - init).square() * fisher).sum()
                    )
            elif ok.any():
                grad = torch.autograd.grad(ent[ok].mean(), t)[0]
                sharp = t + 0.05 * grad / (grad.norm() + 1e-12)
                second = h(head(z, sharp, w).softmax(-1))
                mask = ok & (second < cut)
                if mask.any():
                    loss = second[mask].mean()
                    step(loss)
                    now = loss.detach().item()
                    running = now if running is None else 0.9 * running + 0.1 * now
                    if running < 0.2:
                        with torch.no_grad():
                            t.copy_(init)
                        opt.state.clear()
                        running = None
        out.append(prediction)
    return torch.cat(out).numpy(), updates


def filtered(p, sp, H, mode):
    out = []
    prior = np.zeros(7)
    last = None
    for pred, s, unc in zip(p, sp, H):
        if (s != last and mode != "No-Reset") or mode == "No-Temporal":
            prior.fill(0)
        strength = 6 if mode == "No-Aleatoric" else 6 * np.exp(-unc)
        prior = 0.65 * prior + strength * pred
        out.append(normal(prior + 0.02))
        last = s
    return np.stack(out)


def evaluate(split, seed):
    torch.set_num_threads(2)
    x, y, s, H = data(split)
    g = rng(seed, split)
    init, w, _, f = source()
    estimate = f(x.numpy()).clip(0, np.log(5))
    mask = np.isfinite(H)
    rows = {}
    ids = []
    for case in ["speaker", "interleaved"]:
        order = (
            np.concatenate(
                [np.flatnonzero(s == k) for k in g.permutation(np.unique(s))]
            )
            if case == "speaker"
            else g.permutation(len(y))
        )
        ids.append(order.tolist())
        Y = y[order]
        sp = s[order]
        for m in BASELINES + [NAME] + ABLATIONS:
            if m in BASELINES:
                p, updates = adapt(x[order], m, g)
                if m == "Source-Only":
                    src = p
            else:
                p, updates = filtered(src, sp, estimate[order], m), 0
            record(
                rows,
                case,
                m,
                accuracy=rate(p.argmax(1) == Y),
                nll=-rate(np.log(p[np.arange(len(Y)), Y].clip(1e-8))),
                brier=rate(((p - np.eye(7)[Y]) ** 2).sum(1)),
                updates=updates,
                interactions=len(y),
            )
    return result(
        rows,
        ["speaker"],
        len(y),
        ids,
        speakers=len(np.unique(s)),
        matched=int(mask.sum()),
        human_entropy=rate(H[mask]),
        entropy_mae=rate(abs(H[mask] - estimate[mask])),
        entropy_corr=float(np.corrcoef(estimate[mask], H[mask])[0, 1]),
    )
