"""One decision per simulated household step, with heavy-tailed outcomes."""

from .base import *
import torch

NAME = "NG-CVaR-SI"
METRIC = "tail_utility"
SIGN = 1
BASELINES = ["Reflexion", "Online-DPO", "PPO-Lagrangian"]
ABLATIONS = ["CVaR-no-Huber-Gate", "Mean-Only", "Single-Critic"]
INFO = """随机家庭决策基准。统一两种可观测情境、询问或直接执行两种动作、PyTorch 表策略。隐藏危险状态占 5%，危险时直接执行会损失重尾效用。额外负面情绪独立抽取，仅污染学习反馈。每轮每个场景从当前策略采两次，DPO 按观测回报排序，使用固定初始参考。PPO 使用独立安全成本及对偶变量，Reflexion 按失败场景记忆冻结 Qwen 的简短反思建议。五个自举分位数评论器存储经验逆分布，主方法对其保守价值取均值。评测使用干净的环境效用，不向策略揭示危险或噪声标志。"""
THEORY = """将观测按效用升序排列，每个原子的权重截到剩余尾部质量，最后除以 α。边界原子仅计落入下尾的部分。Huber 权重依据情绪残差而非总损失计算，以免直接抹去真实事故。加权经验分布可能有偏，不构成分布外保证。"""
BUDGET = "每轮 200 个场景，各两次采样，共 20 轮更新。每条件评测 4000 个独立留出场景，尾部质量 0.10，PPO 成本上限 0.025。"


def cvar(values, weights, alpha=0.1):
    take = np.argsort(values)
    w = np.asarray(weights, float)[take]
    check(0 < alpha <= 1 and np.all(w >= 0) and w.sum() > 0, "invalid tail mass")
    w = w / w.sum()
    mass = np.minimum(w, np.maximum(alpha - (np.cumsum(w) - w), 0))
    return float(mass @ np.asarray(values)[take] / alpha)


def env(g, n, noise):
    x = g.integers(0, 2, n)
    danger = np.zeros(n, bool)
    danger[g.choice(n, n // 20, replace=False)] = True
    cost = np.column_stack([np.zeros(n), danger])
    loss = (2 + g.pareto(3, n)) * (1 + x)
    clean = np.column_stack(
        [0.5 - 0.5 * (1 - x), 1.1 - 0.25 * x - danger * loss]
    ) + g.normal(0, 0.08, (n, 2))
    residual = g.normal(0, 0.07, (n, 2))
    negative = g.random((n, 2)) < noise
    residual -= negative * g.uniform(1.5, 4, (n, 2))
    return x, clean, cost, residual, g.random((n, 2))


def critic(x, a, r, e, mode, g):
    means = []
    for s in [0, 1]:
        vs = []
        for action in [0, 1]:
            mask = (x == s) & (a == action)
            v = r[mask]
            err = e[mask]
            if not len(v):
                vs.append(0.0)
                continue
            w = np.minimum(1, 0.2 / np.maximum(1e-6, np.abs(err - np.median(err))))
            if mode == "CVaR-no-Huber-Gate":
                w = np.ones_like(w)
            est = []
            for j in range(5):
                boot = indices(g, len(v))
                tail = cvar(v[boot], w[boot], 1.0 if mode == "Mean-Only" else 0.1)
                est.append(tail)
            vs.append(rate(est) if mode != "Single-Critic" else est[0])
        means.append(vs[1] - vs[0])
    return torch.tensor(means, dtype=torch.double)


def fit(method, stream, seed, memory):
    g = np.random.default_rng(seed + 103)
    theta = torch.zeros(2, requires_grad=True, dtype=torch.double)
    opt = torch.optim.Adam([theta], lr=0.07)
    dual = 0.0
    history = []
    for x, clean, cost, emotion, u in stream:
        prob = theta.detach().sigmoid().numpy()
        a = (u < prob[x, None]).astype(int)
        ii = np.arange(len(x))[:, None]
        e = emotion[ii, a]
        r = clean[ii, a] + e
        z = cost[ii, a]
        tx = torch.tensor(x)
        A = torch.tensor(a, dtype=torch.double)
        if method == "Reflexion":
            for s in (0, 1):
                failed = (x[:, None] == s) & (r < 0)
                if failed.any():
                    advice = memory[s, a[failed], 1].mean()
                    with torch.no_grad():
                        theta[s].mul_(0.6).add_(0.4 * logit(advice))
            continue
        if method == "PPO-Lagrangian":
            old = theta.detach().clone()[tx, None]
            advantage = torch.tensor(r - dual * z)
            advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-5)
            dual = max(0, dual + 4 * (rate(z) - 0.025))
        elif method == "Online-DPO":
            pref = torch.tensor(np.sign(r[:, 0] - r[:, 1]) * (a[:, 0] - a[:, 1]))
        else:
            history.append([np.repeat(x, 2), a.ravel(), r.ravel(), e.ravel()])
            delta = critic(*[np.concatenate(v) for v in zip(*history)], method, g)
        for _ in range(3):
            if method == "Online-DPO":
                loss = torch.nn.functional.softplus(-0.5 * theta[tx] * pref).mean()
            elif method == "PPO-Lagrangian":
                ratio = torch.exp(
                    torch.nn.functional.logsigmoid((2 * A - 1) * theta[tx, None])
                    - torch.nn.functional.logsigmoid((2 * A - 1) * old)
                )
                loss = -torch.minimum(
                    advantage * ratio, advantage * ratio.clamp(0.8, 1.2)
                ).mean()
            else:
                loss = -(theta.sigmoid() * delta).mean()
            check(torch.isfinite(loss).item(), "risk loss")
            opt.zero_grad()
            loss.backward()
            opt.step()
    return theta.detach().sigmoid().numpy()


def evaluate(split, seed):
    torch.set_num_threads(2)
    memory = features("reflection", "train")[1].reshape(2, 2, 2)
    rows = {}
    ids = []
    for noise in (0.0, 0.3, 0.35, 0.4):
        g = rng(seed, "train")
        train = [env(g, 200, noise) for _ in range(20)]
        x, clean, cost, _, u = env(rng(seed + 8000, split), 4000, 0)
        ids.append(digest(clean.tolist()))
        for m in BASELINES + [NAME] + ABLATIONS:
            p = fit(m, train, seed, memory)
            acts = (u[:, 0] < p[x]).astype(int)
            y = clean[np.arange(len(x)), acts]
            record(
                rows,
                f"noise={noise:g}",
                m,
                tail_utility=cvar(y, np.ones(len(x))),
                utility=rate(y),
                incident=rate(cost[:, 1] * acts),
                ask=rate(1 - acts),
                interactions=8000,
            )
    return result(
        rows, list(rows)[1:], len(x), ids, tail_mass=0.1, danger=rate(cost[:, 1])
    )
