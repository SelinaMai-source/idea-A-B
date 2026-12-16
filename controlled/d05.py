import torch
from .state import rounds
from .base import *
from .grids import trajectories, LAYOUTS
from .language import choice

NAME = "A-DOS"
METRIC = "utility"
SIGN = 1
BASELINES = [
    "Fixed-Threshold",
    "Binary-Classifier",
    "Sliding-Window",
    "ReAct-Proactive",
]
ABLATIONS = ["No-History", "No-Wait-Cost", "Myopic", "Exact-Belief"]
T = 12
DISC = 0.97
INFO = """在作者 Overcooked-AI MDP 中生成移动序列，按轨迹分区。移动阻滞作为已知背景，按机器人是否移动切换观测极性，再从读数中提取有噪声的进度残差。等先验下单帧判别率为 Φ(μ)。隐藏状态、情绪信号与效用是合成的。冻结 Qwen 根据离散观察摘要生成简短分析和干预决策。所有方法只见当前及过去的观察。A-DOS 以训练轨迹学习 GRU 后验，再进行网格 Bellman 递推。Rogers 对偶用高斯积分近似条件期望，报告有限样本估计，允许负间隙。"""
THEORY = "折扣收益和累计等待成本适应观测过滤。已知条件核下，Snell 包络的 Doob 鞅给出 Rogers 上界。这里使用数值积分与插值，误差未作严格上界。"
BUDGET = "每条轨迹最多 12 步、一次干预。相同观察、折扣 0.97 与等待代价。"


def simulate(g, n, mu, split):
    which = {"train": slice(0, 14), "dev": slice(14, 19), "test": slice(19, 24)}[split]
    data = np.vstack([trajectories()[k][which] for k in LAYOUTS])
    j = g.integers(len(data), size=n)
    t = g.integers(0, 32 - T + 1, size=n)
    path = data[j[:, None], t[:, None] + np.arange(T)]
    blocked = path[:, :, 2:].mean(2)
    y = g.integers(0, 2, n)
    observed = (
        g.normal(
            (2 * y[:, None] - 1) * mu * (1 - 2 * (path[:, :, 0] == 0).astype(float)),
            1.0,
            (n, T),
        )
        + 0.45 * blocked
    )
    return (
        (observed - 0.45 * blocked) * (1 - 2 * (path[:, :, 0] == 0).astype(float)),
        y,
        j,
    )


@lru_cache(None)
def react():
    prompts = [
        f"You are the assistant in a cooperative kitchen. A stalled partner might recover without help. Estimated fault probability {p}%, {left} steps left. Waiting cost {cost} per step. A intervene now, B wait. Think briefly."
        for cost in (0.015, 0.045, 0.09)
        for left in range(T, 0, -1)
        for p in range(0, 101, 10)
    ]
    return choice("react-stopping", prompts, reason=True)[:, 0].reshape(3, T, 11)


def stop_time(flags):
    return np.where(flags.any(1), flags.argmax(1), T)


def expect(grid, v, b, mu):
    nodes, w = np.polynomial.hermite.hermgauss(32)
    p = np.clip(b, 1e-7, 1 - 1e-7)

    def cond(mean):
        posterior = expit(logit(p)[:, None] + 2 * mu * (mean + 2**0.5 * nodes))
        return np.interp(posterior, grid, v) @ w / np.sqrt(np.pi)

    return p * cond(mu) + (1 - p) * cond(-mu)


@lru_cache(None)
def bellman(mu, cost):
    grid = np.linspace(0, 1, 1001)
    v = []
    c = []
    for t in reversed(range(T)):
        cont = (
            0.3 - 1.3 * grid
            if t == T - 1
            else -cost + DISC * expect(grid, v[-1], grid, mu)
        )
        c.append(cont)
        v.append(np.maximum(2 * grid - 1, cont))
    return grid, v[::-1], c[::-1]


def optimal(b, mu, cost):
    grid, v, c = bellman(mu, cost)
    return stop_time(
        np.column_stack(
            [2 * b[:, j] - 1 >= np.interp(b[:, j], grid, c[j]) for j in range(T)]
        )
    )


def upper(b, mu, cost):
    grid, v, c = bellman(mu, cost)
    mart = np.zeros(len(b))
    best = np.full(len(b), -np.inf)
    for j in range(T):
        if j:
            predicted = expect(grid, v[j], b[:, j - 1], mu)
            mart += DISC**j * (np.interp(b[:, j], grid, v[j]) - predicted)
        immediate = 2 * b[:, j] - 1
        if j == T - 1:
            immediate = np.maximum(immediate, 0.3 - 1.3 * b[:, j])
        best = np.maximum(
            best, DISC**j * immediate - cost * (1 - DISC**j) / (1 - DISC) - mart
        )
    return best


def utility(y, t, cost):
    a = np.minimum(t, T - 1)
    r = np.where(t == T, 0.3 - 1.3 * y, 2 * y - 1.0)
    return DISC**a * r - cost * (1 - DISC**a) / (1 - DISC)


@lru_cache(None)
def train(seed):
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    x, y, _ = simulate(rng(seed, "train"), 2048, 0.385, "train")
    binary = fit_binary(x.flatten()[:, None], y.repeat(T))

    def sliding(x):
        return sum(np.pad(x, ((0, 0), (i, 0)))[:, :T] for i in range(3))

    window = fit_binary(sliding(x).ravel()[:, None], y.repeat(T))
    gru = torch.nn.GRU(1, 12, batch_first=True)
    head = torch.nn.Linear(12, 1)
    opt = torch.optim.Adam([*gru.parameters(), *head.parameters()], lr=0.015)
    X = torch.tensor(x, dtype=torch.float32)[:, :, None]
    Y = torch.tensor(y, dtype=torch.float32)[:, None].expand(-1, T)
    for epoch in rounds(f"stopping-{seed}", 9, [gru, head], opt):
        for idx in torch.randperm(len(y)).split(128):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                head(gru(X[idx])[0]).squeeze(-1), Y[idx]
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return gru, head, binary, window, sliding


def evaluate(split, seed):
    g = rng(seed, split)
    rows = {}
    main = []
    sig = []
    gru, head, binary, window, sliding = train(seed)
    for mu in [0.26, 0.385, 0.52]:
        x, y, j = simulate(g, 512, mu, split)
        sig.append(j.tolist())
        exact = expit(np.cumsum(2 * mu * x, axis=1))
        with torch.no_grad():
            b = (
                torch.sigmoid(
                    head(gru(torch.tensor(x, dtype=torch.float32)[:, :, None])[0])
                )
                .squeeze(-1)
                .numpy()
            )
        single = binary(x.reshape(-1, 1)).reshape(x.shape)
        multi = window(sliding(x).reshape(-1, 1)).reshape(x.shape)
        for i, cost in enumerate([0.015, 0.045, 0.09]):
            key = f"mu={mu}/wait={cost}"
            if mu == 0.385:
                main.append(key)
            ideal = optimal(exact, mu, cost)
            dual = upper(exact, mu, cost)
            chat = react()[i, np.arange(T)[None, :], np.rint(10 * b).astype(int)]
            decisions = {
                "Fixed-Threshold": stop_time(x > 1.5),
                "Binary-Classifier": stop_time(single > 0.65),
                "Sliding-Window": stop_time(multi > 0.72),
                "ReAct-Proactive": stop_time(chat > 0.5),
                NAME: optimal(b, 0.385, cost),
                "No-History": optimal(single, 0.385, cost),
                "No-Wait-Cost": optimal(b, 0.385, 0.0),
                "Myopic": stop_time(2 * b - 1 >= 0.3 - 1.3 * b),
                "Exact-Belief": ideal,
            }
            for method, times in decisions.items():
                payoff = utility(y, times, cost)
                record(
                    rows,
                    key,
                    method,
                    utility=rate(payoff),
                    timing_regret=rate(utility(y, ideal, cost) - payoff),
                    dual_gap=rate(dual - payoff),
                    premature=rate(times[y == 0] < T),
                    missed=rate(times[y == 1] == T),
                    interactions=rate(np.minimum(times + 1, T)),
                    single_accuracy=rate((x > 0) == y[:, None]),
                    bayes=0.5 * (1 + math.erf(mu / 2**0.5)),
                )
    return result(rows, main, 512, sig, horizon=T)
