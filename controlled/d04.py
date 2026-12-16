from .base import *
from .grids import trajectories, LAYOUTS
from .language import choice

NAME = "BASC"
METRIC = "return"
SIGN = 1
BASIC = ["FCP", "MEP", "COLE", "Myopic-PPO", "LOLA-Ex"]
BASELINES = BASIC + [m + "-Lag" for m in BASIC]
FAIR = [m + "-Lag" for m in BASIC]
ABLATIONS = ["No-Inertia", "No-Response", "No-Dual"]
PROXIES = ["proximal", "Q-learning", "fictitious-play", "Qwen"]
INFO = """五个 Overcooked-AI 布局中的真实移动与受阻记录用于构建双动作 HRI 协调博弈。指标是宏动作团队收益，不等同于烹饪得分。FCP 从自博弈早中晚策略取样，MEP 最大化种群熵并按回报逆序抽样，COLE 在小型支付图上枚举 Shapley 边际并逆向加权。PPO 使用截断代理更新，LOLA 对对方的一步更新求导。全部为相同标量策略上的迁移实现。每轮所有策略看到相同长度的伙伴动作样本。Lag 与 BASC 共用负担上限及对偶更新。另保留无约束对照，不把其收益当作安全结论。"""
THEORY = """惯性乘子作用在整个响应导数上。若标量响应求解的迭代因子为 q 且 |q|<1，截断到 K 的导数误差等于 |q|^(K+1) 乘精确导数绝对值。此界只针对内部近端模型，Q 学习、虚拟博弈与语言模型没有收缩保证。"""
BUDGET = (
    "每个布局与代理 40 轮，每轮 32 次伙伴选择。约束上限 0.23。统一二元策略和观测通道。"
)


@lru_cache(None)
def human_table():
    return choice(
        "partner",
        [
            f"You share a kitchen task in {layout}. In the past the robot covered {x}% of your duties. Choose A to do your share or B to leave it to the robot. Consider cooperation and your own effort. Reply A or B."
            for layout in LAYOUTS
            for x in range(0, 101, 10)
        ],
    )[:, 1].reshape(5, 11)


def payoff(i):
    traj = trajectories()[LAYOUTS[i]]
    delay = traj[:, :, 2:].mean()
    progress = traj[:, :, :2].mean()
    # Rows = split / cover, columns = work / free-ride.
    return np.array([[1 + progress, 0.2 * progress], [0.9 - delay / 3, 1.1 - delay]])


def value(M, p, h):
    return (1 - p) * ((1 - h) * M[0, 0] + h * M[0, 1]) + p * (
        (1 - h) * M[1, 0] + h * M[1, 1]
    )


def dx(M, h):
    return (M[1, 0] - M[0, 0]) * (1 - h) + (M[1, 1] - M[0, 1]) * h


def graph(pop, M):
    from itertools import combinations

    n = len(pop)
    A = value(M, pop[:, None], pop[None, :])
    w = A / (A.sum(1, keepdims=True) + 1e-8)
    pg = np.ones(n) / n
    for _ in range(18):
        pg = 0.15 / n + 0.85 * pg @ w
    bad = 1 / (pg + 1e-5)
    weighted = A * np.outer(bad, bad)

    def v(S):
        return weighted[np.ix_(S, S)].mean() if S else 0

    sv = np.zeros(n)
    for j in range(n):
        others = [i for i in range(n) if i != j]
        for size in range(n):
            for S in combinations(others, size):
                sv[j] += (v(S + (j,)) - v(S)) / (n * math.comb(n - 1, size))
    return normal(1 / (sv - sv.min() + 0.05 * np.abs(sv).mean() + 1e-6))


def populations(M, g):
    init = g.uniform(0.08, 0.92, 6)
    f = init.copy()
    e = init.copy()
    cole = init[:2]
    pool = []
    for it in range(25):
        if it in (0, 12, 24):
            pool.extend(f.tolist())
        f = expit(logit(f) + 0.25 * dx(M, f) * f * (1 - f))
        e = expit(logit(e) + 0.25 * (dx(M, e) - 0.1 * logit(e.mean())) * e * (1 - e))
        if it in (3, 9, 15, 21):
            h = cole @ graph(cole, M)
            x = cole[-1]
            for _ in range(15):
                x = expit(logit(x) + 0.3 * x * (1 - x) * (dx(M, h) + 0.2 * dx(M, x)))
            cole = np.append(cole, x)
    return np.array(pool), e, cole, graph(cole, M)


def ppo(p, adv):
    old = p.copy()
    for _ in range(4):
        ratio = p / old
        other = (1 - p) / (1 - old)
        d = old * (1 - old) * adv
        keep1 = np.where(adv >= 0, ratio < 1.2, ratio > 0.8)
        keep0 = np.where(adv <= 0, other < 1.2, other > 0.8)
        grad = d * (keep1 / old + keep0 / (1 - old))
        p = expit(logit(p) + 0.42 * p * (1 - p) * grad)
    return p


def play(i, proxy, g, pop, table):
    M = payoff(i)
    pool, e, c, cw = pop
    methods = (
        BASELINES
        + [NAME]
        + ABLATIONS
        + [f"K={k}" for k in (0, 1, 2, 3, 5)]
        + ["dual=.1", "dual=1"]
    )
    n = len(methods)
    p = np.full(n, g.uniform(0.35, 0.65))
    h = np.full(n, 0.35)
    dual = np.zeros(n)
    q = np.zeros((n, 2))
    history = p.copy()
    moment = np.zeros(n)
    a = np.full(n, 0.5)
    b = np.ones(n)
    old = h.copy()
    D = np.array(
        [m.endswith("-Lag") or (m not in BASIC and m != "No-Dual") for m in methods]
    )
    depth = np.array([int(m[2:]) if m.startswith("K=") else 3 for m in methods])
    eta = np.array([float(m[5:]) if m.startswith("dual=") else 0.45 for m in methods])
    total = []
    for t in range(40):
        history = 0.78 * history + 0.22 * p
        if proxy == "proximal":
            h = 0.38 * h + 0.62 * ((old + p) / 2)
        elif proxy == "Q-learning":
            h = expit(3 * (q[:, 1] - q[:, 0])) * 0.94 + 0.03
        elif proxy == "fictitious-play":
            moment = 0.75 * moment + 0.25 * (history - 0.4)
            h = expit(6 * moment + g.normal(0, 0.31))
        else:
            h = np.interp(history, np.linspace(0, 1, 11), table[i])
        acts = g.random((1, 32)) < h[:, None]
        obs = acts.mean(1)
        rob = g.random((1, 32)) < p[:, None]
        pay = M[rob.astype(int), acts.astype(int)]
        burden = (rob & acts).mean(1)
        for action in range(2):
            flag = acts == action
            r = pay + 0.32 * acts
            q[:, action] += (
                0.25
                * ((flag * r).sum(1) - q[:, action] * flag.sum(1))
                / np.maximum(flag.sum(1), 1)
            )
        signal = (p - old) / 2
        a += signal * (obs - old)
        b += signal**2
        rho = np.clip(a / b, 0.01, 1)
        resp = rho * 0.5 * (1 - 0.4 ** (depth + 1))
        total.append(
            np.stack([pay.mean(1), burden, rho, np.abs(rho * 0.5 - resp)], axis=1)
        )
        assumed = obs.copy()
        fcp = g.choice(pool)
        cv = g.choice(c, p=cw)
        u = g.random()
        for j, m in enumerate(methods):
            base = m.removesuffix("-Lag")
            if base == "FCP":
                assumed[j] = fcp
            if base == "MEP":
                rank = np.argsort(np.argsort(-value(M, p[j], e))) + 1
                assumed[j] = e[np.searchsorted(np.cumsum(normal(rank)), u)]
            if base == "COLE":
                assumed[j] = cv
            if base in BASIC or m == "No-Response":
                resp[j] = 0.0
            if m == "No-Inertia":
                resp[j] = 0.5 * (1 - 0.4 ** (depth[j] + 1))
        direct = dx(M, assumed) - dual * obs
        slope = dx(M.T, p) - dual * p
        adv = direct + slope * resp
        for j, m in enumerate(methods):
            if m.startswith("LOLA"):
                # One-step opponent logit gradient and its mixed derivative.
                dh = obs[j] * (1 - obs[j])
                step = 0.6 * dh * (dx(M.T, p[j]) + 0.32)
                future = expit(logit(obs[j]) + step)
                mixed = 0.6 * dh * (M[1, 1] - M[0, 1] - M[1, 0] + M[0, 0])
                adv[j] = (
                    dx(M, future)
                    - dual[j] * future
                    + slope[j] * future * (1 - future) * mixed
                )
        p = ppo(p, adv)
        dual = np.maximum(0, dual + eta * (burden - 0.23)) * D
        old = obs
    scores = np.array(total).mean(0)
    return {
        m: dict(
            zip(["return", "burden", "rho_hat", "truncation_error"], v),
            violation=max(v[1] - 0.23, 0),
            interactions=1280,
        )
        for m, v in zip(methods, scores)
    }


def evaluate(split, seed):
    rows = {}
    g = rng(seed, split)
    table = human_table()
    for i, layout in enumerate(LAYOUTS):
        pop = populations(payoff(i), g)
        for proxy in PROXIES:
            for m, row in play(i, proxy, g, pop, table).items():
                record(rows, layout + "/" + proxy, m, **row)
    return result(
        rows,
        list(rows),
        len(rows) * 1280,
        [seed, split, LAYOUTS, PROXIES],
        layouts=LAYOUTS,
        proxies=PROXIES,
    )
