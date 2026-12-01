"""Controlled six-dimensional Gaussian updates with exact population reward and KL."""

from time import perf_counter

import torch

from psr.cpu_gate_v3 import p1
from psr.cpu_gate_v3.objectives import constraint, logmean

from .common import C, csv, digest, rng, source, write

DT = torch.float64
M = C["mechanism"]
GAMMA = 0.99
TASKS = ("LinearContext", "LinearSequence")


def policy_terms(weight, laws):
    idx = laws.laws["Y"].index
    design = laws.drift[idx]
    return design @ weight[0], design @ weight[1:].T, laws.cov[idx][:, idx]


def trajectory_moments(weight, laws):
    bias, linear, cov = policy_terms(weight, laws)
    identity = torch.eye(2, dtype=DT)
    system = 0.8 * identity + 0.24 * linear
    drift = 0.24 * bias
    process = 0.24**2 * cov + 0.1**2 * identity
    mean, variance = torch.zeros(2, dtype=DT), identity
    for i in range(p1.HORIZON):
        yield mean, variance
        mean = system @ mean + drift
        variance = system @ variance @ system.T + process


def expected_return(task, weight, laws):
    bias, linear, cov = policy_terms(weight, laws)
    if task == "LinearContext":
        return -(
            (bias - 0.75).square().sum()
            + (linear - 0.8 * torch.eye(2, dtype=DT)).square().sum() / 3
            + cov.trace()
        )
    values = []
    for i, (mean, variance) in enumerate(trajectory_moments(weight, laws)):
        state_second = mean.square().sum() + variance.trace()
        y_second = (bias + linear @ mean).square().sum() + (
            linear @ variance @ linear.T + cov
        ).trace()
        values.append(-(GAMMA**i) * (state_second + 0.12 * y_second))
    return torch.stack(values).sum()


def future_values(weight, laws):
    """Quadratic cost-to-go including future noise. The scalar cancels in A(s,y)."""
    bias, linear, _ = policy_terms(weight, laws)
    identity = torch.eye(2, dtype=DT)
    system = 0.8 * identity + 0.24 * linear
    matrix, vector = torch.zeros((2, 2), dtype=DT), torch.zeros(2, dtype=DT)
    matrices, vectors = [matrix], [vector]
    for _ in range(p1.HORIZON):
        vector = 0.12 * linear.T @ bias + GAMMA * system.T @ (
            matrix @ (0.24 * bias) + vector
        )
        matrix = (
            identity + 0.12 * linear.T @ linear + GAMMA * system.T @ matrix @ system
        )
        matrices.append(matrix)
        vectors.append(vector)
    return torch.stack(matrices[::-1]), torch.stack(vectors[::-1])


def occupation(task, weight, laws, seed):
    n = M["samples"]
    gen = rng(seed)
    if task == "LinearContext":
        obs = 2 * torch.rand(n, 2, dtype=DT, generator=gen) - 1
        return (
            obs,
            torch.zeros(n, dtype=torch.long),
            torch.diag(torch.tensor([1.0, 1 / 3, 1 / 3], dtype=DT)),
            1.0,
        )
    probs = GAMMA ** torch.arange(p1.HORIZON, dtype=DT)
    time = torch.multinomial(probs, n, replacement=True, generator=gen)
    means, covs = map(torch.stack, zip(*trajectory_moments(weight, laws)))
    obs = means[time] + (
        torch.linalg.cholesky(covs[time])
        @ torch.randn(n, 2, 1, dtype=DT, generator=gen)
    ).squeeze(-1)
    gram = torch.zeros((3, 3), dtype=DT)
    for i, (mean, cov) in enumerate(zip(means, covs)):
        x = torch.cat((torch.ones(1, dtype=DT), mean))
        moment = x.outer(x)
        moment[1:, 1:] += cov
        gram += probs[i] * moment
    return obs, time, gram / probs.sum(), float(probs.sum())


def compute_advantage(task, obs, y, time, weight, laws):
    bias, linear, cov = policy_terms(weight, laws)
    mu = obs @ linear.T + bias
    if task == "LinearContext":
        target = p1.targets(obs)
        return (
            (mu - target).square().sum(-1) + cov.trace() - (y - target).square().sum(-1)
        )
    matrices, vectors = future_values(weight, laws)
    matrix, vector = matrices[time + 1], vectors[time + 1]
    nxt, mean_nxt = 0.8 * obs + 0.24 * y, 0.8 * obs + 0.24 * mu

    def quad(x):
        return torch.einsum("ni,nij,nj->n", x, matrix, x) + 2 * (vector * x).sum(-1)

    return 0.12 * (mu.square().sum(-1) + cov.trace() - y.square().sum(-1)) + GAMMA * (
        quad(mean_nxt) + 0.24**2 * torch.einsum("nij,ji->n", matrix, cov) - quad(nxt)
    )


def scores(law, residual, features):
    actor_score = residual @ law.design
    return (features[:, None, :, None] * actor_score[..., None, :]).flatten(2)


def metrics(scores_):
    x = scores_.flatten(0, 1)
    avg = scores_.mean(1)
    return x.T @ x / len(x), avg.T @ avg / len(avg)


def exact_kl(law, gram, delta):
    delta_mean = delta @ law.design.T
    return 0.5 * torch.trace(delta_mean.T @ gram @ delta_mean)


def evaluate(task, seed):
    begun = perf_counter()
    laws = p1.Laws()
    policy = p1.Actor()
    old = torch.tensor(M["old_weight"], dtype=DT)
    with torch.no_grad():
        policy.weight.copy_(old)
    base_seed = seed + C["seed_offsets"]["mechanism"]
    obs, time, gram, scale = occupation(task, old, laws, base_seed)
    trace, _ = p1.CHAIN.sample(policy, obs, rng(base_seed + 1))
    path = trace.detach().flatten(1)
    bank = laws.posterior(policy, obs, path, rng(base_seed + 2), M["M"])
    features = p1.features(obs)
    a = compute_advantage(task, obs, trace[:, -1, 0].detach(), time, old, laws)
    true_grad = (
        torch.func.grad(lambda w: expected_return(task, w, laws))(old).flatten() / scale
    )
    base_value = float(expected_return(task, old, laws))
    identity = torch.eye(old.numel(), dtype=DT)
    setups = {}
    base_metrics = {}
    for key in ("X", "U", "Y"):
        law = laws.laws[key]
        q = law.whiten(bank if key == "X" else path[:, None])
        x = features[:, None]
        residual = q - law.mean(x, old)
        score = scores(law, residual, features)
        base_metrics[key] = metrics(score)
        setups[key] = (law, q, (a[:, None] * score.mean(1)).mean(0))
    setup_seconds = perf_counter() - begun
    rows = []
    arms = [
        ("F_X_mean_log", "X", 0, False),
        ("F_X_log_mean", "X", 0, True),
        ("F_M_mean_log", "X", 1, False),
        ("F_M_log_mean", "X", 1, True),
        ("exact_U", "U", 0, False),
        ("exact_Y", "Y", 0, False),
    ]
    for arm, variable, metric_index, bound in arms:
        step_started = perf_counter()
        law, q, g = setups[variable]
        theta = base_metrics[variable][metric_index] + M["damping"] * identity
        vector = torch.linalg.solve(theta, g)
        unit_delta = vector.reshape_as(old)
        raw_start = unit_delta * (2 * M["radius"] / vector.dot(theta @ vector)).sqrt()
        matched = (
            unit_delta
            * (
                M["matched_execution_kl"] / exact_kl(laws.laws["Y"], gram, unit_delta)
            ).sqrt()
        )
        old_lp = law.score(q, features[:, None], old)
        raw_delta = torch.zeros_like(old)
        backtracks = M["backtracks"]
        for i in range(backtracks):
            trial_delta = raw_start * 0.5**i
            log_r = law.score(q, features[:, None], old + trial_delta) - old_lp
            gain = (a * (logmean(log_r).exp() - 1)).mean()
            region = (
                constraint(log_r, bound)
                if variable == "X"
                else exact_kl(law, gram, trial_delta)
            )
            if region <= M["radius"] and gain > 0:
                raw_delta, backtracks = trial_delta, i
                break
        wall = perf_counter() - step_started
        for kind, delta in (("raw", raw_delta), ("execution_kl_matched", matched)):
            log_r = law.score(q, features[:, None], old + delta) - old_lp
            rows.append(
                dict(
                    task=task,
                    seed=seed,
                    method=arm,
                    comparison=kind,
                    bank_fingerprint=digest(bank.tolist()),
                    reward_gain=float(expected_return(task, old + delta, laws))
                    - base_value,
                    KL_Y=float(exact_kl(laws.laws["Y"], gram, delta)),
                    KL_U=float(exact_kl(laws.laws["U"], gram, delta)),
                    KL_X=float(exact_kl(laws.laws["X"], gram, delta)),
                    KL_full_latent=float(exact_kl(laws.laws["full"], gram, delta)),
                    mean_log=float(constraint(log_r, False)),
                    log_mean=float(constraint(log_r, True)),
                    step_norm=float(delta.norm()),
                    backtracks=backtracks,
                    gradient_relative_error=float(
                        (g - true_grad).norm() / true_grad.norm()
                    ),
                    gradient_cosine=float(
                        g.dot(true_grad) / (g.norm() * true_grad.norm())
                    ),
                    direction_cosine_to_pop_gradient=float(
                        vector.dot(true_grad) / (vector.norm() * true_grad.norm())
                    ),
                    setup_seconds=setup_seconds,
                    update_seconds=wall,
                    direction=delta.flatten().tolist(),
                    sample_gradient=g.tolist(),
                    exact_gradient=true_grad.tolist(),
                    old_expected_return=base_value,
                )
            )
    return rows


def execute():
    rows = [
        r
        for task in TASKS
        for seed in C["development_seeds"]
        for r in evaluate(task, seed)
    ]
    write(
        "mechanism.json",
        {"source": {task: source(task) for task in TASKS}, "config": M, "rows": rows},
    )
    csv("mechanism.csv", rows)
    return rows
