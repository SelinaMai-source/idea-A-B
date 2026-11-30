"""Policy objectives for the posterior trust region and marginal gate."""

import math
from time import perf_counter

import torch

from .common import C, elapsed


def logmean(log_ratio):
    return torch.logsumexp(log_ratio, dim=-1) - math.log(log_ratio.shape[-1])


def ppo_gate(ratio, advantage, epsilon=0.2):
    return ((advantage > 0) & (ratio < 1 + epsilon)) | (
        (advantage < 0) & (ratio > 1 - epsilon)
    )


def gate_loss(log_ratio, gate_ratio, advantage, epsilon=0.2):
    gate = ppo_gate(gate_ratio.detach(), advantage, epsilon)
    # This objective has the desired gradient. Its scalar value is not PPO-clip.
    return -(log_ratio.exp() * (advantage * gate).detach()).mean()


def constraint(log_ratio, posterior_bound):
    return -(logmean(log_ratio) if posterior_bound else log_ratio).mean()


def flat(items):
    return torch.cat([g.reshape(-1) for g in items])


def unpack(vector, parameters):
    return tuple(
        x.reshape_as(p)
        for x, p in zip(vector.split([p.numel() for p in parameters]), parameters)
    )


def cg(product, gradient, iterations):
    estimate = torch.zeros_like(gradient)
    residual = gradient.clone()
    direction = residual.clone()
    r2 = residual.dot(residual)
    initial = r2.clone()
    count = 0
    for _ in range(iterations):
        if r2 <= 1e-12 * initial or r2 <= 1e-20:
            break
        transformed = product(direction)
        curvature = direction.dot(transformed)
        if not torch.isfinite(curvature) or curvature <= 0:
            break
        step = r2 / curvature
        estimate = estimate + step * direction
        residual = residual - step * transformed
        next_r2 = residual.dot(residual)
        direction = residual + next_r2 / r2 * direction
        r2 = next_r2
        count += 1
    return estimate, count


def trust_step(
    parameters, log_density, advantage, radius, posterior_bound, exact_kl=None
):
    """Fixed candidate densities, average-score empirical Fisher, guarded line search."""
    start = perf_counter()
    # Keep the old point immutable after the successful copy into live parameters.
    base = tuple(p.detach().clone() for p in parameters)
    with torch.no_grad():
        old = log_density(base).detach()
    a = advantage.detach().to(old.dtype)

    def mean_score_values(*theta):
        return log_density(theta).mean(-1)

    score, transpose = torch.func.vjp(mean_score_values, *base)
    gradient = flat(transpose((a / len(a)).to(score.dtype))).detach()

    def fisher(v):
        tangent = unpack(v, base)
        _, projected = torch.func.jvp(mean_score_values, base, tangent)
        return flat(transpose(projected.detach() / len(a))).detach() + C["damping"] * v

    direction, count = cg(fisher, gradient, C["cg_steps"])
    norm2 = direction.dot(fisher(direction))
    times = {"metric_seconds": elapsed(start), "cg_iterations": count}
    start = perf_counter()
    old_obj = a.mean()
    chosen = base
    accepted = False
    log_ratio = torch.zeros_like(old)
    step_scale = 0.0
    probes = 0
    with torch.no_grad():
        if norm2 > 0 and torch.isfinite(norm2):
            step = unpack(direction * (2 * radius / norm2).sqrt(), base)
            for k in range(C["backtracks"]):
                probes += 1
                scale = C["backtrack_ratio"] ** k
                try_theta = tuple(p + scale * v for p, v in zip(base, step))
                trial = log_density(try_theta) - old
                surrogate = (a * logmean(trial).exp()).mean()
                region = constraint(trial, posterior_bound)
                if (
                    torch.isfinite(surrogate)
                    and torch.isfinite(region)
                    and surrogate > old_obj
                    and region <= radius
                ):
                    chosen, log_ratio, accepted, step_scale = (
                        try_theta,
                        trial,
                        True,
                        scale,
                    )
                    break
        for p, v in zip(parameters, chosen):
            p.copy_(v)
        bound = float(constraint(log_ratio, True))
        joint = float(constraint(log_ratio, False))
        objective = float((a * logmean(log_ratio).exp()).mean() - old_obj)
        true = exact_kl(base, chosen) if exact_kl else {}
    times.update(
        line_search_seconds=elapsed(start),
        line_search_accepted=int(accepted),
        line_search_probes=probes,
        step_scale=step_scale,
        surrogate_gain=objective,
        empirical_bound=bound,
        empirical_mean_log_constraint=joint,
        empirical_tightening=joint - bound,
        **true,
    )
    start = perf_counter()
    if old.shape[-1] > 1:
        tangent = unpack(direction, base)
        _, s = torch.func.jvp(lambda *theta: log_density(theta), base, tangent)
        moment = s.square().mean()
        times["directional_fisher_tightening"] = (
            float(1 - s.mean(1).square().mean() / moment) if moment > 0 else 0.0
        )
        first, second = s[:, :-1].flatten(), s[:, 1:].flatten()
        denominator = first.std(unbiased=False) * second.std(unbiased=False)
        times["adjacent_projected_score_correlation"] = (
            float(
                ((first - first.mean()) * (second - second.mean())).mean() / denominator
            )
            if denominator > 0
            else 0.0
        )
    times["projection_seconds"] = elapsed(start)
    return times


class CrossFittedGate:
    """Two heads. Labels are refreshed at every actor step before fitting."""

    def __init__(self, dimensions, seed, steps):
        self.steps = steps
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.heads = []
            for _ in range(2):
                model = torch.nn.Sequential(
                    torch.nn.Linear(dimensions, 64),
                    torch.nn.Tanh(),
                    torch.nn.Linear(64, 64),
                    torch.nn.Tanh(),
                    torch.nn.Linear(64, 1),
                    torch.nn.Softplus(),
                )
                model[-2].weight.data.zero_()
                model[-2].bias.data.fill_(math.log(math.expm1(1.0)))
                self.heads.append(model)
            self.optimizers = [
                torch.optim.Adam(m.parameters(), lr=C["head_lr"]) for m in self.heads
            ]

    def predict(self, inputs, folds, ratio):
        labels = ratio.detach()
        if not torch.isfinite(labels).all():
            raise FloatingPointError("Nonfinite terminal ratio labels")
        inputs, labels = inputs.detach().float(), labels.detach().float()
        if not torch.isfinite(labels).all():
            raise FloatingPointError("Terminal ratio labels exceed head precision")
        if not ((folds == 0).any() and (folds == 1).any()):
            raise ValueError("Each cross-fit training rollout must contain both folds")
        output = torch.empty_like(labels)
        for fold, (model, optimizer) in enumerate(zip(self.heads, self.optimizers)):
            use = folds == fold
            for _ in range(self.steps):
                optimizer.zero_grad(set_to_none=True)
                loss = (model(inputs[use]).squeeze(-1) - labels[use]).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite unclipped gate MSE")
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                output[~use] = model(inputs[~use]).squeeze(-1)
        if not torch.isfinite(output).all():
            raise FloatingPointError("Nonfinite cross-fitted predictions")
        return output.detach().to(ratio.dtype)

    def state_dict(self):
        return (
            [m.state_dict() for m in self.heads],
            [o.state_dict() for o in self.optimizers],
        )

    def load_state_dict(self, state):
        for objects, values in zip((self.heads, self.optimizers), state):
            for obj, value in zip(objects, values):
                obj.load_state_dict(value)
