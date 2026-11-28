"""Stationary MH candidates for the partial and final-prefix targets."""

from dataclasses import dataclass
import math
import time
import torch


@dataclass(frozen=True)
class Kernel:
    name: str
    rho: float = 0.15
    block: str = "global"
    guide: str = ""
    fork: str = ""
    target: str = "partial"
    M: int = 4


INITIAL = [
    *(Kernel(f"global_{rho:g}", rho) for rho in [0.15, 0.5, 0.8, 1.0]),
    *(
        Kernel(f"{block}_{rho:g}", rho, block)
        for block in ["time", "action"]
        for rho in [0.5, 1.0]
    ),
    Kernel("guide_full", guide="full"),
    Kernel("guide_diag", guide="diag"),
    Kernel("global_hard", 0.5, fork="hard"),
    Kernel("global_soft", 0.5, fork="soft"),
]
BRIDGES = [
    Kernel("bridge_pcn", 0.5, target="final"),
    Kernel("bridge_guide", guide="full", target="final"),
]


def coordinates(chain, old, obs, raw, target):
    if target == "partial":
        return chain.innovations(old, obs, raw)
    return torch.stack(
        [raw[:, 0]]
        + [
            (raw[:, l + 1] - chain.mean(old, raw[:, l], obs, l)) / chain.sigma
            for l in range(chain.L - 1)
        ],
        1,
    )


def physical(chain, old, obs, raw, xi, target):
    """Return physical paths and whitened residuals. Differentiable in xi."""
    k = chain.K
    if target == "partial":
        z = torch.cat((raw[:, 0, :k], xi[:, 0]), 1)
    else:
        z = xi[:, 0]
    path, residual = [z], []
    for l in range(chain.L):
        mu = chain.mean(old, z, obs, l)
        if target == "partial" or l == chain.L - 1:
            residual.append((raw[:, l + 1, :k] - mu[:, :k]) / chain.sigma)
        if l == chain.L - 1:
            z = raw[:, -1]
        elif target == "partial":
            z = torch.cat(
                (raw[:, l + 1, :k], mu[:, k:] + chain.sigma * xi[:, l + 1]), 1
            )
        else:
            z = mu + chain.sigma * xi[:, l + 1]
        path.append(z)
    return torch.stack(path, 1), torch.stack(residual, 1).flatten(1)


def gaussian_guide(chain, old, obs, raw, shape, target, covariance, shared_jac=None):
    zero = raw.new_zeros((len(raw), *shape))

    def residual(x, o, r):
        return physical(chain, old, o[None], r[None], x.reshape(1, *shape), target)[1][
            0
        ]

    flat = zero.flatten(1)
    if shared_jac is None:
        jac = torch.func.vmap(torch.func.jacrev(residual))(flat, obs, raw).double()
    else:
        jac = shared_jac.double()
    with torch.no_grad():
        e0 = physical(chain, old, obs, raw, zero, target)[1].double()
        jt = jac.transpose(-1, -2)
        precision = jt @ jac + torch.eye(flat.shape[1], dtype=torch.float64)
        lower = torch.linalg.cholesky(precision)
        mean = torch.cholesky_solve(-(jt @ e0.unsqueeze(-1)), lower).squeeze(-1)
        cov = torch.cholesky_inverse(lower)
        chol = (
            torch.linalg.cholesky(cov)
            if covariance == "full"
            else cov.diagonal(dim1=-2, dim2=-1).sqrt().diag_embed()
        )
    return mean.detach(), chol.detach()


def guide_logpdf(x, mean, chol):
    solved = torch.linalg.solve_triangular(chol, (x - mean).unsqueeze(-1), upper=False)
    # Normalizing constant cancels within the same fixed guide.
    return -0.5 * solved.square().sum((-1, -2)) - chol.diagonal(
        dim1=-2, dim2=-1
    ).log().sum(-1)


def fork_weights(probabilities, M):
    return torch.cat((1 - probabilities.sum(1, keepdim=True) / M, probabilities / M), 1)


@torch.no_grad()
def candidates(chain, old, obs, raw, kernel, gen, shared_jac=None):
    start = time.perf_counter()
    if kernel.M == 1 or kernel.target == "partial" and chain.K == raw.size(2):
        return (
            raw[:, None],
            torch.ones(len(raw), 1, dtype=torch.float64),
            dict(
                posterior_seconds=0.0,
                guide_seconds=0.0,
                acceptance=None,
                movement=0.0,
                proposal_count=0,
                reconstruction_forwards=0,
                guide_forward_batches=0,
                guide_reverse_directions=0,
            ),
        )
    anchor = coordinates(chain, old, obs, raw, kernel.target)
    shape = anchor.shape[1:]
    current = anchor
    state = raw
    _, e = physical(chain, old, obs, raw, anchor, kernel.target)
    ll = -0.5 * e.double().square().sum(-1)
    baseline_ll = ll
    guide_seconds = 0.0
    if kernel.guide:
        t = time.perf_counter()
        mean, chol = gaussian_guide(
            chain, old, obs, raw, shape, kernel.target, kernel.guide, shared_jac
        )
        guide_seconds = time.perf_counter() - t
    states = [raw]
    probabilities, decisions, moves = [], [], []
    for j in range(kernel.M - 1):
        xi = anchor if kernel.fork else current
        old_ll = baseline_ll if kernel.fork else ll
        if kernel.guide:
            eps = torch.randn(mean.shape, generator=gen, dtype=mean.dtype)
            prop = (
                (mean + (chol @ eps.unsqueeze(-1)).squeeze(-1))
                .reshape_as(xi)
                .to(xi.dtype)
            )
        else:
            prop = xi.clone()
            block = (
                (slice(None), j % shape[0])
                if kernel.block == "time"
                else (
                    (slice(None), slice(None), j % shape[1])
                    if kernel.block == "action"
                    else (...,)
                )
            )
            block_x = xi[block]
            prop[block] = math.sqrt(
                1 - kernel.rho**2
            ) * block_x + kernel.rho * torch.randn(
                block_x.shape, generator=gen, dtype=block_x.dtype
            )
        y, e = physical(chain, old, obs, raw, prop, kernel.target)
        prop_ll = -0.5 * e.double().square().sum(-1)
        log_alpha = prop_ll - old_ll
        if kernel.guide:
            x, p = xi.flatten(1).double(), prop.flatten(1).double()
            log_alpha += (
                -0.5 * (p.square() - x.square()).sum(-1)
                + guide_logpdf(x, mean, chol)
                - guide_logpdf(p, mean, chol)
            )
        alpha = log_alpha.clamp(max=0).exp()
        accepted = torch.rand(len(xi), generator=gen, dtype=torch.float64) < alpha
        probabilities.append(alpha)
        decisions.append(accepted.double())
        moves.append(
            (y - raw).double().flatten(1).square().mean(1)
            * (alpha if kernel.fork == "soft" else accepted)
        )
        if kernel.fork:
            states.append(y)
        else:
            current = torch.where(accepted[:, None, None, None], prop, current)
            state = torch.where(accepted[:, None, None, None], y, state)
            ll = torch.where(accepted, prop_ll, ll)
            states.append(state)
    weights = (
        fork_weights(
            torch.stack(probabilities if kernel.fork == "soft" else decisions, 1),
            kernel.M,
        )
        if kernel.fork
        else torch.full((len(raw), kernel.M), 1 / kernel.M, dtype=torch.float64)
    )
    paths = torch.stack(states, 1)
    return (
        paths,
        weights,
        dict(
            acceptance=float(torch.stack(decisions).mean()),
            acceptance_probability=float(torch.stack(probabilities).mean()),
            movement=float(torch.stack(moves).mean().sqrt())
            if kernel.fork
            else float((paths[:, 1:] - raw[:, None]).double().square().mean().sqrt()),
            posterior_seconds=time.perf_counter() - start,
            guide_seconds=guide_seconds,
            proposal_count=len(raw) * (kernel.M - 1),
            reconstruction_forwards=chain.L * (kernel.M + 1) - 1,
            guide_forward_batches=chain.L * (1 + (shared_jac is None))
            if kernel.guide
            else 0,
            guide_reverse_directions=len(raw) * e.shape[1]
            if kernel.guide and shared_jac is None
            else 0,
        ),
    )
