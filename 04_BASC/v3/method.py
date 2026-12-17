"""BASC-v3. Only the public observation tape is consumed by this module."""

import torch
import torch.nn.functional as F
from torch import nn
from .leader import Leader
from .public import D, WIDTH, W, NOF, NOH, NOI, VARIANTS

# The two candidates change the context gain and then the IC credit horizon.
# Revisions are run only following review of the preceding development results.
SETTINGS = (
    dict(gain=1.0, ic=0.35, windows=2),
    dict(gain=4.0, ic=0.35, windows=2),
    dict(gain=4.0, ic=0.35, windows=5),
)


def targets(s):
    """A soft revealed-preference proxy, never a supervised cost label.

    If engagement fell after earning y per event, assign more likelihood
    to thresholds above y. Ignore unexposed windows and ties. Uniform prior.
    """
    h, r, score = 4 * s[:, 0], 4 * s[:, 1], s[:, 2]
    share = h / (h + r).clamp_min(1)
    change = share[1:] - share[:-1]
    rate = score[:-1] / h[:-1].clamp_min(1)
    grid = torch.linspace(0, 1, 21)
    evidence = 4 * (rate[:, None] - grid) * change.sign()[:, None]
    mask = (h[:-1] > 0) & ((h[1:] + r[1:]) > 0) & (change != 0)
    loglik = F.logsigmoid(evidence) * mask[:, None]
    threshold = loglik.cumsum(0).softmax(1) @ grid
    return torch.stack(
        [share, F.pad(change, (1, 0)), F.pad(threshold, (1, 0), value=0.5)], 1
    )


def shortfall(summary, threshold, k):
    # A block starts before any of its payoffs can enter the threshold.
    work = 4 * summary[:, 0].view(-1, k).sum(1)
    soups = summary[:, 2].view(-1, k).sum(1)
    realized = torch.where(work > 0, soups / work.clamp_min(1), 0.0)
    prior = F.pad(threshold[:-1], (1, 0), value=0.5)[::k]
    return (prior - realized).relu()


class Commitment(Leader):
    def __init__(self, base, name, revision):
        assert name in VARIANTS
        super().__init__(base, name)
        self.config = SETTINGS[revision]
        # Initialize in the same order for paired ablations.
        self.memory = nn.GRUCell(D, D)
        self.encoder = nn.GRUCell(WIDTH, D - 3)
        self.readout = nn.Linear(D - 3, 3)

    def initial(self):
        return torch.zeros(D - 3), torch.zeros(D)

    def advance(self, state, x):
        f, memory = state
        if self.name == NOF:
            latent = F.pad(x, (0, D - WIDTH))
            pred = None
        else:
            f = self.encoder(x, f)
            y = self.readout(f)
            pred = torch.stack((y[0].sigmoid(), y[1].tanh(), y[2].sigmoid()))
            latent = torch.cat((f, pred))
        if self.name != NOH:
            memory = self.memory(latent, memory)
        return (f, memory), self.config["gain"] * memory, pred

    def regularize(self, batch, aux):
        observations = batch.summaries
        truth = targets(observations)
        if self.name == NOF:
            extra = torch.tensor(0.0)
            # Keep IC active using the direct public proxy in lieu of the filter.
            threshold = truth[:, 2]
        else:
            pred = torch.stack(aux)
            extra = 0.2 * F.mse_loss(pred, truth)
            threshold = pred[:, 2].detach()
        k = self.config["windows"]
        short = shortfall(observations, threshold, k)
        weight = self.config["ic"] if self.name != NOI else 0.0
        adjusted = batch.training_reward / 20
        # End-of-block cost affects the sampled actions through the PPO
        # advantages. Equalize total exposure across temporal resolutions.
        adjusted[W * k - 1 :: W * k] -= weight * (k / 2) * short
        return (
            adjusted,
            extra,
            dict(
                auxiliary=extra.detach().item(),
                threshold=threshold.mean().item(),
                raw_proxy=truth[:, 2].mean().item(),
                ic_penalty=(weight * (k / 2) * short.sum()).item(),
            ),
        )
