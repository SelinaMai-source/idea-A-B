"""PPO and public-history baselines. The optimizer never sees a simulator."""

import copy
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy.signal import lfilter
from realv2.panel.cook import fast_policy, magic, norm, logprob
from realv2.panel.kitchen import DIM, net
from .public import BB, WB, MF, D, WIDTH, N, W


class Controller:
    def __init__(self, model):
        self.model = model
        self.forward = fast_policy(model.actor)
        self.state = model.initial()
        self.context = np.zeros(D, np.float32)
        self.buf = np.zeros(DIM + D, np.float32)

    def logits(self, x):
        self.buf[:DIM] = x
        self.buf[DIM:] = self.context
        return self.forward(self.buf)

    @torch.no_grad()
    def observe(self, summary):
        self.state, context, _ = self.model.advance(self.state, summary)
        self.context = context.numpy()


def dice(logp, features, observed, batch):
    """LOLA in a common perturbation of the partner's final linear layer.

    The oracle uses pre-update embeddings and logits of all 50 actual windows.
    The other variant sees only predictions from its own imitation model.
    """
    phi = (
        torch.zeros(6, features.size(1), requires_grad=True),
        torch.zeros(6, requires_grad=True),
    )
    logits = observed + F.linear(features, *phi)
    hp = logits.log_softmax(-1).gather(1, batch.actions[:, 1:]).flatten()
    weight = magic((logp + hp).view(-1, W).cumsum(1)).flatten()
    obj = -(weight * batch.training_reward / 20).mean()
    g = torch.autograd.grad(obj, phi, create_graph=True)
    # Both agents are assumed to optimize the public common reward in this response model.
    return -0.02 * sum((v * v.detach()).sum() for v in g)


class Leader(nn.Module):
    def __init__(self, base, name):
        super().__init__()
        self.name = name
        self.actor = copy.deepcopy(base)
        self.actor[0] = nn.Linear(DIM + D, 128)
        with torch.no_grad():
            self.actor[0].weight[:, :DIM].copy_(base[0].weight)
            self.actor[0].weight[:, DIM:].zero_()
            self.actor[0].bias.copy_(base[0].bias)
        self.critic = nn.Sequential(
            nn.Linear(DIM + D, 128),
            nn.Tanh(),
            nn.Linear(128, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )
        if name == MF:
            self.inner = nn.GRUCell(WIDTH, D)
            self.outer = nn.GRUCell(D, D)
        if name == BB:
            self.surrogate = net(DIM)

    def controller(self):
        return Controller(self)

    def initial(self):
        return torch.zeros(D), torch.zeros(D)

    def advance(self, state, x):
        inner, meta = state
        if self.name == MF:
            inner = self.inner(x, inner)
            if x[-1]:
                meta = self.outer(inner, meta)
                inner = torch.zeros_like(inner)
        return (inner, meta), meta, None

    def replay(self, summaries):
        state = self.initial()
        contexts = [torch.zeros(D)]
        aux = []
        for x in summaries:
            state, z, pred = self.advance(state, x)
            contexts.append(z)
            if pred is not None:
                aux.append(pred)
        return torch.stack(contexts[:-1]).repeat_interleave(W, 0), aux

    def regularize(self, batch, aux):
        return batch.training_reward / 20, torch.tensor(0.0), {}


class PPO:
    def __init__(self, policy):
        self.policy = policy
        shared = [
            p
            for k, p in policy.named_parameters()
            if k.split(".")[0] not in ("actor", "critic", "surrogate")
        ]
        self.opt = torch.optim.Adam(
            [
                dict(params=policy.actor.parameters(), lr=0.00015),
                dict(params=policy.critic.parameters(), lr=0.001),
                dict(params=shared, lr=0.001),
            ]
        )
        if policy.name == BB:
            self.fit = torch.optim.Adam(policy.surrogate.parameters(), lr=0.002)

    def checkpoint(self):
        return dict(
            policy=self.policy.state_dict(),
            opt=self.opt.state_dict(),
            fit=self.fit.state_dict() if hasattr(self, "fit") else None,
        )

    def load(self, state):
        self.policy.load_state_dict(state["policy"])
        self.opt.load_state_dict(state["opt"])
        if hasattr(self, "fit"):
            self.fit.load_state_dict(state["fit"])

    def imitate(self, b):
        x = b.visible_partner_state
        surrogate = self.policy.surrogate
        for _ in range(3):
            for sl in range(0, N, 250):
                loss = F.cross_entropy(
                    surrogate(x[sl : sl + 250]), b.actions[sl : sl + 250, 1]
                )
                self.fit.zero_grad()
                loss.backward()
                self.fit.step()
        self.fit.zero_grad(set_to_none=True)
        with torch.no_grad():
            z = surrogate[:-1](x)
            return z, surrogate[-1](z)

    def update(self, b, privileged=None):
        m = self.policy
        if (privileged is not None) != (m.name == WB):
            raise ValueError("Oracle observations permitted exclusively in WB training")
        if m.name == BB:
            privileged = self.imitate(b)
        with torch.no_grad():
            ctx, aux = m.replay(b.summaries)
            data = torch.cat((b.state, ctx), 1)
            old = logprob(m.actor, data, b.actions[:, 0])
            value = m.critic(data).flatten()
            r, _, diag = m.regularize(b, aux)
            # Undiscounted 2,000-step episode. Mix long MC credit with GAE.
            td = r + F.pad(value[1:], (0, 1)) - value
            gae = torch.from_numpy(
                lfilter([1], [1, -0.97], td.numpy()[::-1])[::-1].copy()
            ).float()
            mc = r.flip(0).cumsum(0).flip(0) - value
            adv = norm(0.8 * norm(gae) + 0.2 * norm(mc))
            target = gae + value
        for epoch in range(3):
            ctx, aux = m.replay(b.summaries)
            data = torch.cat((b.state, ctx), 1)
            log = m.actor(data).log_softmax(-1)
            lp = log.gather(1, b.actions[:, 0:1]).flatten()
            ratio = (lp - old).exp()
            actor = -torch.minimum(adv * ratio, adv * ratio.clamp(0.8, 1.2)).mean()
            val = F.smooth_l1_loss(m.critic(data).flatten(), target)
            _, extra, _ = m.regularize(b, aux)
            loss = actor + 0.5 * val + 0.01 * (log.exp() * log).sum(-1).mean() + extra
            if privileged is not None and epoch == 0:
                term = dice(lp, *privileged, b)
                diag["dice_term"] = term.item()
                loss = loss + term
            self.opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            self.opt.step()
        return dict(
            diag, loss=loss.item(), context_norm=ctx.detach().norm(dim=1).mean().item()
        )
