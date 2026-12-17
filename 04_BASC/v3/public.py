"""The complete information boundary for learning a black-box leader."""

from dataclasses import dataclass
from itertools import product
import torch
from overcooked_ai_py.mdp.actions import Action

STATIC = ("FCP", "MEP", "COLE")
BB = "LOLA-DiCE (Black-Box)"
WB = "LOLA-DiCE (White-Box Oracle)"
MF = "M-FOS"
BASELINES = (*STATIC, BB, WB, MF)
FULL = "BASC-v3"
NOF, NOH, NOI = "w/o Effort-Filter", "w/o History-Commitment", "w/o IC-Regularizer"
VARIANTS = (FULL, NOF, NOH, NOI)
COSTS = (0.0, 0.3, 0.6, 1.0)
GRID = tuple(product(("pg", "dqn", "slack"), COSTS, (0, 1)))
E, W, H = 5, 40, 400
N = E * H
WIDTH = 12
D = 16


@dataclass(frozen=True, slots=True)
class Public:
    state: torch.Tensor
    visible_partner_state: torch.Tensor | None
    actions: torch.Tensor
    sparse: torch.Tensor
    training_reward: torch.Tensor
    work: torch.Tensor
    summaries: torch.Tensor


def summarize(work, sparse, actions, previous, i):
    a = actions[:, 1]
    x = torch.tensor(
        [
            work[:, 1].sum() / 4,
            work[:, 0].sum() / 4,
            sparse.sum() / 20,
            (a == Action.ACTION_TO_INDEX[Action.INTERACT]).mean(),
            (a == Action.ACTION_TO_INDEX[Action.STAY]).mean(),
        ],
        dtype=torch.float32,
    )
    return torch.cat((x, previous, torch.tensor([(i + 1) / 10, float(i == 9)])))
