from dataclasses import dataclass
import torch


@dataclass
class ChunkResult:
    observation: object
    reward: float
    kappa: int
    terminated: bool
    truncated: bool
    info: dict
    chunk_any_success: bool = False


def execute_chunk(env, action, K, gamma=0.999, remaining=None):
    """Never reset within a chunk. K is fixed before generation."""
    reward = 0.0
    info = {}
    any_success = False
    term = trunc = False
    limit = K if remaining is None else min(K, remaining)
    if limit < 1:
        raise ValueError("empty chunk")
    for j in range(limit):
        obs, r, term, trunc, info = env.step(action[j])
        any_success |= bool(info.get("success", False))
        reward += gamma**j * float(r)
        if term or trunc:
            break
    return ChunkResult(obs, reward, j + 1, term, trunc, info, any_success)


def gae(
    rewards, values, next_values, kappas, terminated, truncated, gamma=0.999, lam=0.95
):
    """lambda is per primitive step; truncation bootstraps but stops recursion."""
    advantages = torch.zeros_like(values)
    acc = torch.zeros_like(values[-1])
    for i in reversed(range(len(rewards))):
        discount = gamma ** kappas[i]
        delta = rewards[i] + discount * (1 - terminated[i]) * next_values[i] - values[i]
        acc = (
            delta
            + discount
            * (lam ** kappas[i])
            * (1 - terminated[i])
            * (1 - truncated[i])
            * acc
        )
        advantages[i] = acc
    return advantages, advantages + values
