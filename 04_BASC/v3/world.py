"""The simulator owns the BC copy, private utility and all follower updates."""

import copy
import numpy as np
import torch
import torch.nn.functional as F
from realv2.panel import cook as c
from .public import E, H, N, W, Public, summarize


def adapt(model, anchor, kind, cost, x, a, r, work, tail, done):
    # A soup is one unit of private utility. The simulator alone knows cost.
    payoff = r / 20 - cost * work[:, 1]
    p = model(x)
    with torch.no_grad():
        p0 = anchor(x).softmax(-1)
    if kind == "dqn":
        with torch.no_grad():
            q = model(torch.cat((x[1:], tail[None]))).amax(-1)
            if done:
                q[-1] = 0
        loss = F.smooth_l1_loss(p.gather(1, a[:, None]).flatten(), payoff + 0.96 * q)
    else:
        advantage = c.norm(c.discount(payoff))
        if kind == "slack":
            # Advantage-weighted imitation with loss aversion while behind.
            behind = work[:, 0].cumsum(0) > work[:, 1].cumsum(0)
            advantage = advantage * (1 + behind * (advantage < 0) * cost)
            advantage = torch.exp(advantage.clamp(-3, 2))
            advantage = advantage / advantage.mean()
        elif kind != "pg":
            raise ValueError(kind)
        loss = -(advantage * p.log_softmax(-1).gather(1, a[:, None]).flatten()).mean()
    loss += 0.1 * F.kl_div(p.log_softmax(-1), p0, reduction="batchmean")
    c.update(model, loss, 0.016)


def play(
    kit,
    leader,
    anchor,
    seed,
    kind,
    cost,
    seat,
    weight=0.0,
    *,
    surrogate=False,
    oracle=False,
):
    # Each call is one fresh five-game deployment. No callbacks receive the simulator.
    model = copy.deepcopy(anchor) if kind else anchor
    player = c.fast_policy(model)
    controller = leader.controller()
    roles = (seat, 1 - seat)
    uniforms = np.random.default_rng(seed).random((N, 2))
    x = np.empty((N, c.DIM), np.float32)
    y = np.empty_like(x) if surrogate else None
    h = np.empty((W, model[0].in_features), np.float32)
    actions = np.empty((N, 2), np.int64)
    sparse = np.zeros(N, np.float32)
    rewards = sparse.copy()
    work = np.zeros((N, 2), np.float32)
    prev = torch.zeros(5)
    rows, windows, privileged = [], [], []
    for ep in range(E):
        env = c.OvercookedEnv.from_mdp(kit.mdp, horizon=H, info_level=0)
        for t in range(H):
            j = ep * H + t
            x[j] = kit.describe(env.state, seat)[0]
            if surrogate:
                y[j] = kit.describe(env.state, 1 - seat)[0]
            h[t % W] = (
                c.human_input(kit, env.state, 1 - seat)
                if kind
                else kit.describe(env.state, 1 - seat)[0]
            )
            if kind and j == 0:
                np.testing.assert_array_equal(
                    h[0], c.encode(kit.mdp, env.state)[1 - seat]
                )
            actions[j] = (
                c.sample(controller.logits(x[j]), uniforms[j, 0]),
                c.sample(player(h[t % W]), uniforms[j, 1]),
            )
            _, reward, done, info = env.step(
                tuple(c.Action.ALL_ACTIONS[actions[j, i]] for i in roles)
            )
            sparse[j] = reward
            rewards[j] = (
                reward + weight * sum(info["shaped_r_by_agent"]) if weight else reward
            )
            for k, i in enumerate(roles):
                work[j, k] = sum(
                    bool(env.game_stats[event][i]) and env.game_stats[event][i][-1] == t
                    for event in ("potting_onion", "potting_tomato", "dish_pickup")
                )
            if (t + 1) % W == 0:
                sl = slice(j - W + 1, j + 1)
                summary = summarize(work[sl], sparse[sl], actions[sl], prev, t // W)
                windows.append(summary)
                controller.observe(summary)
                if kind:
                    obs = torch.from_numpy(h)
                    if oracle:
                        with torch.no_grad():
                            z = model[:-1](obs)
                            privileged.append((z, model[-1](z)))
                    adapt(
                        model,
                        anchor,
                        kind,
                        cost,
                        obs,
                        torch.from_numpy(actions[sl, 1]),
                        torch.from_numpy(rewards[sl]),
                        torch.from_numpy(work[sl]),
                        torch.from_numpy(c.human_input(kit, env.state, 1 - seat)),
                        done,
                    )
        seg = slice(ep * H, (ep + 1) * H)
        score = float(sparse[seg].sum())
        assert (
            done
            and info["episode"]["ep_length"] == H
            and score == info["episode"]["ep_sparse_r"]
        )
        rows.append(
            dict(
                episode=ep + 1,
                reward=score,
                soups=sum(map(len, env.game_stats["soup_delivery"])),
                human_work=int(work[seg, 1].sum()),
                robot_work=int(work[seg, 0].sum()),
            )
        )
        prev = torch.stack(windows[-10:])[:, :5].mean(0)
    batch = Public(
        torch.from_numpy(x),
        torch.from_numpy(y) if surrogate else None,
        *map(torch.from_numpy, (actions, sparse, rewards, work)),
        torch.stack(windows),
    )
    return (
        rows,
        batch,
        tuple(torch.cat(v) for v in zip(*privileged)) if oracle else None,
    )
