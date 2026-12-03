"""Unbiased corrected IID sampling and independent uniform block draws."""

import numpy as np


def importance(gradients, weights, metric, floor):
    scores = np.sqrt(
        np.maximum(np.einsum("ni,ij,nj->n", gradients, metric, gradients), 0)
    )
    unnormalized = weights * scores
    normalized = (
        unnormalized / unnormalized.sum() if unnormalized.sum() > 0 else weights
    )
    return (1 - floor) * normalized + floor * weights


def root_metric(metric):
    eig, vec = np.linalg.eigh(metric)
    return vec * np.sqrt(np.maximum(eig, 0))


def block_population(gradients, weights, total):
    population = np.zeros((total, gradients.shape[1]), dtype=gradients.dtype)
    population[: len(weights)] = total * weights[:, None] * gradients
    return population


def make_blocks(gradients, weights, batch, rng, metric=None):
    n = len(weights)
    total = ((n + batch - 1) // batch) * batch
    population = block_population(gradients, weights, total)
    if metric is None:
        return rng.permutation(total).reshape(-1, batch)
    transformed = (population - population.mean(axis=0)) @ root_metric(metric)
    order = np.lexsort((rng.random(total), -np.linalg.norm(transformed, axis=1)))
    blocks = np.empty((total // batch, batch), dtype=int)
    used = np.zeros(len(blocks), dtype=int)
    sums = np.zeros((len(blocks), transformed.shape[1]))
    for idx in order:
        target = sums + transformed[idx]
        val = np.einsum("ij,ij->i", target, target)
        val[used == batch] = np.inf
        slot = np.lexsort((np.arange(len(blocks)), used, val))[0]
        blocks[slot, used[slot]] = idx
        used[slot] += 1
        sums[slot] = target[slot]
    return blocks


def moments(estimates, probs, expected, metric, draws=1):
    mean = probs @ estimates
    centered = estimates - mean
    cov = (centered.T * probs) @ centered / draws
    return {
        "mean": mean.tolist(),
        "mean_l2_error": float(np.linalg.norm(mean - expected)),
        "covariance": cov.tolist(),
        "euclidean_variance": float(np.trace(cov)),
        "metric_variance": float(np.trace(metric @ cov)),
    }


def exact_checks():
    m = np.diag([100.0, 1.0])
    gs = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 3.0], [0.0, -3.0]])
    w = np.ones(4) / 4
    cases = []
    for name, q, expected in (
        ("uniform", w, 54.5),
        ("euclidean_IS", importance(gs, w, np.eye(2), 0), 103.0),
        ("metric_IS", importance(gs, w, m, 0), 42.25),
    ):
        out = moments(gs * (w / q)[:, None], q, w @ gs, m)
        np.testing.assert_allclose(out["metric_variance"], expected, atol=1e-12)
        assert out["mean_l2_error"] < 1e-12
        cases.append(
            {
                "method": name,
                "q": q.tolist(),
                "expected_metric_variance": expected,
                **out,
            }
        )
    opposing = []
    for n in (4, 8):
        grads = np.tile([[1.0, 3.0], [1.0, -3.0]], (n // 2, 1))
        w = np.ones(n) / n
        a, b = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        means = (grads[a.ravel()] + grads[b.ravel()]) / 2
        block_means = grads.reshape(-1, 2, 2).mean(axis=1)
        uniform = moments(means, np.ones(n * n) / (n * n), w @ grads, m)
        paired = moments(block_means, np.full(n // 2, 2 / n), w @ grads, m)
        for metric in (np.eye(2), m):
            np.testing.assert_allclose(importance(grads, w, metric, 0), w, atol=1e-12)
        assert uniform["metric_variance"] == 4.5 and paired["metric_variance"] == 0
        opposing.append(
            {
                "n": n,
                "iid_ordered_pairs_enumerated": n * n,
                "paired_blocks": np.arange(n).reshape(-1, 2).tolist(),
                "iid": uniform,
                "paired": paired,
            }
        )
    grads = np.array([[0.5, 1.0], [-0.3, 4.0], [1.5, -2.0], [2.0, 0.2], [0.3, -0.1]])
    a = np.array([0.15, 0.2, 0.25, 0.3, 0.1])
    blocks = make_blocks(grads, a, 3, np.random.default_rng(99), m)
    padded = np.vstack((6 * a[:, None] * grads, [0, 0]))
    third = moments(padded[blocks].mean(axis=1), np.array([0.5, 0.5]), a @ grads, m)
    assert third["mean_l2_error"] < 1e-12
    return {
        "scope": "exact artificial mechanisms",
        "single_draw": cases,
        "antithetic_two_draw": opposing,
        "nonuniform_and_nondivisible": {
            "a": a.tolist(),
            "blocks": blocks.tolist(),
            "zero_mass_padding_id": 5,
            **third,
        },
    }
