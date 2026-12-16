"""Shared numerical, resource and provenance primitives for the controlled suite."""

from pathlib import Path
from functools import lru_cache
import hashlib, json, os, math
import numpy as np
from scipy.special import expit, softmax, logsumexp
from embodied_shared.v1.protocol import SEEDS, digest
from embodied_shared.v1.long import save, sha
from embodied_shared.data import features

ROOT = Path(os.environ.get("CONTROLLED_ROOT", "/root/autodl-tmp/workdir"))
BASE = Path("/root/autodl-tmp")
V = BASE / "v1"
REPO = V / "repos"
CACHE = V / "controlled"
ORDER = "02 04 06 07 10 05 08 03 09 01".split()
FOLDERS = {k: next(ROOT.glob(k + "_*")).name for k in ORDER}


def load(p):
    return json.loads(Path(p).read_text())


def readlines(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)


def keyed(key):
    return int(hashlib.sha256(str(key).encode()).hexdigest()[:12], 16)


def group(key):
    x = keyed(key) % 10
    return "train" if x < 6 else "dev" if x < 8 else "test"


def rng(seed, split):
    return np.random.default_rng(
        seed + {"train": 0, "dev": 100003, "test": 200003}[split]
    )


def normal(x):
    x = np.clip(np.asarray(x, float), 1e-10, None)
    return x / x.sum(-1, keepdims=True)


def entropy(p):
    p = normal(p)
    return -(p * np.log(p)).sum(-1)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p) - np.log1p(-p)


def binprob(p):
    return np.stack([1 - p, p], -1)


def rate(x):
    return float(np.mean(x))


def ridge(x, y, alpha=2.0):
    x = np.asarray(x, float)
    mu = x.mean(0)
    std = x.std(0) + 1e-5

    def trans(z):
        return np.column_stack([np.ones(len(z)), (z - mu) / std])

    z = trans(x)
    w = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ y)
    return lambda new: trans(new) @ w


def fit_binary(x, y):
    from scipy.optimize import minimize

    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mu = x.mean(0)
    std = x.std(0) + 1e-4

    def design(z):
        return np.column_stack([np.ones(len(z)), (np.asarray(z) - mu) / std])

    z = design(x)

    def fun(w):
        s = z @ w
        return np.logaddexp(0, s).sum() - y @ s + 0.5 * (w @ w), z.T @ (
            expit(s) - y
        ) + w

    result = minimize(fun, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B")
    if not np.isfinite(result.fun):
        raise ValueError("Failed calibration")
    return lambda new: expit(design(new) @ result.x)


def finite_quantile(a, alpha):
    a = np.sort(a)
    return a[min(len(a) - 1, max(0, int(np.ceil((len(a) + 1) * (1 - alpha))) - 1))]


def indices(g, n):
    return g.integers(n, size=n)


def record(container, case, method, **metrics):
    if method in container.setdefault(case, {}):
        raise ValueError("Duplicate result")
    row = {k: float(v) for k, v in metrics.items()}
    if not all(math.isfinite(v) for v in row.values()):
        raise ValueError((case, method, row))
    container[case][method] = row


def summary(rows, keys):
    return {
        m: {k: rate([rows[c][m][k] for c in keys]) for k in r}
        for m, r in rows[keys[0]].items()
    }


def result(rows, keys, n, signature, **extra):
    return dict(
        main=summary(rows, keys),
        conditions=rows,
        primary_conditions=keys,
        n=int(n),
        sample_digest=digest(signature),
        diagnostics=extra,
    )


def archive_npz(p, **obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez_compressed(f, **obj)
    temp.replace(p)


def npz(p):
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def check(condition, message):
    if not condition:
        raise ValueError(message)
