"""Candidate mixing from a separate set of paired selection episodes."""

import numpy as np


def _oas_scores(advantage, centered):
    """Apply the OAS precision matrix on the zero-sum contrast subspace."""
    n, k = centered.shape
    p = k - 1
    # The all-ones direction carries no information about relative performance.
    # An orthonormal basis makes the isotropic shrinkage target basis invariant.
    basis, _ = np.linalg.qr(np.eye(k)[:, :-1] - np.eye(k)[:, -1:])
    residuals = centered @ basis
    scale = np.max(np.abs(residuals))
    if scale <= 32 * np.finfo(float).eps:
        # No measurable variation across paired episodes. Use equal precision.
        return advantage
    residuals /= scale  # Global scale cancels in the final normalization.
    df = n - 1
    covariance = residuals.T @ residuals / df
    eig, vectors = np.linalg.eigh(covariance)
    target = eig.mean()
    spread = np.sum((eig - target) ** 2)
    # Chen et al. (2010) finite-dimensional OAS coefficient. Estimating
    # the mean from these same episodes leaves n - 1 degrees of freedom.
    numerator = (1 - 2 / p) * (eig @ eig) + eig.sum() ** 2
    denominator = (df + 1 - 2 / p) * spread
    rho = 1.0 if denominator <= numerator else numerator / denominator
    spectrum = (1 - rho) * eig + rho * target
    axes = basis @ vectors
    return axes @ ((axes.T @ advantage) / spectrum)


def weights(returns, method):
    """Return a convex mixture of K candidates from an (episodes, K) matrix.

    Each row evaluates every candidate on the same selection episode. Centering
    within rows removes common difficulty. SSOR applies inverse covariance to
    mean advantages, then normalizes the positive scores to forbid extrapolation.
    This is a reconstructed scoring rule, not a constrained optimizer.
    """
    if method not in ("Greedy-RSI", "Equal-Weight-RSI", "SSOR-RSI"):
        raise ValueError(f"Unknown selection method: {method!r}")
    if np.iscomplexobj(returns):
        raise ValueError("Selection returns must be real")
    values = np.asarray(returns, dtype=np.float64)
    if values.ndim != 2 or 0 in values.shape or not np.isfinite(values).all():
        raise ValueError("Expected a finite, nonempty (episodes, candidates) matrix")
    n, k = values.shape
    uniform = np.full(k, 1.0 / k)
    if method == "Equal-Weight-RSI" or k == 1:
        return uniform

    # Rescale by a power of two before differencing to avoid overflow.
    values = np.ldexp(values, -np.frexp(np.max(np.abs(values)))[1])
    contrasts = values - values[:, :1]
    # Normalize the contrast scale separately for near-common returns.
    contrasts = np.ldexp(contrasts, -np.frexp(np.max(np.abs(contrasts)))[1])
    means = contrasts.mean(axis=0)
    if method == "Greedy-RSI":
        # np.argmax breaks exact ties by the first branch index.
        return (np.arange(k) == np.argmax(means)).astype(float)

    if np.ptp(means) <= 16 * np.finfo(float).eps * np.max(np.abs(contrasts)):
        return uniform
    scores = means - means.mean()
    # With only one contrast, its precision is a single common multiplier.
    if n > 1 and k > 2:
        scores = _oas_scores(scores, contrasts - means)
    positive = np.maximum(scores, 0)
    return positive / positive.sum()
