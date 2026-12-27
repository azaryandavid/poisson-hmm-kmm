"""Regularized kernel mean matching for validation weights."""

import numpy as np
from scipy.spatial.distance import cdist, pdist

CAP = 10.
PENALTY = .1


def project(v, cap=CAP):
    """Euclidean projection onto {0<=w<=CAP, mean(w)=1} by a scalar threshold."""
    lo, hi = v.min() - cap, v.max()
    level = v.mean() - 1
    for _ in range(60):
        w = np.clip(v - level, 0, cap)
        residual = w.sum() - len(v)
        if abs(residual) < 1e-10:
            return w
        if residual > 0:
            lo = level
        else:
            hi = level
        slope = np.count_nonzero((w > 0) & (w < cap))
        candidate = level + residual / slope if slope else lo
        level = candidate if lo < candidate < hi else (lo + hi) / 2
    raise ArithmeticError("Weight normalization failed")


def kmm(x, z, cap=CAP):
    """Regularized RBF kernel mean matching. Equal validation and target sizes."""
    n = len(x)
    assert len(z) == n
    joined = np.vstack((x, z))
    width = np.median(pdist(joined))
    if width <= 0:
        raise ValueError("Degenerate kernel bandwidth")
    gram = np.exp(-cdist(joined, joined, "sqeuclidean") / (2 * width ** 2))
    kernel = gram[:n, :n]
    rhs = gram[:n, n:].sum(axis=1)
    hessian = kernel + PENALTY * np.eye(n)
    upper = np.max(hessian.sum(axis=1))
    momentum = (np.sqrt(upper) - np.sqrt(PENALTY)) / (np.sqrt(upper) + np.sqrt(PENALTY))
    weights = np.ones(n)
    point = weights.copy()
    for iteration in range(1, 2001):
        grad = hessian @ point - rhs - PENALTY
        updated = project(point - grad / upper, cap)
        point = updated + momentum * (updated - weights)
        weights = updated
        if iteration % 25 == 0:
            grad = hessian @ weights - rhs - PENALTY
            residual = np.max(np.abs(weights - project(weights - grad, cap)))
            if residual < 1e-6:
                break
    else:
        raise ArithmeticError(f"KMM projected gradient residual {residual}")
    signed = np.r_[weights, -np.ones(n)] / n
    mmd = np.sqrt(max(0., signed @ gram @ signed))
    ess = weights.sum() ** 2 / (weights @ weights)
    return weights, ess, mmd, residual
