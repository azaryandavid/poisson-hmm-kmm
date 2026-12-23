"""Numerical checks and regenerable tables for the report."""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits

from dynamics import (FITS, LAYOUTS, OUT, P, REPEATS, TARGETS,
                      Pairs, aggregate, basis, contrasts, estimate, pair_density,
                      pairs, predict, sensors)
from model import GAIN, K, M, Predictor, forward, gradients, initialize, inputs
from shift import PENALTY, kmm


def read(name):
    with (OUT / (name + ".csv")).open(newline="") as f:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def check_math():
    rng = np.random.default_rng(864)
    y = rng.normal(size=(11, M))
    b = rng.normal(size=(11, K))
    grid = np.linspace(0, 1, 2001)
    u = basis(grid) @ (b * GAIN).T / np.pi ** 2
    np.testing.assert_allclose(u[[0, -1]], 0, atol=1e-14)
    np.testing.assert_allclose(np.trapezoid(u ** 2, grid, axis=0),
                               np.sum((b * GAIN) ** 2, axis=1) / (2 * np.pi ** 4), rtol=1e-12)
    sampling = basis(sensors(0.))
    np.testing.assert_allclose(sampling, -sampling[:, ::-1], atol=2e-14)
    data = pairs(80, 11, sampling, P)
    old, now = contrasts(data, sampling)
    assert np.max(abs(old)) < 1e-12 and np.max(abs(now)) < 1e-12
    for kind in ("mlp", "mix"):
        params = initialize(kind, rng, M)
        features = inputs(kind, y)
        grads = gradients(params, features, b)
        step = 1e-5
        for param, grad in zip(params, grads):
            direction = rng.normal(size=param.shape)
            direction /= np.linalg.norm(direction)
            original = param.copy()
            losses = []
            for sign in (-1, 1):
                param[:] = original + sign * step * direction
                losses.append(np.sum((forward(params, features)[0] - b) ** 2) / len(b))
            param[:] = original
            np.testing.assert_allclose((losses[1] - losses[0]) / (2 * step),
                                       np.sum(direction * grad), atol=2e-8)
    model = Predictor("mix", np.eye(M), params, 0)
    np.testing.assert_allclose(predict(model, data, .5)[0], model.predict(data.current), atol=1e-15)
    swapped = Predictor("mix", np.eye(M), [params[1], params[0], -params[2]], 0)
    for left, right in zip(predict(model, data), predict(swapped, data)):
        np.testing.assert_allclose(left, right, atol=1e-14)
    s = basis(sensors(.05))
    target = pairs(80, 13, s, .1)
    val = pairs(80, 8, s, P)
    clean = Pairs(target.previous, target.current, None, None)
    assert estimate(model, s, val, clean) == estimate(model, s, val, target)
    first, second = contrasts(target, s)
    for rho in TARGETS:
        brute = sum((rho if i == j else 1 - rho) * (1 + i * first) * (1 + j * second) / 2
                    for i in (-1, 1) for j in (-1, 1))
        np.testing.assert_allclose(brute, pair_density(first * second, rho), atol=1e-14)
    print("PASS  Boundary conditions, Parseval, aliasing, gradients, memory, hidden-state symmetry, target masking and density")


def check_kmm():
    rng = np.random.default_rng(43)
    n = 30
    for width in (M, 2 * M):
        x, z = rng.normal(size=(2, n, width))
        z += 1.
        weights, _, _, _ = kmm(x, z, cap=10.)
        scale = np.median(pdist(np.vstack((x, z))))
        gram = np.exp(-cdist(x, x, "sqeuclidean") / (2 * scale ** 2))
        rhs = np.exp(-cdist(x, z, "sqeuclidean") / (2 * scale ** 2)).sum(1)

        def objective(w):
            return w @ gram @ w - 2 * rhs @ w + PENALTY * np.sum((w - 1) ** 2)

        fit = minimize(objective, np.ones(n), bounds=[(0., 10.)] * n,
                       constraints={"type": "eq", "fun": lambda w: w.sum() - n},
                       method="SLSQP", options={"ftol": 1e-11, "maxiter": 500})
        assert fit.success
        np.testing.assert_allclose(objective(weights), fit.fun, atol=1e-7, rtol=0)
        np.testing.assert_allclose(weights.sum(), n, atol=1e-9, rtol=0)
    print("PASS  Independent constrained optimizer, two kernel dimensions")


def audit():
    models, trials, summary, stratified, balanced = map(
        read, ["dynamics_models", "dynamics_trials", "dynamics_summary", "balanced_trials", "balanced_summary"])
    assert len(models) == FITS * len(LAYOUTS) * len(TARGETS)
    assert len(trials) == len(stratified) == REPEATS * len(models)
    assert len(summary) == len(balanced) == len(LAYOUTS) * len(TARGETS)
    for calculated, reported in zip(aggregate(models, trials), summary):
        np.testing.assert_allclose(list(calculated.values()), list(reported.values()), atol=1e-12)
    for row in trials:
        assert max(row["current_residual"], row["pair_residual"]) < 1e-6
    for row, strat in zip(trials, stratified):
        assert all(row[k] == strat[k] for k in ("trial", "delta", "rho", "repeat", "risk"))
        np.testing.assert_allclose(strat["error"], abs(strat["estimate"] - row["risk"]))
    for row in balanced:
        runs = [r for r in stratified if (r["delta"], r["rho"]) == (row["delta"], row["rho"])]
        for field in ("risk", "estimate", "error", "rho_hat", "known_error"):
            np.testing.assert_allclose(row[field], np.mean([r[field] for r in runs]))
    for idx in range(0, len(models), 3):
        high, middle, low = models[idx:idx + 3]
        for field in ("risk", "ratio_limit"):
            np.testing.assert_allclose(middle[field], (high[field] + low[field]) / 2, atol=1e-12)
        if high["delta"] == 0:
            np.testing.assert_allclose(high["risk"], low["risk"], atol=1e-11)
    worst = max(abs(row["direct"] - row["risk"]) / row["check_se"] for row in models)
    assert worst < 5
    print(f"PASS  {len(models)} risk integrations, {len(trials)} paired comparisons, max direct-check discrepancy {worst:.2f} MC SE")
    return summary, balanced


def figures(summary, balanced):
    folder = Path(__file__).resolve().parent / "figures"
    lines = ["delta source single risk pair transition ratio_limit"]
    for row, strat in zip(summary, balanced):
        if row["rho"] == .1:
            lines.append(" ".join(str(v) for v in (row["delta"], row["source"], row["single"],
                         row["risk"], row["pair"], strat["estimate"], row["ratio_limit"])))
    (folder / "curves.dat").write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        check_math()
        check_kmm()
        figures(*audit())
