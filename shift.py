"""Estimate deployment risk of a fixed neural Poisson solver from unlabeled sensors.

The two target populations share the sensor vectors exactly. Only the simulator
knows which conditional distribution of solutions applies at deployment.
"""
import numpy as np
from scipy.spatial.distance import cdist, pdist
from threadpoolctl import threadpool_limits

from experiment import OUT, norm2, save_csv
from model import GAIN, Law, basis, draw, fit, gaussian_map, inputs, observe, references, sensors

SOURCE = Law(smooth_probability=.8)
TARGET = Law(smooth_probability=.2)
LAYOUTS = (0., .025, .05, .1, .2, .4)
FITS = 4
REPEATS = 10
N = 256
SCALE = 100 / SOURCE.energy
CAP = 5.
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


def conditional_errors(y, prediction, sampling, law=SOURCE):
    """E[loss | y, regime] for each Gaussian component, as percent of law energy."""
    errors = []
    for variance in law.variances:
        cov, matrix = gaussian_map(sampling, variance, law.sigma)
        remaining = variance @ (GAIN ** 2) - np.sum(matrix * (cov @ matrix))
        errors.append((100 / law.energy) * (remaining + norm2(prediction - y @ matrix)))
    return np.column_stack(errors)


def risk_pair(y, prediction, sampling):
    """Conditional integration avoids adding noise from fresh target labels."""
    err = conditional_errors(y, prediction, sampling)
    ps = references(y, sampling, SOURCE)[2]
    pt = references(y, sampling, TARGET)[2]
    covariate = ps * err[:, 0] + (1 - ps) * err[:, 1]
    prior = pt * err[:, 0] + (1 - pt) * err[:, 1]
    return covariate, prior


def density_ratio(y, sampling):
    ps = references(y, sampling, SOURCE)[2]
    return .25 * ps + 4 * (1 - ps)


def score(model, y):
    x = np.linalg.solve(model.chol, y.T).T
    return inputs("mix", x)[1] @ model.params[2]


def evaluate_model(delta, trial):
    sampling = basis(sensors(delta))
    base = 90000 + 100 * trial
    train, valid = [observe(draw(n, base + i, SOURCE), sampling)
                    for i, n in enumerate((8192, 2048))]
    model = fit("mix", train[:2], valid[:2], base + 2)
    y, b, _ = observe(draw(65536, base + 3, TARGET), sampling)
    pred = model.predict(y)
    risk_a, risk_b = risk_pair(y, pred, sampling)
    direct = SCALE * norm2(pred - b)
    difference = risk_b - risk_a
    linear = y @ np.linalg.lstsq(train[0], train[1], rcond=None)[0]
    linear_a, linear_b = risk_pair(y, linear, sampling)
    summary = dict(delta=delta, trial=trial, epoch=model.epoch, risk_a=risk_a.mean(),
                   risk_b=risk_b.mean(), direct_b=direct.mean(), separation=difference.mean(),
                   se_separation=difference.std(ddof=1) / np.sqrt(len(y)),
                   se_direct_check=(direct - risk_b).std(ddof=1) / np.sqrt(len(y)),
                   ols_a=linear_a.mean(), ols_b=linear_b.mean())
    records = []
    for repeat in range(REPEATS):
        seed = base + 10 + repeat * 2
        x, target, _ = observe(draw(N, seed, SOURCE), sampling)
        z = observe(draw(N, seed + 1, TARGET), sampling)[0]
        losses = SCALE * norm2(model.predict(x) - target)
        ratio = density_ratio(x, sampling)
        row = dict(delta=delta, trial=trial, repeat=repeat,
                   risk_a=risk_a.mean(), risk_b=risk_b.mean(),
                   plain=losses.mean(), ratio=np.average(losses, weights=ratio))
        for name, xs, zs in [("raw", x, z), ("score", score(model, x), score(model, z))]:
            weights, ess, mmd, residual = kmm(xs, zs)
            row[name] = np.average(losses, weights=weights)
            row[name + "_ess"] = ess
            row[name + "_mmd"] = mmd
            row[name + "_residual"] = residual
        records.append(row)
    return summary, records


def aggregate(rows):
    for delta in LAYOUTS:
        group = [row for row in rows if row["delta"] == delta]
        result = dict(delta=delta)
        for key in ("risk_a", "risk_b", "plain", "raw", "score", "ratio",
                    "raw_ess", "score_ess", "raw_mmd", "score_mmd"):
            data = [row[key] for row in group]
            result[key] = np.mean(data)
            result[key + "_sd"] = np.std(data, ddof=1)
        for method in ("plain", "raw", "score", "ratio"):
            for world in ("a", "b"):
                diff = [abs(row[method] - row["risk_" + world]) for row in group]
                result[method + "_mae_" + world] = np.mean(diff)
        yield result


def main():
    OUT.mkdir(exist_ok=True)
    records, checks = [], []
    for delta in LAYOUTS:
        for trial in range(FITS):
            check, rows = evaluate_model(delta, trial)
            records.extend(rows)
            checks.append(check)
        print(f"delta={delta:.3f}: ", [round(float(np.mean([r[key] for r in records
              if r['delta'] == delta])), 3) for key in ("risk_a", "risk_b", "plain",
                                                        "raw", "score", "ratio")], flush=True)
    save_csv(OUT / "shift_models.csv", checks)
    save_csv(OUT / "shift_trials.csv", records)
    save_csv(OUT / "shift_summary.csv", list(aggregate(records)))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
