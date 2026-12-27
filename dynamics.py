"""A stationary two-state HMM for repeated steady Poisson solves.

Every sample is an independent length-two trajectory. Transition labels are
available from the simulator for source validation only. The target estimators
receive sensor vectors, never target regimes, transitions or solutions.
"""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from kmm import kmm
from model import GAIN, K, M, Law, basis, draw, fit, gaussian_map, inputs, observe, references, sensors

OUT = Path(__file__).resolve().parent / "results"
LAW = Law()
SCALE = 100 / LAW.energy
P = .9
TARGETS = (.9, .5, .1)
LAYOUTS = (0., .025, .05, .1, .2)
FITS = 4
REPEATS = 12
N = 192
METHODS = ("plain", "current", "pair", "ratio", "transition", "known")


def norm2(x):
    """Squared Euclidean norm for each row."""
    return np.einsum("ij,ij->i", x, x)


def save_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


@dataclass
class Pairs:
    previous: np.ndarray
    current: np.ndarray
    solution: np.ndarray
    same: np.ndarray


def pairs(n, seed, sampling, rho):
    # Reversibility lets us draw the current source first. All target persistence
    # levels then share exactly the same current frames in a paired comparison.
    rng = np.random.default_rng(seed)
    state = rng.integers(2, size=n)
    same = rng.random(n) < rho
    previous_state = np.where(same, state, 1 - state)
    std = np.sqrt(LAW.variances)
    a = rng.standard_normal((n, K)) * std[state]
    prev = rng.standard_normal((n, K)) * std[previous_state]
    y = a @ sampling.T + LAW.sigma * rng.standard_normal((n, M))
    old = prev @ sampling.T + LAW.sigma * rng.standard_normal((n, M))
    return Pairs(old, y, a * GAIN, same)


def encode(model, y):
    x = np.linalg.solve(model.chol, y.T).T
    return x, (inputs("mix", x)[1] @ model.params[2]).ravel()


def predict(model, data, persistence=P):
    x, now = encode(model, data.current)
    _, old = encode(model, data.previous)
    prior = 1 - persistence + (2 * persistence - 1) * expit(old)
    weight = expit(now + logit(prior))
    first, second, _ = model.params
    pred = x @ second + weight[:, None] * (x @ (first - second))
    moment = np.tanh(old / 2) * np.tanh(now / 2)
    return pred, moment


def contrasts(data, sampling):
    previous = references(data.previous, sampling, LAW)[2]
    current = references(data.current, sampling, LAW)[2]
    return 2 * previous - 1, 2 * current - 1


def pair_density(product, rho):
    """Joint sensor density relative to the product of its marginals."""
    return 1 + (2 * rho - 1) * product


def conditional_errors(y, prediction, sampling, law):
    """Expected loss given the readings and each of the two regimes."""
    errors = []
    for variance in law.variances:
        covariance, weights = gaussian_map(sampling, variance, law.sigma)
        residual_energy = variance @ (GAIN ** 2) - np.sum(weights * (covariance @ weights))
        mean_error = norm2(prediction - y @ weights)
        errors.append((100 / law.energy) * (residual_energy + mean_error))
    return np.column_stack(errors)


def reference_batch(model, sampling, seed, ols):
    # Under rho=1/2 the observations have product law. Integrate the conditional
    # losses for every rho against the same sample, reducing Monte Carlo noise.
    ref = pairs(4096, seed, sampling, .5)
    pred, moment = predict(model, ref)
    old, now = contrasts(ref, sampling)
    errors = conditional_errors(ref.current, pred, sampling, LAW)
    single = model.predict(ref.current)
    fixed = dict(single=SCALE * norm2(single - ref.solution),
                 ols=SCALE * norm2(ref.current @ ols - ref.solution),
                 contrast=2 * np.where(ref.same, moment, -moment))

    def integrated(rho):
        # Joint weights for the current state and both observations.
        a = (2 * rho - 1) * old
        return .5 * ((1 + now) * (1 + a) * errors[:, 0]
                     + (1 - now) * (1 - a) * errors[:, 1])

    source = integrated(P)
    raw = SCALE * norm2(pred - ref.solution)
    cases = {}
    for rho in TARGETS:
        risk = integrated(rho)
        weighted = source * pair_density(old * now, rho) / pair_density(old * now, P)
        direct = raw * np.where(ref.same, 2 * rho, 2 * (1 - rho))
        cases[rho] = dict(**fixed, risk=risk, source=source, ratio_limit=weighted, direct=direct)
    return cases


def reference(model, sampling, seed, ols):
    batches = [reference_batch(model, sampling, seed + i, ols) for i in range(16)]
    results = {}
    for rho in TARGETS:
        arrays = {key: np.concatenate([batch[rho][key] for batch in batches])
                  for key in batches[0][rho]}
        risk = arrays["risk"]
        row = {key: values.mean() for key, values in arrays.items()}
        row["mc_se"] = risk.std(ddof=1) / np.sqrt(len(risk))
        row["check_se"] = (arrays["direct"] - risk).std(ddof=1) / np.sqrt(len(risk))
        results[rho] = row
    return results


def estimate(model, val, target):
    """Each estimator uses the same fixed solver and labeled source losses."""
    prediction, score = predict(model, val)
    _, new_score = predict(model, target)
    losses = SCALE * norm2(prediction - val.solution)
    result = dict(plain=losses.mean())
    for name in ("current", "pair"):
        x, z = val.current, target.current
        if name == "pair":
            x = np.column_stack((val.previous, x))
            z = np.column_stack((target.previous, z))
        w, ess, mmd, residual = kmm(x, z, cap=10.)
        result[name] = np.average(losses, weights=w)
        result[name + "_ess"] = ess
        result[name + "_mmd"] = mmd
        result[name + "_residual"] = residual
    # Match the target mean of one learned product feature by changing the
    # mixture of stay/switch strata. Pool if a stratum is empty.
    if val.same.all() or not val.same.any():
        mu1 = mu0 = score.mean()
        loss1 = loss0 = losses.mean()
    else:
        mu1, mu0 = score[val.same].mean(), score[~val.same].mean()
        loss1, loss0 = losses[val.same].mean(), losses[~val.same].mean()
    estimate_rho = P if mu1 == mu0 else np.clip((new_score.mean() - mu0) / (mu1 - mu0), 0, 1)
    result.update(rho_hat=estimate_rho, transition=estimate_rho * loss1 + (1 - estimate_rho) * loss0,
                  stay=loss1, switch=loss0, contrast_hat=mu1 - mu0)
    return result


def run_case(index):
    delta, trial = index
    seed = 300000 + 10000 * trial
    sampling = basis(sensors(delta))
    train = observe(draw(8192, seed, LAW), sampling)
    valid = observe(draw(2048, seed + 1, LAW), sampling)
    model = fit("mix", train[:2], valid[:2], seed + 2)
    ols = np.linalg.lstsq(train[0], train[1], rcond=None)[0]
    risks = reference(model, sampling, seed + 100, ols)
    records = []
    for repeat in range(REPEATS):
        val = pairs(N, seed + 10 + repeat * 2, sampling, P)
        pred, _ = predict(model, val)
        losses = SCALE * norm2(pred - val.solution)
        old, now = contrasts(val, sampling)
        product = old * now
        for rho in TARGETS:
            target = pairs(N, seed + 11 + repeat * 2, sampling, rho)
            row = estimate(model, val, target)
            weights = pair_density(product, rho) / pair_density(product, P)
            row["ratio"] = np.average(losses, weights=weights)
            row["known"] = rho * row["stay"] + (1 - rho) * row["switch"]
            records.append(dict(delta=delta, trial=trial, rho=rho, repeat=repeat,
                                risk=risks[rho]["risk"], **row))
    checks = [dict(delta=delta, trial=trial, rho=rho, epoch=model.epoch, **row)
              for rho, row in risks.items()]
    return checks, records


def aggregate(checks, records):
    for delta in LAYOUTS:
        for rho in TARGETS:
            models = [r for r in checks if r["delta"] == delta and r["rho"] == rho]
            runs = [r for r in records if r["delta"] == delta and r["rho"] == rho]
            summary = dict(delta=delta, rho=rho)
            for block, keys in [(models, ("risk", "source", "single", "ols", "ratio_limit", "contrast")),
                                (runs, (*METHODS, "rho_hat", "pair_ess", "current_ess", "pair_mmd"))]:
                for key in keys:
                    values = [r[key] for r in block]
                    summary[key] = np.mean(values)
                    summary[key + "_sd"] = np.std(values, ddof=1)
            for key in METHODS:
                errors = np.array([r[key] - r["risk"] for r in runs])
                summary[key + "_mae"] = np.abs(errors).mean()
                summary[key + "_bias"] = errors.mean()
            yield summary


def main():
    OUT.mkdir(exist_ok=True)
    records, checks = [], []
    jobs = [(delta, trial) for delta in LAYOUTS for trial in range(FITS)]
    with threadpool_limits(limits=1):
        for job in jobs:
            fit_checks, rows = run_case(job)
            records.extend(rows)
            checks.extend(fit_checks)
            print(f"delta={rows[0]['delta']}, trial={rows[0]['trial']}, risks:",
                  [round(float(r['risk']), 3) for r in fit_checks], flush=True)
    save_csv(OUT / "dynamics_models.csv", checks)
    save_csv(OUT / "dynamics_trials.csv", records)
    save_csv(OUT / "dynamics_summary.csv", list(aggregate(checks, records)))


if __name__ == "__main__":
    main()
