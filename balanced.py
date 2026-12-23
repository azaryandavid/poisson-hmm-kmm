"""Fixed-cost follow-up: sample 96 labeled source pairs from each transition stratum."""
import csv

import numpy as np
from threadpoolctl import threadpool_limits

from dynamics import (FITS, LAW, LAYOUTS, N, OUT, REPEATS, SCALE, TARGETS,
                      basis, draw, fit, norm2, observe, pairs, predict, save_csv, sensors)


def design(model, sampling, seed):
    # For 0 and 1 the stationary initial state is still uniform. This samples
    # exactly the two conditional laws needed for the stratified estimator.
    source = [pairs(N // 2, seed + c, sampling, c) for c in (0, 1)]
    moments, risks = [], []
    for group in source:
        predicted, feature = predict(model, group)
        moments.append(feature.mean())
        risks.append(SCALE * norm2(group.solution - predicted).mean())
    return moments, risks


def estimate_balanced(model, target, moments, losses):
    _, feature = predict(model, target)
    mu0, mu1 = moments
    rho_hat = .5 if mu0 == mu1 else np.clip((feature.mean() - mu0) / (mu1 - mu0), 0, 1)
    estimate = losses[0] + rho_hat * (losses[1] - losses[0])
    return rho_hat, estimate


def main():
    with (OUT / "dynamics_trials.csv").open(newline="") as handle:
        raw = list(csv.DictReader(handle))
    records = []
    for delta in LAYOUTS:
        sampling = basis(sensors(delta))
        for trial in range(FITS):
            seed = 300000 + 10000 * trial
            train = observe(draw(8192, seed, LAW), sampling)
            valid = observe(draw(2048, seed + 1, LAW), sampling)
            model = fit("mix", train[:2], valid[:2], seed + 2)
            for repeat in range(REPEATS):
                moments, risks = design(model, sampling, seed + 200 + 2 * repeat)
                for rho in TARGETS:
                    target = pairs(N, seed + 11 + 2 * repeat, sampling, rho)
                    rho_hat, estimate = estimate_balanced(model, target, moments, risks)
                    row = raw[len(records)]
                    assert (float(row["delta"]), int(row["trial"]), int(row["repeat"]),
                            float(row["rho"])) == (delta, trial, repeat, rho)
                    true_risk = float(row["risk"])
                    records.append(dict(delta=delta, trial=trial, repeat=repeat, rho=rho,
                                        risk=true_risk, rho_hat=rho_hat, estimate=estimate,
                                        error=abs(estimate - true_risk),
                                        original_error=abs(float(row["transition"]) - true_risk),
                                        known_error=abs(risks[0] + rho * (risks[1] - risks[0]) - true_risk)))
    assert len(records) == len(raw)
    save_csv(OUT / "balanced_trials.csv", records)
    summaries = []
    for delta in LAYOUTS:
        for rho in TARGETS:
            group = [r for r in records if r["delta"] == delta and r["rho"] == rho]
            row = dict(delta=delta, rho=rho)
            for key in ("risk", "rho_hat", "estimate", "error", "original_error", "known_error"):
                values = [r[key] for r in group]
                row[key] = np.mean(values)
                row[key + "_sd"] = np.std(values, ddof=1)
            summaries.append(row)
            print(delta, rho, *(round(float(row[k]), 3) for k in
                                 ("risk", "estimate", "error", "original_error", "known_error")))
    save_csv(OUT / "balanced_summary.csv", summaries)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
