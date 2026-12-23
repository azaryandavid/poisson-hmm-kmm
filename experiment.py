"""Run the paired study and export results. Run from any working directory."""
import csv
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from model import Law, basis, draw, fit, linear_risk, observe, references, sensors

OUT = Path(__file__).resolve().parent / "results"
DELTAS = (0., .025, .05, .1, .15, .2, .25, .3, .4)
SEEDS = range(6)
BASE = Law()
SHIFTS = {"flatter": Law(power=1.), "noisier": Law(sigma=.2)}
CONTROL = Law(smooth_probability=1.)


def norm2(x):
    return np.einsum("ij,ij->i", x, x)


def evaluate(trial, delta, sampling, scenario, law, test, models, ols):
    y, target, regime = test
    linear, bayes, prob = references(y, sampling, law)
    predictions = {"bayes": bayes, "linear": linear, "ols": y @ ols}
    predictions.update({name: model.predict(y) for name, model in models.items()})
    row = dict(trial=trial, delta=delta, scenario=scenario,
               exact_linear=linear_risk(sampling, law),
               classification=np.mean((prob < 0.5) != regime))
    for name, pred in predictions.items():
        errors = norm2(pred - target)
        row[name] = errors.mean() / law.energy
        row[name + "_excess"] = norm2(pred - bayes).mean() / law.energy
        for r, label in enumerate(["smooth", "rough"]):
            select = regime == r
            if np.any(select):
                row[name + "_" + label] = errors[select].sum() / norm2(target[select]).sum()
    for name, model in models.items():
        row[name + "_epoch"] = model.epoch
    return row


def run_trial(trial, delta, control=False):
    """Same coefficients and same noise across layouts within a trial."""
    sampling = basis(sensors(delta))
    law = CONTROL if control else BASE
    seed = 12000 + 10 * trial
    train = observe(draw(8192, seed, law), sampling)
    valid = observe(draw(2048, seed + 1, law), sampling)
    ols = np.linalg.lstsq(train[0], train[1], rcond=None)[0]
    models = {kind: fit(kind, train[:2], valid[:2], seed + 2)
              for kind in ("mlp", "mix")}
    cases = {"smooth_only": CONTROL} if control else {"matched": BASE, **SHIFTS}
    rows = []
    for index, (scenario, test_law) in enumerate(cases.items()):
        test = observe(draw(32768, seed + 3 + index, test_law), sampling)
        rows.append(evaluate(trial, delta, sampling, scenario, test_law, test, models, ols))
    return rows, models


def save_csv(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def summarize(rows):
    results = []
    for scenario in ("matched", *SHIFTS, "smooth_only"):
        for delta in DELTAS:
            block = [r for r in rows if r["scenario"] == scenario and r["delta"] == delta]
            if not block:
                continue
            result = dict(scenario=scenario, delta=delta, trials=len(block))
            for key in rows[0]:
                if key in ("trial", "delta", "scenario") or key not in block[0]:
                    continue
                values = np.array([r[key] for r in block])
                result[key] = values.mean()
                result[key + "_sd"] = values.std(ddof=1)
            for key in ("ols", "linear", "mlp", "bayes"):
                values = np.array([r[key] - r["mix"] for r in block])
                result[key + "_minus_mix"] = values.mean()
                result[key + "_minus_mix_sd"] = values.std(ddof=1)
            results.append(result)
    return results


def main():
    OUT.mkdir(exist_ok=True)
    records = []
    for delta in DELTAS:
        for trial in SEEDS:
            rows, models = run_trial(trial, delta)
            records.extend(rows)
            if trial == 0:
                net = models["mix"]
                np.savez(OUT / f"mix_{delta:.3f}.npz", chol=net.chol, epoch=net.epoch,
                         delta=delta, first=net.params[0], second=net.params[1], q=net.params[2])
        group = [r for r in records if r["scenario"] == "matched" and r["delta"] == delta]
        print(f"delta={delta:.3f}", {k: round(np.mean([r[k] for r in group]), 5)
                                   for k in ("exact_linear", "bayes", "mlp", "mix")}, flush=True)
    for trial in SEEDS:
        rows, _ = run_trial(trial, .1, control=True)
        records.extend(rows)
    save_csv(OUT / "trials.csv", records)
    save_csv(OUT / "summary.csv", summarize(records))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
