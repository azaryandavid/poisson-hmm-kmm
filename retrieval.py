"""Compress a library of solved cases. Only the query source is unknown."""
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from experiment import BASE, OUT, SEEDS, norm2, save_csv
from model import M, K, basis, draw, fit, observe, references, sensors


def pcs(values):
    """The population mean is zero by symmetry. Use uncentred empirical PCA."""
    _, eigvecs = np.linalg.eigh(values.T @ values)
    return eigvecs[:, ::-1]


def search(bank, queries, solutions, count=16):
    distances, indices = cKDTree(bank).query(queries, k=count)
    nearest = solutions[indices[:, 0]]
    average = solutions[indices].mean(axis=1)
    return nearest, average, distances[:, 0]


def study(trial, delta):
    sampling = basis(sensors(delta))
    seed = 12000 + 10 * trial
    train, valid, library, queries = [
        observe(draw(n, seed + offset, BASE), sampling)
        for n, offset in [(8192, 0), (2048, 1), (8192, 6), (8192, 7)]
    ]
    operator = fit("mix", train[:2], valid[:2], seed + 2)
    ols = np.linalg.lstsq(train[0], train[1], rcond=None)[0]
    y_lib, b_lib, _ = library
    y, b, _ = queries
    prediction = operator.predict(y)
    _, conditional, _ = references(y, sampling, BASE)
    source_basis = pcs(train[0])
    solution_basis = pcs(train[1])
    # Each entry carries the library keys, query keys, and training-only PCA basis.
    methods = {
        "sensor": (y_lib, y, source_basis),
        "symmetric": (operator.predict(y_lib), prediction, solution_basis),
        "ols": (b_lib, y @ ols, solution_basis),
        "neural": (b_lib, prediction, solution_basis),
        "oracle": (b_lib, conditional, solution_basis),
    }
    rows = []
    for name, (bank, query, directions) in methods.items():
        ranks = [1, 2, 3, 4, 6, M] if name == "sensor" else [1, 2, 3, 4, 6, M, K]
        for rank in ranks:
            projection = directions[:, :rank]
            near, average, distances = search(bank @ projection, query @ projection, b_lib)
            reference = train[0] if name == "sensor" else train[1]
            row = dict(trial=trial, delta=delta, method=name, rank=rank,
                       variance=norm2(reference @ projection).sum() / norm2(reference).sum(),
                       nearest=norm2(near - b).mean() / BASE.energy,
                       mean16=norm2(average - b).mean() / BASE.energy,
                       nearest_excess=norm2(near - conditional).mean() / BASE.energy,
                       direct=norm2(prediction - b).mean() / BASE.energy,
                       bayes=norm2(conditional - b).mean() / BASE.energy)
            if name == "oracle" and rank == K:
                np.testing.assert_allclose(row["nearest_excess"], np.mean(distances ** 2) / BASE.energy)
            rows.append(row)
    optimum = rows[-1]["nearest_excess"]
    assert all(r["nearest_excess"] >= optimum - 1e-12 for r in rows)
    return rows


def main():
    records = []
    for delta in (0., .1):
        for trial in SEEDS:
            records.extend(study(trial, delta))
            print(f"Retrieval: delta={delta}, trial={trial}", flush=True)
    save_csv(OUT / "retrieval.csv", records)
    summaries = []
    for key in dict.fromkeys((r["delta"], r["method"], r["rank"]) for r in records):
        group = [r for r in records if (r["delta"], r["method"], r["rank"]) == key]
        row = dict(zip(("delta", "method", "rank"), key))
        for field in ("variance", "nearest", "mean16", "nearest_excess", "direct", "bayes"):
            scores = [r[field] for r in group]
            row[field] = np.mean(scores)
            row[field + "_sd"] = np.std(scores, ddof=1)
        summaries.append(row)
    save_csv(OUT / "retrieval_summary.csv", summaries)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
