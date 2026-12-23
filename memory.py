"""Causal HMM versus a single frame on the same sequences of Poisson problems."""
import csv
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from model import K, M, Law, basis, gaussian_map, observe, references, sensors

LAW = Law()
SEED = 51023
STEPS, PATHS = 64, 4096
DELTAS = (0., .025, .05, .1)


def simulate(stay):
    """Time-major paths. Reuse the same random draws across sensor layouts."""
    rng = np.random.default_rng(SEED)
    switch = rng.random((STEPS, PATHS))
    change = switch >= stay
    change[0] = switch[0] >= LAW.smooth_probability
    state = np.cumsum(change, axis=0).ravel() % 2
    a = rng.standard_normal((state.size, K)) * np.sqrt(LAW.variances[state])
    noise = LAW.sigma * rng.standard_normal((state.size, M))
    return a, noise, state


def emissions(y, sampling):
    """Log likelihood ratio and conditional mean for each Gaussian component."""
    scores, means = [], []
    for v in LAW.variances:
        cov, matrix = gaussian_map(sampling, v, LAW.sigma)
        chol = np.linalg.cholesky(cov)
        white = np.linalg.solve(chol, y.T)
        scores.append(-np.log(np.diag(chol)).sum() - .5 * (white ** 2).sum(axis=0))
        means.append(y @ matrix)
    return (scores[0] - scores[1]).reshape(STEPS, PATHS), means


def filter_prob(llr, stay):
    """Posterior of state 0 given observations through time t, including t."""
    post = np.empty_like(llr)
    prior = LAW.smooth_probability
    for t, evidence in enumerate(llr):
        post[t] = expit(evidence + logit(prior))
        prior = (1 - stay) + (2 * stay - 1) * post[t]
    return post


def evaluate(draws, stay, delta):
    sampling = basis(sensors(delta))
    y, target, _ = observe(draws, sampling)
    llr, (smooth, rough) = emissions(y, sampling)
    diff = smooth - rough

    def estimate(prob):
        return rough + prob.reshape(-1, 1) * diff

    def losses(pred):
        # One sample for uncertainty estimation is a whole independent path.
        err = ((pred - target) ** 2).sum(axis=1)
        return err.reshape(STEPS, PATHS).mean(axis=0) / LAW.energy

    frame = expit(llr)
    pred = estimate(frame)
    np.testing.assert_allclose(pred[:64], references(y[:64], sampling, LAW)[1],
                               atol=1e-12, rtol=0.)
    frame_loss = losses(pred)
    for assumed in sorted({stay, .95}):
        post = filter_prob(llr, assumed)
        np.testing.assert_array_equal(post[0], frame[0])
        if assumed == .5:
            np.testing.assert_array_equal(post, frame)
        if delta == 0.:
            # Aliasing makes both likelihoods identical up to roundoff.
            np.testing.assert_allclose(post, .5, atol=1e-10, rtol=0.)
            np.testing.assert_allclose(estimate(post), pred, atol=1e-10, rtol=0.)
        filtered_loss = losses(estimate(post))
        gain = frame_loss - filtered_loss
        yield dict(delta=delta, true_stay=stay, assumed_stay=assumed,
                   seed=SEED, paths=PATHS, steps=STEPS,
                   frame_nmse=frame_loss.mean(), filter_nmse=filtered_loss.mean(),
                   gain=gain.mean(), gain_se=gain.std(ddof=1) / np.sqrt(PATHS),
                   max_prob_change=np.abs(post - frame).max())


def main():
    rows = []
    for stay in (.5, .95):
        draws = simulate(stay)
        for delta in DELTAS:
            rows.extend(evaluate(draws, stay, delta))
    path = Path(__file__).resolve().parent / "results" / "memory.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
