"""Aliased Poisson sources, Gaussian references and two learned spectral branches.

Rows index samples. All targets and predictions are the sine coefficients
of pi^2 u. Divide by pi^2 to obtain physical units.
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

M = 8
K = 2 * M + 1
MODES = np.arange(1, K + 1, dtype=float)
GAIN = MODES ** -2


@dataclass(frozen=True)
class Law:
    power: float = 2.0
    sigma: float = 0.02
    smooth_probability: float = 0.5

    @property
    def variances(self):
        v = MODES ** (-self.power)
        v /= v.sum()
        return np.stack((v, v[::-1]))

    @property
    def average(self):
        p = self.smooth_probability
        return np.array([p, 1 - p]) @ self.variances

    @property
    def energy(self):
        return self.average @ (GAIN ** 2)


def sensors(delta):
    i = np.arange(1, M + 1)
    return (i + delta * (-1.) ** i) / (M + 1)


def basis(x):
    return np.sin(np.pi * np.outer(x, MODES))


def draw(n, seed, law):
    """Reuse the latent variates across geometries by holding seed fixed."""
    rng = np.random.default_rng(seed)
    regime = (rng.random(n) >= law.smooth_probability).astype(int)
    a = rng.standard_normal((n, K)) * np.sqrt(law.variances[regime])
    noise = law.sigma * rng.standard_normal((n, M))
    return a, noise, regime


def observe(draws, sampling):
    a, noise, regime = draws
    return a @ sampling.T + noise, a * GAIN, regime


def gaussian_map(sampling, variance, sigma):
    cov = (sampling * variance) @ sampling.T + sigma ** 2 * np.eye(len(sampling))
    cross = sampling * (variance * GAIN)
    return cov, np.linalg.solve(cov, cross)


def references(y, sampling, law):
    """Return population linear and posterior mean estimates and P(smooth|y)."""
    _, weights = gaussian_map(sampling, law.average, law.sigma)
    linear = y @ weights
    p = law.smooth_probability
    if p == 0 or p == 1:
        return linear, linear.copy(), np.full(len(y), p)
    scores, means = [], []
    for v, prior in zip(law.variances, [p, 1 - p]):
        cov, weights = gaussian_map(sampling, v, law.sigma)
        chol = np.linalg.cholesky(cov)
        white = np.linalg.solve(chol, y.T)
        scores.append(np.log(prior) - np.log(np.diag(chol)).sum()
                      - 0.5 * (white ** 2).sum(axis=0))
        means.append(y @ weights)
    prob = expit(scores[0] - scores[1])
    bayes = means[1] + prob[:, None] * (means[0] - means[1])
    return linear, bayes, prob


def linear_risk(sampling, law):
    """Exact population NMSE of the best linear map."""
    cov, weights = gaussian_map(sampling, law.average, law.sigma)
    return 1 - np.sum(weights * (cov @ weights)) / law.energy


def quadratic(x):
    i, j = np.triu_indices(x.shape[1])
    return x[:, i] * x[:, j]


def initialize(kind, rng, width):
    if kind == "mix":
        # Break exchange symmetry between the experts at initialization.
        features = width * (width + 1) // 2
        return [rng.normal(0, 0.02, (width, K)), rng.normal(0, 0.02, (width, K)),
                rng.normal(0, 0.02, (features + 1, 1))]
    if kind != "mlp":
        raise ValueError(f"Unknown model: {kind}")
    params = []
    for din, dout in ((width, 16), (16, 16), (16, K)):
        limit = np.sqrt(6 / (din + dout))
        params.extend([rng.uniform(-limit, limit, (din, dout)), np.zeros(dout)])
    return params


def inputs(kind, x):
    if kind == "mix":
        return x, np.column_stack((np.ones(len(x)), quadratic(x)))
    return x, None


def forward(params, data):
    x, features = data
    if features is not None:
        first, second, q = params
        weight = expit(features @ q)
        diff = x @ (first - second)
        return x @ second + weight * diff, (weight, diff)
    w1, b1, w2, b2, w3, b3 = params
    h1 = np.tanh(x @ w1 + b1)
    h2 = np.tanh(h1 @ w2 + b2)
    return h2 @ w3 + b3, (h1, h2)


def gradients(params, data, target):
    """Backpropagate the mean squared Euclidean error in coefficient space."""
    x, features = data
    prediction, cache = forward(params, data)
    grad = (2 / len(x)) * (prediction - target)
    if features is not None:
        weight, diff = cache
        logit_grad = (grad * diff).sum(axis=1, keepdims=True) * weight * (1 - weight)
        return [x.T @ (grad * weight), x.T @ (grad * (1 - weight)),
                features.T @ logit_grad]
    h1, h2 = cache
    dh2 = (grad @ params[4].T) * (1 - h2 ** 2)
    dh1 = (dh2 @ params[2].T) * (1 - h1 ** 2)
    return [x.T @ dh1, dh1.sum(0), h1.T @ dh2, dh2.sum(0), h2.T @ grad, grad.sum(0)]


@dataclass
class Predictor:
    kind: str
    chol: np.ndarray
    params: list
    epoch: int

    def predict(self, y):
        x = np.linalg.solve(self.chol, y.T).T
        return forward(self.params, inputs(self.kind, x))[0]


def fit(kind, train, valid, seed, epochs=70, batch_size=256):
    """Fit on (sensor vector, solution) pairs only. Keep best validation epoch."""
    y, target = train
    yval, tval = valid
    chol = np.linalg.cholesky(y.T @ y / len(y))
    x = np.linalg.solve(chol, y.T).T
    values, features = inputs(kind, x)
    validation = inputs(kind, np.linalg.solve(chol, yval.T).T)
    params = initialize(kind, np.random.default_rng(seed), y.shape[1])
    rng = np.random.default_rng(seed + 1000)
    first = [np.zeros_like(w) for w in params]
    second = [np.zeros_like(w) for w in params]
    best_loss = np.inf
    step = 0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(y))
        lr = 0.01 if epoch <= 40 else 0.002 if epoch <= 60 else 0.0004
        for start in range(0, len(y), batch_size):
            idx = order[start:start + batch_size]
            data = values[idx], None if features is None else features[idx]
            grads = gradients(params, data, target[idx])
            step += 1
            for w, m, v, grad in zip(params, first, second, grads):
                m *= 0.9
                m += 0.1 * grad
                v *= 0.999
                v += 0.001 * grad ** 2
                w -= lr * (m / (1 - 0.9 ** step)) / (np.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
        loss = np.mean((forward(params, validation)[0] - tval) ** 2)
        if loss < best_loss:
            best_loss = loss
            best = Predictor(kind, chol, [w.copy() for w in params], epoch)
    return best
