"""Missing-data baselines. These are transductive unless paired with source covariates."""

import numpy as np
from scipy.optimize import minimize


def means(y):
    y = np.asarray(y, float)
    obs = np.isfinite(y)
    if not obs.any():
        raise ValueError("No training responses")
    global_mean = np.nanmean(y)
    return np.divide(
        np.nansum(y, axis=0), obs.sum(0), out=np.full(y.shape[1], global_mean), where=obs.sum(0) > 0
    )


def pca(y, rank):
    """Training-column mean imputation plus centered SVD; diagnostic baseline."""
    mu = means(y)
    x = np.where(np.isfinite(y), y, mu) - mu
    u, s, v = np.linalg.svd(x, full_matrices=False)
    return mu + (u[:, :rank] * s[:rank]) @ v[:rank]


def completion(y, rank, weights=None, reg=0.01, iterations=60, seed=20260914):
    """Weighted regularized alternating least squares on observed entries only."""
    y = np.asarray(y, float)
    obs = np.isfinite(y)
    if weights is not None:
        weights = np.asarray(weights, float)
        if weights.shape != y.shape or np.any(~np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("Invalid training weights")
        obs = obs & (weights > 0)
        y = np.where(obs, y, np.nan)
    mu = means(y)
    w = obs.astype(float) if weights is None else np.where(obs, weights, 0.0)
    if weights is not None and np.any(w > 0):
        w = w / np.mean(w[w > 0])
    x = np.where(obs, y - mu, 0)
    rng = np.random.default_rng(seed)
    u = rng.normal(0, 0.1, (y.shape[0], rank))
    v = rng.normal(0, 0.1, (y.shape[1], rank))
    eye = np.eye(rank) * reg
    for _ in range(iterations):
        for i in range(len(u)):
            u[i] = np.linalg.solve(v.T @ (w[i, :, None] * v) + eye, v.T @ (w[i] * x[i]))
        for j in range(len(v)):
            v[j] = np.linalg.solve(u.T @ (w[:, j, None] * u) + eye, u.T @ (w[:, j] * x[:, j]))
    return mu + u @ v.T


def ppca(y, rank, maxiter=120):
    """Gaussian PPCA observed-data maximum likelihood, isotropic noise.

    Missing coordinates are marginalized; posterior scores use only each row's
    observed values. Cold-start rows return the learned mean, not invented scores.
    """
    y = np.asarray(y, float)
    m = means(y)
    n, d = y.shape
    x = np.where(np.isfinite(y), y, m) - m
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    w = vt[:rank].T * (s[:rank] / np.sqrt(max(n, 1)))
    observed = [np.flatnonzero(np.isfinite(row)) for row in y]

    def objective(theta):
        mu = theta[:d]
        W = theta[d:-1].reshape(d, rank)
        var = np.exp(theta[-1])
        loss = 0.0
        gmu = np.zeros(d)
        gW = np.zeros_like(W)
        gv = 0.0
        for row, idx in zip(y, observed):
            if len(idx) == 0:
                continue
            cov = W[idx] @ W[idx].T + var * np.eye(len(idx))
            delta = row[idx] - mu[idx]
            sign, ld = np.linalg.slogdet(cov)
            if sign <= 0:
                return 1e30, np.zeros_like(theta)
            inv = np.linalg.inv(cov)
            alpha = inv @ delta
            loss += 0.5 * (ld + delta @ alpha + len(idx) * np.log(2 * np.pi))
            G = inv - np.outer(alpha, alpha)
            gmu[idx] -= alpha
            gW[idx] += G @ W[idx]
            gv += 0.5 * var * np.trace(G)
        return loss, np.r_[gmu, gW.ravel(), gv]

    initial = np.r_[m, w.ravel(), np.log(max(np.nanvar(y) * 0.1, 1e-5))]
    result = minimize(
        objective,
        initial,
        method="L-BFGS-B",
        jac=True,
        bounds=[(None, None)] * (len(initial) - 1) + [(-16, 5)],
        options={"maxiter": maxiter, "maxfun": 50000},
    )
    mu = result.x[:d]
    W = result.x[d:-1].reshape(d, rank)
    var = np.exp(result.x[-1])
    pred = np.tile(mu, (n, 1))
    for i, idx in enumerate(observed):
        if len(idx):
            pred[i] += W @ np.linalg.solve(
                W[idx].T @ W[idx] + var * np.eye(rank), W[idx].T @ (y[i, idx] - mu[idx])
            )
    return pred, {
        "converged": bool(result.success),
        "message": str(result.message),
        "noise_variance": float(var),
    }


def weighted_pca(y, rank, weights, **kwargs):
    """Heteroscedastic low-rank least squares, fixed training-column mean.

    Zero weights exclude observations. Reliability weights are not subject counts.
    """
    return completion(y, rank, weights=weights, **kwargs)
