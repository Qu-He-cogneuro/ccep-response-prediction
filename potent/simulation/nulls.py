"""Null constructors; parameters must be selected on training data only."""

import numpy as np
from scipy.linalg import expm


def permute_observed(y, seed=0, strata=None):
    """Preserve missingness exactly; optional externally fixed distance strata."""
    y = np.asarray(y, float)
    out = y.copy()
    rng = np.random.default_rng(seed)
    strata = np.zeros(y.shape, int) if strata is None else np.asarray(strata)
    if strata.shape != y.shape:
        raise ValueError("Strata misaligned")
    for group in np.unique(strata[np.isfinite(y)]):
        mask = np.isfinite(y) & (strata == group)
        out[mask] = rng.permutation(y[mask])
    return out


def smooth_null(distance, mask, scale, seed=0):
    """Separable spatially smooth Gaussian field, exact observation mask."""
    d = np.asarray(distance, float)
    k = np.exp(-d * d / (2 * scale * scale))
    ev, u = np.linalg.eigh((k + k.T) / 2)
    root = (u * np.sqrt(np.maximum(ev, 0))) @ u.T
    z = root @ np.random.default_rng(seed).normal(size=d.shape) @ root.T
    return np.where(mask, z, np.nan)


def matched_rank(shape, rank, mask, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(shape[0], rank))
    b = rng.normal(size=(rank, shape[1]))
    return np.where(mask, a @ b / np.sqrt(rank), np.nan)


def degree_preserving(sc, swaps=1000, seed=0):
    """Undirected binary degree-preserving rewiring; does not preserve strength."""
    a = np.asarray(sc) > 0
    if not np.array_equal(a, a.T) or np.diag(a).any():
        raise ValueError("Simple undirected graph required")
    a = a.copy()
    rng = np.random.default_rng(seed)
    done = 0
    # Rewire the complement when dense: preserves original degrees, improves acceptance.
    complement = np.count_nonzero(a) > a.size / 2
    if complement:
        a = ~a
        np.fill_diagonal(a, False)
    edges = np.argwhere(np.triu(a, 1))
    for _ in range(swaps * 100):
        if len(edges) < 2:
            break
        e1, e2 = rng.choice(len(edges), 2, replace=False)
        u, v = edges[e1]
        x, y = edges[e2]
        if rng.random() < 0.5:
            x, y = y, x
        if len({u, v, x, y}) < 4 or a[u, y] or a[x, v]:
            continue
        a[u, v] = a[v, u] = a[x, y] = a[y, x] = False
        a[u, y] = a[y, u] = a[x, v] = a[v, x] = True
        edges[e1] = [u, y]
        edges[e2] = [x, v]
        done += 1
        if done == swaps:
            break
    if done < swaps:
        raise ValueError(f"Only {done}/{swaps} feasible swaps; null mixing insufficient")
    if complement:
        a = ~a
        np.fill_diagonal(a, False)
    return a.astype(float)


def sc_propagation(sc, time=1.0):
    a = np.asarray(sc, float)
    return expm(-time * (np.diag(a.sum(1)) - a))


def fc_covariance(fc, rank):
    a = np.asarray(fc, float)
    ev, u = np.linalg.eigh((a + a.T) / 2)
    idx = np.argsort(ev)[-rank:]
    return (u[:, idx] * np.maximum(ev[idx], 0)) @ u[:, idx].T
