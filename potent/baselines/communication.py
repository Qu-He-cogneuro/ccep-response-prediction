"""Conventional communication features; conventions explicit, not claimed BCT parity."""

import numpy as np
from scipy.linalg import expm
from scipy.sparse.csgraph import shortest_path, connected_components


def features(sc, distance, fc=None, length_transform="inverse"):
    w = np.asarray(sc, float).copy()
    d = np.asarray(distance, float)
    if w.ndim != 2 or w.shape[0] != w.shape[1] or d.shape != w.shape:
        raise ValueError("Aligned square matrices required")
    if not np.isfinite(w).all() or np.any(w < 0) or not np.allclose(w, w.T):
        raise ValueError("SC must be finite nonnegative symmetric")
    np.fill_diagonal(w, 0)
    n = len(w)
    strength = w.sum(1)
    if connected_components(w, directed=False, return_labels=False) != 1:
        raise ValueError("Disconnected SC: define component policy before analysis")
    if length_transform == "inverse":
        length = np.divide(1, w, out=np.full_like(w, np.inf), where=w > 0)
    elif length_transform == "negative_log":
        length = np.where(w > 0, -np.log(np.maximum(w / w.max(), 1e-15)) + 1e-8, np.inf)
    else:
        raise ValueError("Unknown length transform")
    np.fill_diagonal(length, 0)
    sp, pred = shortest_path(length, directed=False, return_predecessors=True)
    transition = w / strength[:, None]
    si = np.full_like(w, np.nan)
    nav = np.zeros_like(w)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            path = [j]
            while path[-1] != i:
                k = pred[i, path[-1]]
                if k < 0:
                    break
                path.append(k)
            path = path[::-1]
            si[i, j] = -sum(np.log2(transition[a, b]) for a, b in zip(path[:-1], path[1:]))
            visited = {i}
            cur = i
            cost = 0
            while cur != j:
                neighbors = np.flatnonzero(w[cur] > 0)
                nxt = neighbors[np.argmin(d[neighbors, j])]
                if nxt in visited:
                    cost = np.inf
                    break
                cost += length[cur, nxt]
                visited.add(nxt)
                cur = nxt
            nav[i, j] = 1 / cost
    normalized = w / np.sqrt(strength[:, None] * strength[None, :])
    comm = expm(normalized)
    stationary = strength / strength.sum()
    z = np.linalg.inv(np.eye(n) - transition + np.tile(stationary, (n, 1)))
    mfpt = (np.diag(z)[None, :] - z) / stationary[None, :]
    result = {
        "SC": w,
        "distance": d,
        "SPE": np.divide(1, sp, out=np.zeros_like(sp), where=sp > 0),
        "NE": nav,
        "SI": si,
        "CMY": comm,
        "DE": np.divide(1, mfpt, out=np.zeros_like(mfpt), where=mfpt > 0),
    }
    if fc is not None:
        if np.shape(fc) != w.shape:
            raise ValueError("FC shape mismatch")
        result["FC"] = np.asarray(fc)
    return result
