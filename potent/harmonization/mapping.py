"""Coarse-graining of response probabilities from explicit parcel assignments and counts."""

import numpy as np


def aggregate_probability(p, n, source_map, target_map):
    p = np.asarray(p, float)
    n = np.asarray(n, float)
    a = np.asarray(source_map)
    b = np.asarray(target_map)
    if p.shape != n.shape or p.shape != (len(a), len(b)):
        raise ValueError("Alignment mismatch")
    if (
        (a < 0).any()
        or (b < 0).any()
        or not np.issubdtype(a.dtype, np.integer)
        or not np.issubdtype(b.dtype, np.integer)
    ):
        raise ValueError("Explicit nonnegative integer mapping required")
    if np.any(n < 0):
        raise ValueError("Negative counts")
    # Missing probabilities with positive counts cannot be recovered from masked exports.
    if np.any((n > 0) & ~np.isfinite(p)):
        raise ValueError("Masked probabilities prevent exact coarse-graining")
    num = np.zeros((a.max() + 1, b.max() + 1))
    den = np.zeros_like(num)
    for i, j in np.ndindex(p.shape):
        if np.isfinite(p[i, j]) and np.isfinite(n[i, j]):
            num[a[i], b[j]] += p[i, j] * n[i, j]
            den[a[i], b[j]] += n[i, j]
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0), den
