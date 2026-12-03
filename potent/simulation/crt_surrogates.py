"""Spatial samplers of training residuals, and their calibration diagnostics.

The samplers replace the residual field of the training sources. They serve as negative
controls; they are not an exact conditional randomization test for aggregate responses.
"""

import numpy as np
from scipy.optimize import least_squares
from potent.validation.crt import correlation_distance

BINS = np.array([0, 10, 20, 30, 40, 60, 80, 100, 130, 200])


def variance(a):
    m = np.isfinite(a)
    mu = np.divide(np.nansum(a, axis=0), m.sum(0), out=np.zeros(a.shape[1]), where=m.sum(0) > 0)
    return np.divide(
        np.nansum((a - mu) ** 2, axis=0),
        m.sum(0),
        out=np.full(a.shape[1], np.nan),
        where=m.sum(0) > 1,
    )


def variogram(a, d):
    """Exact pooled semivariance across observed shared receivers; directed rows."""
    m = np.isfinite(a).astype(float)
    v = np.nan_to_num(a)
    sq = v * v
    num = sq @ m.T + m @ sq.T - 2 * v @ v.T
    den = m @ m.T
    ids = np.triu_indices(len(a), 1)
    dist = d[ids]
    num = num[ids]
    den = den[ids]
    return np.array(
        [
            (
                num[(dist >= lo) & (dist < hi)].sum() / (2 * den[(dist >= lo) & (dist < hi)].sum())
                if den[(dist >= lo) & (dist < hi)].sum() > 0
                else np.nan
            )
            for lo, hi in zip(BINS[:-1], BINS[1:])
        ]
    )


def bin_labels(v, mask):
    finite = v[mask & np.isfinite(v)]
    knots = np.unique(np.quantile(finite, [0.2, 0.4, 0.6, 0.8])) if len(finite) else []
    return np.searchsorted(knots, np.nan_to_num(v))


def grouped_variance(r, g):
    return np.array(
        [
            np.nanvar(r[g == k]) if np.isfinite(r[g == k]).sum() > 10 else np.nan
            for k in range(int(g.max()) + 1)
        ]
    )


def diagnostics(r, d, groups):
    ans = {
        "source_variogram": variogram(r, d),
        "receiver_variogram": variogram(r.T, d),
        "source_variance": variance(r.T),
        "receiver_variance": variance(r),
    }
    for key, g in groups.items():
        ans[key] = grouped_variance(r, g)
    return ans


def covariance_root(d, v):
    mid = (BINS[:-1] + BINS[1:]) / 2
    valid = np.isfinite(v)
    mid = mid[valid]
    v = v[valid]

    def fun(p):
        return p[0] + p[1] * (1 - np.exp(-(mid**2) / (2 * p[2] ** 2))) - v

    scale = max(np.nanmax(v), 1e-8)
    fit = least_squares(
        fun, [scale * 0.3, scale * 0.7, 30], bounds=([0, 0, 3], [scale * 3, scale * 3, 200])
    )
    nug, sill, length = fit.x
    k = sill * np.exp(-d * d / (2 * length**2)) + np.eye(len(d)) * max(nug, scale * 0.001)
    eig, u = np.linalg.eigh(k)
    root = (u * np.sqrt(np.maximum(eig, 0))) @ u.T
    return root, dict(
        nugget=float(nug),
        sill=float(sill),
        length_mm=float(length),
        fit_cost=float(fit.cost),
        success=bool(fit.success),
    )


class SpatialSurrogate:
    """Separable sampler: Gaussian source and receiver covariances fitted to the directed
    variograms, followed by iterative rescaling of row, column and stratum variances."""

    def __init__(self, res, train, d, counts, impl):
        self.train = np.asarray(train)
        self.mask = np.isfinite(res)
        self.d = d
        # Full atlas receiver domain, zero support for excluded sources.
        self.r = np.where(self.mask, res, np.nan)
        m = self.mask
        self.mean = np.divide(
            np.nansum(res, 0), m.sum(0), out=np.zeros(res.shape[1]), where=m.sum(0) > 0
        )
        centered = res - self.mean
        self.groups = {
            "distance_variance": bin_labels(d, m),
            "pair_count_variance": bin_labels(np.log1p(counts), m),
            "implant_count_variance": bin_labels(np.log1p(impl), m),
            "source_coverage_variance": np.broadcast_to(
                bin_labels(m.sum(1), m.any(1))[:, None], m.shape
            ),
            "receiver_coverage_variance": np.broadcast_to(
                bin_labels(m.sum(0), m.any(0))[None, :], m.shape
            ),
        }
        self.empirical = diagnostics(res, d, self.groups)
        self.rs, self.source_fit = covariance_root(d, variogram(centered, d))
        self.rt, self.receiver_fit = covariance_root(d, variogram(centered.T, d))
        self.row_var = np.nan_to_num(variance(centered.T))
        self.col_var = np.nan_to_num(variance(centered))
        self.targets = {key: grouped_variance(centered, g) for key, g in self.groups.items()}
        self.centered = centered

    def draw(self, rng):
        a = self.rs @ rng.normal(size=self.r.shape) @ self.rt.T
        a = np.where(self.mask, a, np.nan)
        # Iterative marginal variance calibration; all targets fitted from training.
        for _ in range(3):
            a *= np.sqrt(
                np.clip(self.row_var / np.maximum(np.nan_to_num(variance(a.T)), 1e-12), 0.05, 20)
            )[:, None]
            a *= np.sqrt(
                np.clip(self.col_var / np.maximum(np.nan_to_num(variance(a)), 1e-12), 0.05, 20)
            )[None, :]
            for key, g in self.groups.items():
                cur = grouped_variance(a, g)
                ratio = np.sqrt(
                    np.clip(
                        np.nan_to_num(self.targets[key] / np.maximum(cur, 1e-12), nan=1), 0.1, 10
                    )
                )
                a *= ratio[g]
        return np.where(self.mask, a + self.mean, np.nan)

    def control(self, rng, kind, kd, rank=None):
        if kind == "N1":
            return self.draw(rng)
        if kind == "N6":
            a = self.draw(rng)
            filled = np.nan_to_num(a - self.mean)
            _, sv, _ = np.linalg.svd(np.nan_to_num(self.centered[self.train]), full_matrices=False)
            rank = int(np.searchsorted(np.cumsum(sv * sv) / max(np.sum(sv * sv), 1e-12), 0.9) + 1)
            u, s, v = np.linalg.svd(filled, full_matrices=False)
            a = (u[:, :rank] * s[:rank]) @ v[:rank] + self.mean
            return np.where(self.mask, a, np.nan)
        ids = self.train
        donor = ids.copy()
        if kind == "N2":
            # Spatial strata: source distance from training centroid surrogate anchor,
            # represented by mean training-source distance (external-only).
            g = bin_labels(kd["geo"][np.ix_(ids, ids)].mean(1), np.ones(len(ids), bool))
            for k in np.unique(g):
                sel = np.where(g == k)[0]
                donor[sel] = rng.permutation(ids[sel])
        else:
            if kind in ["N3", "N4"]:
                dd = kd["SC" if kind == "N3" else "FC"][np.ix_(ids, ids)].copy()
            else:
                coverage = self.mask.sum(1)[ids]
                dd = np.abs(coverage[:, None] - coverage[None, :]).astype(float)
            np.fill_diagonal(dd, np.inf)
            for j in range(len(ids)):
                donor[j] = ids[
                    rng.choice(
                        np.argsort(dd[j], kind="stable")[: max(2, int(np.ceil(0.1 * len(ids))))]
                    )
                ]
        a = np.full_like(self.r, np.nan)
        a[ids] = np.where(np.isfinite(self.r[donor]), self.r[donor], self.mean)
        return np.where(self.mask, a, np.nan)


def calibration(empirical, replicates):
    result = {}
    for key, observed in empirical.items():
        values = np.array([d[key] for d in replicates])
        lo, hi = np.nanquantile(values, [0.025, 0.975], axis=0)
        valid = np.isfinite(observed) & np.isfinite(lo) & np.isfinite(hi)
        inside = (observed >= lo) & (observed <= hi) & valid
        fraction = float(inside.sum() / max(valid.sum(), 1))
        result[key] = dict(
            observed=observed.tolist(),
            lower=lo.tolist(),
            upper=hi.tolist(),
            fraction_inside=fraction,
            passed=bool(valid.sum() >= 3 and fraction >= 0.9),
        )
    return result


class MaskAwareSpatialSurrogate(SpatialSurrogate):
    """Mixture of Gaussian kernels (7 length scales) plus a nugget, fitted to the directed
    variograms with the observation mask and the marginal scales taken into account."""

    def __init__(self, res, train, d, counts, impl):
        super().__init__(res, train, d, counts, impl)
        from scipy.optimize import minimize

        m = self.mask.astype(float)
        target = np.nan_to_num(self.centered) ** 2
        v = np.where(self.mask, np.nanmean(self.centered**2), 0.0)
        # Multiplicative moment fitting, not matrix-entry response reconstruction.
        for _ in range(30):
            v *= np.divide(target.sum(1), v.sum(1), out=np.ones(len(v)), where=v.sum(1) > 0)[
                :, None
            ]
            v *= np.divide(target.sum(0), v.sum(0), out=np.ones(len(v)), where=v.sum(0) > 0)[
                None, :
            ]
            for g in self.groups.values():
                for k in np.unique(g):
                    sel = (g == k) & self.mask
                    den = v[sel].sum()
                    if den > 0:
                        v[sel] *= target[sel].sum() / den
        self.scale = np.sqrt(v)
        scales = [5, 10, 20, 40, 80, 160, 320]
        kernels = [np.exp(-d * d / (2 * l * l)) for l in scales]
        fits = []
        roots = []
        for axis in [0, 1]:
            mm = m if axis == 0 else m.T
            vv = v if axis == 0 else v.T
            ss = self.scale if axis == 0 else self.scale.T
            den = mm @ mm.T
            aa = (vv @ mm.T + mm @ vv.T) / 2
            bb = ss @ ss.T
            if axis == 1:
                aa += den * (self.mean[:, None] - self.mean[None, :]) ** 2 / 2
            ids = np.triu_indices(len(d), 1)
            dist = d[ids]
            den = den[ids]
            aa = aa[ids]
            bb = bb[ids]
            base = []
            design = []
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                sel = (dist >= lo) & (dist < hi)
                total = den[sel].sum()
                base.append(aa[sel].sum() / total if total > 0 else np.nan)
                design.append(
                    [
                        np.sum(bb[sel] * k[ids][sel]) / total if total > 0 else np.nan
                        for k in kernels
                    ]
                )
            base = np.array(base)
            design = np.array(design)
            observed = self.empirical["source_variogram" if axis == 0 else "receiver_variogram"]
            valid = np.isfinite(base) & np.isfinite(observed)
            norm = max(np.mean(observed[valid]), 1e-9)
            opt = minimize(
                lambda w: np.sum(((base[valid] - design[valid] @ w - observed[valid]) / norm) ** 2),
                np.ones(len(scales)) * 0.05,
                bounds=[(0, 1)] * len(scales),
                constraints=[{"type": "ineq", "fun": lambda w: 1 - w.sum()}],
                method="SLSQP",
                options={"maxiter": 500, "ftol": 1e-12},
            )
            weights = np.maximum(opt.x, 0)
            weights /= max(weights.sum(), 1)
            k = sum(w * kk for w, kk in zip(weights, kernels)) + (1 - weights.sum()) * np.eye(
                len(d)
            )
            ev, u = np.linalg.eigh(k)
            roots.append((u * np.sqrt(np.maximum(ev, 0))) @ u.T)
            fits.append(
                dict(
                    scales_mm=scales,
                    weights=weights.tolist(),
                    nugget=float(1 - weights.sum()),
                    success=bool(opt.success),
                    cost=float(opt.fun),
                )
            )
        self.rs, self.rt = roots
        self.source_fit, self.receiver_fit = fits

    def draw(self, rng):
        a = self.scale * (self.rs @ rng.normal(size=self.r.shape) @ self.rt.T) + self.mean
        return np.where(self.mask, a, np.nan)


class FlexibleSpatialSurrogate(SpatialSurrogate):
    """As MaskAwareSpatialSurrogate, with Gaussian, exponential and wave kernels at 11 length
    scales each."""

    def __init__(self, res, train, d, counts, impl):
        super().__init__(res, train, d, counts, impl)
        from scipy.optimize import minimize

        m = self.mask.astype(float)
        target = np.nan_to_num(self.centered) ** 2
        v = np.where(self.mask, np.nanmean(self.centered**2), 0.0)
        # Multiplicative moment fitting, not matrix-entry response reconstruction.
        for _ in range(30):
            v *= np.divide(target.sum(1), v.sum(1), out=np.ones(len(v)), where=v.sum(1) > 0)[
                :, None
            ]
            v *= np.divide(target.sum(0), v.sum(0), out=np.ones(len(v)), where=v.sum(0) > 0)[
                None, :
            ]
            for g in self.groups.values():
                for k in np.unique(g):
                    sel = (g == k) & self.mask
                    den = v[sel].sum()
                    if den > 0:
                        v[sel] *= target[sel].sum() / den
        self.scale = np.sqrt(v)
        lengths = [3, 5, 8, 12, 20, 30, 50, 80, 130, 220, 400]
        kernels = (
            [np.exp(-d * d / (2 * l * l)) for l in lengths]
            + [np.exp(-d / l) for l in lengths]
            + [np.sinc(d / (np.pi * l)) for l in lengths]
        )
        scales = [
            f"{family}:{l}"
            for family in ["Gaussian", "exponential", "spherical_wave"]
            for l in lengths
        ]
        fits = []
        roots = []
        for axis in [0, 1]:
            mm = m if axis == 0 else m.T
            vv = v if axis == 0 else v.T
            ss = self.scale if axis == 0 else self.scale.T
            den = mm @ mm.T
            aa = (vv @ mm.T + mm @ vv.T) / 2
            bb = ss @ ss.T
            if axis == 1:
                aa += den * (self.mean[:, None] - self.mean[None, :]) ** 2 / 2
            ids = np.triu_indices(len(d), 1)
            dist = d[ids]
            den = den[ids]
            aa = aa[ids]
            bb = bb[ids]
            base = []
            design = []
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                sel = (dist >= lo) & (dist < hi)
                total = den[sel].sum()
                base.append(aa[sel].sum() / total if total > 0 else np.nan)
                design.append(
                    [
                        np.sum(bb[sel] * k[ids][sel]) / total if total > 0 else np.nan
                        for k in kernels
                    ]
                )
            base = np.array(base)
            design = np.array(design)
            observed = self.empirical["source_variogram" if axis == 0 else "receiver_variogram"]
            valid = np.isfinite(base) & np.isfinite(observed)
            norm = max(np.mean(observed[valid]), 1e-9)
            opt = minimize(
                lambda w: np.sum(((base[valid] - design[valid] @ w - observed[valid]) / norm) ** 2),
                np.ones(len(scales)) * 0.05,
                bounds=[(0, 1)] * len(scales),
                constraints=[{"type": "ineq", "fun": lambda w: 1 - w.sum()}],
                method="SLSQP",
                options={"maxiter": 500, "ftol": 1e-12},
            )
            weights = np.maximum(opt.x, 0)
            weights /= max(weights.sum(), 1)
            k = sum(w * kk for w, kk in zip(weights, kernels)) + (1 - weights.sum()) * np.eye(
                len(d)
            )
            ev, u = np.linalg.eigh(k)
            roots.append((u * np.sqrt(np.maximum(ev, 0))) @ u.T)
            fits.append(
                dict(
                    scales_mm=scales,
                    weights=weights.tolist(),
                    nugget=float(1 - weights.sum()),
                    success=bool(opt.success),
                    cost=float(opt.fun),
                )
            )
        self.rs, self.rt = roots
        self.source_fit, self.receiver_fit = fits

    def draw(self, rng):
        a = self.scale * (self.rs @ rng.normal(size=self.r.shape) @ self.rt.T) + self.mean
        return np.where(self.mask, a, np.nan)


class ConditionalSpatialSurrogate(SpatialSurrogate):
    """As FlexibleSpatialSurrogate, after removing an additive mean (receiver and stratum
    effects), and optionally with mirror-symmetric (bilateral) kernels."""

    def __init__(self, res, train, d, counts, impl, coordinates=None):
        super().__init__(res, train, d, counts, impl)
        from scipy.optimize import minimize

        # Additive nuisance mean: receiver plus spatial/count/coverage strata.
        self.location = np.broadcast_to(self.mean, self.r.shape).copy()
        for _ in range(20):
            for g in self.groups.values():
                err = np.where(self.mask, self.r - self.location, np.nan)
                for k in np.unique(g):
                    sel = (g == k) & self.mask
                    if sel.any():
                        self.location[g == k] += np.nanmean(err[sel])
            err = np.where(self.mask, self.r - self.location, np.nan)
            self.location += np.divide(
                np.nansum(err, 0),
                self.mask.sum(0),
                out=np.zeros(len(d)),
                where=self.mask.sum(0) > 0,
            )
        self.centered = self.r - self.location
        m = self.mask.astype(float)
        target = np.nan_to_num(self.centered) ** 2
        v = np.where(self.mask, np.nanmean(self.centered**2), 0.0)
        # Multiplicative moment fitting, not matrix-entry response reconstruction.
        for _ in range(30):
            v *= np.divide(target.sum(1), v.sum(1), out=np.ones(len(v)), where=v.sum(1) > 0)[
                :, None
            ]
            v *= np.divide(target.sum(0), v.sum(0), out=np.ones(len(v)), where=v.sum(0) > 0)[
                None, :
            ]
            for g in self.groups.values():
                for k in np.unique(g):
                    sel = (g == k) & self.mask
                    den = v[sel].sum()
                    if den > 0:
                        v[sel] *= target[sel].sum() / den
        self.scale = np.sqrt(v)
        lengths = [3, 5, 8, 12, 20, 30, 50, 80, 130, 220, 400]
        kernels = (
            [np.exp(-d * d / (2 * l * l)) for l in lengths]
            + [np.exp(-d / l) for l in lengths]
            + [np.sinc(d / (np.pi * l)) for l in lengths]
        )
        scales = [
            f"{family}:{l}"
            for family in ["Gaussian", "exponential", "spherical_wave"]
            for l in lengths
        ]
        if coordinates is not None:
            reflected = np.array(coordinates, copy=True)
            reflected[:, 0] *= -1
            mirror = np.linalg.norm(
                np.asarray(coordinates)[:, None, :] - reflected[None, :, :], axis=-1
            )
            for length in lengths:
                direct = np.exp(-d * d / (2 * length * length))
                cross = np.exp(-mirror * mirror / (2 * length * length))
                for sign in [1, -1]:
                    kk = (direct + sign * cross) / 2
                    sd = np.sqrt(np.maximum(np.diag(kk), 1e-12))
                    kernels.append(kk / sd[:, None] / sd[None, :])
                    scales.append(f"bilateral_{sign}:{length}")
        fits = []
        roots = []
        for axis in [0, 1]:
            mm = m if axis == 0 else m.T
            vv = v if axis == 0 else v.T
            ss = self.scale if axis == 0 else self.scale.T
            den = mm @ mm.T
            aa = (vv @ mm.T + mm @ vv.T) / 2
            bb = ss @ ss.T
            location = np.where(self.mask, self.location, 0)
            mu = location if axis == 0 else location.T
            aa += ((mu * mu) @ mm.T + mm @ (mu * mu).T - 2 * mu @ mu.T) / 2
            ids = np.triu_indices(len(d), 1)
            dist = d[ids]
            den = den[ids]
            aa = aa[ids]
            bb = bb[ids]
            base = []
            design = []
            for lo, hi in zip(BINS[:-1], BINS[1:]):
                sel = (dist >= lo) & (dist < hi)
                total = den[sel].sum()
                base.append(aa[sel].sum() / total if total > 0 else np.nan)
                design.append(
                    [
                        np.sum(bb[sel] * k[ids][sel]) / total if total > 0 else np.nan
                        for k in kernels
                    ]
                )
            base = np.array(base)
            design = np.array(design)
            observed = self.empirical["source_variogram" if axis == 0 else "receiver_variogram"]
            valid = np.isfinite(base) & np.isfinite(observed)
            norm = max(np.mean(observed[valid]), 1e-9)
            opt = minimize(
                lambda w: np.sum(((base[valid] - design[valid] @ w - observed[valid]) / norm) ** 2),
                np.ones(len(scales)) * 0.05,
                bounds=[(0, 1)] * len(scales),
                constraints=[{"type": "ineq", "fun": lambda w: 1 - w.sum()}],
                method="SLSQP",
                options={"maxiter": 500, "ftol": 1e-12},
            )
            weights = np.maximum(opt.x, 0)
            weights /= max(weights.sum(), 1)
            k = sum(w * kk for w, kk in zip(weights, kernels)) + (1 - weights.sum()) * np.eye(
                len(d)
            )
            ev, u = np.linalg.eigh(k)
            roots.append((u * np.sqrt(np.maximum(ev, 0))) @ u.T)
            fits.append(
                dict(
                    scales_mm=scales,
                    weights=weights.tolist(),
                    nugget=float(1 - weights.sum()),
                    success=bool(opt.success),
                    cost=float(opt.fun),
                )
            )
        self.rs, self.rt = roots
        self.source_fit, self.receiver_fit = fits

    def draw(self, rng):
        a = self.scale * (self.rs @ rng.normal(size=self.r.shape) @ self.rt.T) + self.location
        return np.where(self.mask, a, np.nan)
