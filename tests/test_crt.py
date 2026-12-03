import json, hashlib
from pathlib import Path
import numpy as np
from potent.validation.crt import (
    allowed,
    saved_folds,
    fit_predict,
    prep,
    response_kernel,
    inner_folds,
)
from potent.simulation.crt_surrogates import SpatialSurrogate, diagnostics, calibration, variogram


def test_saved_split_integrity():
    if not any(Path("data/processed/current_splits").glob("CV2_*.json")):
        import pytest

        pytest.skip(
            "The CV2 splits are created by run_current.py from the downloaded F-TRACT release"
        )
    folds = saved_folds()
    seen = []
    for train, test in folds:
        assert not np.intersect1d(train, test).size
        seen.extend(test)
    assert len(seen) == len(set(seen)) == 356


def test_buffers():
    d = np.abs(np.arange(20)[:, None] - np.arange(20)[None, :]).astype(float)
    kd = {"geo": d, "FC": d / 20, "SC": d / 20}
    train = np.arange(1, 20)
    keep = allowed(train, 0, ("spatial", 10), kd)
    assert np.all(d[0, keep] >= 10)
    keep = allowed(train, 0, ("FC", 0.2), kd)
    assert len(keep) == 15 and set(keep) == set(range(5, 20))
    keep = allowed(train, 0, ("joint", 0), kd)
    assert not len(keep)


def test_no_heldout_response_leakage_and_nested_refits():
    rng = np.random.default_rng(4)
    y = rng.normal(size=(12, 8))
    x = {"a": rng.normal(size=(12, 8, 3))}
    desc = rng.normal(size=(12, 4))
    train = np.arange(9)
    spec = {"key": "a", "model": "ridge", "alpha": 1}
    a = prep(x, y, train, spec, desc)
    yy = y.copy()
    yy[9:] = 1e8
    b = prep(x, yy, train, spec, desc)
    np.testing.assert_allclose(a["bp"], b["bp"])
    np.testing.assert_allclose(a["response"], b["response"])
    for c in a["inner"]:
        assert not np.intersect1d(c["train"], c["valid"]).size
        assert np.isnan(c["res"][c["valid"]]).all()
        p = fit_predict(x, y, c["train"], spec)
        np.testing.assert_allclose(p, c["bp"])
        assert not np.allclose(c["bp"], a["bp"])
    buffered = prep(x, y, train[3:], spec, desc)
    assert np.isnan(buffered["res"][:3]).all() and not np.allclose(buffered["bp"], a["bp"])


def test_surrogate_mask_and_training_only():
    rng = np.random.default_rng(8)
    n = 16
    d = np.abs(np.arange(n)[:, None] - np.arange(n)[None, :]) * 8.0
    r = rng.normal(size=(n, n))
    r[rng.random((n, n)) < 0.3] = np.nan
    r[12:] = np.nan
    counts = rng.integers(1, 100, (n, n))
    s = SpatialSurrogate(r, np.arange(12), d, counts, counts)
    a = s.draw(rng)
    assert np.array_equal(np.isfinite(a), np.isfinite(r))
    assert np.isnan(a[12:]).all()
    assert all(np.isfinite(v).sum() >= 3 for v in diagnostics(a, d, s.groups).values())


def test_variogram_and_calibration_criterion():
    a = np.array([[0.0, 1.0], [2.0, 3.0]])
    d = np.array([[0.0, 5.0], [5.0, 0.0]])
    assert variogram(a, d)[0] == 2.0
    empirical = {"toy": np.array([1.0, 2.0, 3.0])}
    identical = [empirical] * 199
    assert calibration(empirical, identical)["toy"]["passed"]
    wrong = [{"toy": np.array([9.0, 9.0, 9.0])}] * 199
    assert not calibration(empirical, wrong)["toy"]["passed"]


def test_mask_aware_flexible_spatial_sampler():
    from potent.simulation.crt_surrogates import FlexibleSpatialSurrogate

    rng = np.random.default_rng(20)
    coords = rng.normal(size=(16, 3)) * 30
    d = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
    r = rng.normal(size=(16, 16))
    r[rng.random(r.shape) < 0.2] = np.nan
    r[12:] = np.nan
    counts = rng.integers(1, 100, r.shape)
    s = FlexibleSpatialSurrogate(r, np.arange(12), d, counts, counts)
    a = s.draw(rng)
    assert np.array_equal(np.isfinite(a), np.isfinite(r))
    for root in [s.rs, s.rt]:
        np.testing.assert_allclose(np.diag(root @ root.T), 1, atol=1e-7)
        assert np.linalg.eigvalsh(root @ root.T).min() > -1e-8
