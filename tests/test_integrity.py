import json
import numpy as np
import pytest
from potent.io.matrices import Matrix
from potent.harmonization.mapping import aggregate_probability
from potent.validation.splits import make_splits, NAMES
from potent.baselines.lowrank import completion, pca, ppca
from potent.simulation.nulls import permute_observed, degree_preserving
from potent.validation.prediction import fit_baseline, source_kernel_predict
from potent.baselines.communication import features


def test_alignment_permuted_axes():
    m = Matrix(np.array([[1, 2], [3, 4]]), ("A", "B"), ("B", "A"))
    assert np.array_equal(m.aligned(("B", "A"), ("A", "B")).values, [[4, 3], [2, 1]])
    with pytest.raises(ValueError):
        m.aligned(("A", "C"), ("B", "A"))


def test_duplicate_labels_rejected():
    with pytest.raises(ValueError):
        Matrix(np.ones((2, 2)), ("A", "A"), ("A", "B"))


def test_aggregation_uses_denominators():
    p, n = aggregate_probability([[0.1, 0.9]], [[90, 10]], [0], [0, 0])
    assert p[0, 0] == pytest.approx(0.18)
    assert n[0, 0] == 100
    with pytest.raises(ValueError):
        aggregate_probability([[np.nan]], [[50]], [0], [0])


@pytest.mark.parametrize("name", NAMES[:5])
def test_splits_no_group_leakage(name, tmp_path):
    obs = np.ones((12, 10), bool)
    obs[0, 1] = False
    sources = tuple(map(str, range(12)))
    receivers = tuple(map(str, range(10)))
    sn = np.arange(12) // 3
    tn = np.arange(10) // 2
    splits = make_splits(
        obs, name, sources, receivers, seed=7, n_folds=3, source_networks=sn, target_networks=tn
    )
    seen = np.zeros_like(obs, int)
    for s in splits:
        tr, te = s.masks()
        assert not (tr & te).any()
        assert np.array_equal(tr | te, obs)
        seen += te
        if name == NAMES[1]:
            assert not (tr.any(0) & te.any(0)).any()
        if name == NAMES[2]:
            assert not (tr.any(1) & te.any(1)).any()
        if name == NAMES[3]:
            assert set(sn[np.where(tr)[0]]).isdisjoint(sn[np.where(te)[0]])
        if name == NAMES[4]:
            assert set(zip(sn[np.where(tr)[0]], tn[np.where(tr)[1]])).isdisjoint(
                zip(sn[np.where(te)[0]], tn[np.where(te)[1]])
            )
        s.save(tmp_path / "split.json")
        assert json.loads((tmp_path / "split.json").read_text())["label_hash"] == s.label_hash
    assert np.array_equal(seen, obs.astype(int))
    assert splits == make_splits(
        obs, name, sources, receivers, seed=7, n_folds=3, source_networks=sn, target_networks=tn
    )


@pytest.mark.parametrize("name", NAMES[5:])
def test_unverified_lockboxes_rejected(name):
    with pytest.raises(ValueError):
        make_splits(np.ones((4, 4), bool), name, tuple("abcd"), tuple("abcd"))


def test_heldout_values_cannot_change_fit():
    rng = np.random.default_rng(4)
    y = rng.normal(size=(10, 8))
    mask = np.ones(y.shape, bool)
    mask[2] = False
    a = np.where(mask, y, np.nan)
    y[2] = 1e10
    b = np.where(mask, y, np.nan)
    assert np.array_equal(completion(a, 2), completion(b, 2))
    # A whole missing source has zero latent score; no magical cold start.
    assert np.allclose(completion(a, 2)[2], np.nanmean(a, axis=0))


def test_ppca_missing_rows_and_convergence():
    rng = np.random.default_rng(4)
    z = rng.normal(size=(50, 1))
    y = z @ np.array([[1.0, 2.0, 3.0]]) + rng.normal(0, 0.1, (50, 3))
    y[0] = np.nan
    y[3, 1] = np.nan
    pred, status = ppca(y, 1, maxiter=300)
    assert status["converged"]
    assert np.isfinite(pred).all()
    assert np.mean((pred[1:] - np.nan_to_num(y[1:])) ** 2) < 1


def test_null_preserves_mask_and_distance_bins():
    y = np.arange(25, dtype=float).reshape(5, 5)
    y[0, 0] = np.nan
    bins = np.indices(y.shape)[0] // 2
    p = permute_observed(y, 4, bins)
    assert np.array_equal(np.isnan(y), np.isnan(p))
    for b in np.unique(bins):
        assert np.array_equal(
            np.sort(y[(bins == b) & np.isfinite(y)]), np.sort(p[(bins == b) & np.isfinite(p)])
        )


def test_degree_null():
    rng = np.random.default_rng(4)
    a = rng.uniform(size=(20, 20)) < 0.2
    a = np.triu(a, 1)
    a = a | a.T
    b = degree_preserving(a, swaps=20, seed=1)
    assert np.array_equal(a.sum(1), b.sum(1))
    assert np.array_equal(b, b.T)


def test_communication_chain():
    a = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], float)
    d = np.abs(np.arange(3)[:, None] - np.arange(3)[None, :])
    f = features(a, d)
    assert f["SPE"][0, 2] == pytest.approx(0.5)
    assert f["SI"][0, 2] == pytest.approx(1)
    assert f["DE"][0, 2] == pytest.approx(0.25)


def test_scaler_fits_training_only():
    x = np.arange(60, dtype=float).reshape(30, 2)
    y = x[:, 0] / 10
    g = np.repeat(np.arange(6), 5)
    model = fit_baseline(x, y, g)
    scaler = model.best_estimator_.named_steps["standardscaler"]
    assert np.allclose(scaler.mean_, x.mean(0))
    model.predict(np.ones((2, 2)) * 1e9)
    assert np.allclose(scaler.mean_, x.mean(0))


def test_inductive_response_transfer_never_uses_test_y():
    y = np.arange(16, dtype=float).reshape(4, 4)
    d = np.abs(np.arange(4)[:, None] - np.arange(4)[None, :])
    p = source_kernel_predict(y, d, [0, 1, 2], [3], 2)
    y[3] = 1e10
    assert np.array_equal(p, source_kernel_predict(y, d, [0, 1, 2], [3], 2))


def test_zero_weight_excludes_values_from_centering():
    y = np.arange(20, dtype=float).reshape(5, 4)
    w = np.ones_like(y)
    w[0] = 0
    p = completion(y, 1, weights=w)
    y[0] = 1e12
    assert np.array_equal(p, completion(y, 1, weights=w))


def test_dense_degree_null():
    rng = np.random.default_rng(2)
    a = np.triu(rng.random((30, 30)) < 0.8, 1)
    a = a | a.T
    b = degree_preserving(a, swaps=200, seed=1)
    assert np.array_equal(a.sum(1), b.sum(1))
    assert not np.diag(b).any()


def test_verified_mapping_matches_surface_and_mica():
    from pathlib import Path
    import pandas as pd

    p = Path("data/metadata/atlas_mapping.csv")
    if not p.exists() or not Path("data/processed/normative_mmp360.npz").exists():
        pytest.skip("External data mapping not prepared")
    m = pd.read_csv(p)
    assert len(m) == 360
    assert m.ftract_label.is_unique
    assert m.mica_original_index.is_unique
    assert set(m.mica_original_index) == set(range(15, 195)) | set(range(196, 376))
    z = np.load("data/processed/normative_mmp360.npz")
    assert np.array_equal(z["labels"], m.ftract_label)
    assert np.allclose(z["sc"], z["sc"].T)


def test_external_lockbox_requires_disjoint_patients():
    from potent.validation.splits import make_external_split

    kwargs = dict(
        evidence="synthetic fixture IDs",
        train_subject_ids=["patient_a"],
        test_subject_ids=["patient_a"],
    )
    with pytest.raises(ValueError):
        make_external_split(
            NAMES[5], np.ones((2, 2)), np.ones((2, 2)), "a" * 64, "b" * 64, **kwargs
        )
    kwargs["test_subject_ids"] = ["patient_b"]
    s = make_external_split(
        NAMES[5], np.ones((2, 2)), np.ones((2, 2)), "a" * 64, "b" * 64, **kwargs
    )
    assert len(s.test_indices) == 4


def test_resolution_split_blocks_descendant_leakage():
    from potent.validation.splits import make_external_split

    with pytest.raises(ValueError):
        make_external_split(
            NAMES[6],
            np.ones((2, 2)),
            np.ones((1, 1)),
            "a" * 64,
            "b" * 64,
            evidence="synthetic mapping",
            mapping_validated=True,
            train_source_parents=["A", "B"],
            test_source_parents=["A"],
        )
