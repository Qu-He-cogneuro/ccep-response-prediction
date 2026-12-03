"""Stage 1 on the F-TRACT 2112 release: coverage, fixed splits and a rank cross-validation pilot."""

import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from potent.io.matrices import read_ftract
from potent.validation.splits import make_splits, NAMES
from potent.baselines.lowrank import completion, pca, means
from potent.simulation.nulls import permute_observed, smooth_null, matched_rank
from potent.validation.prediction import fit_baseline, source_kernel_predict


def main(config):
    cfg = json.loads(Path(config).read_text())
    seed = cfg["seed"]
    base = (
        Path("data/interim/ftract2112")
        / cfg["age_group"]
        / "sr_8.40/seg_None_None/pl_200"
        / cfg["atlas"]
        / "export"
    )
    m = read_ftract(base / "probability/probability.csv")
    dm = read_ftract(base / "euclidian_distance/euclidian_distance.csv").aligned(
        m.sources, m.receivers
    )
    y = m.values.copy()
    d = dm.values.copy()
    np.fill_diagonal(y, np.nan)
    mask = np.isfinite(y)
    coverage = pd.DataFrame(
        {
            "parcel": m.sources,
            "observed_receivers": mask.sum(1),
            "observed_sources": mask.sum(0),
            "total_receivers": len(m.receivers),
        }
    )
    coverage.to_csv("results/tables/coverage.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].imshow(mask, aspect="auto", interpolation="nearest")
    ax[0].set(
        xlabel="Receiver index",
        ylabel="Stimulation index",
        title="Exported probability availability",
    )
    ax[1].bar(np.arange(len(y)), mask.mean(1))
    ax[1].set(
        title="Response fingerprint coverage",
        xlabel="Stimulation index",
        ylabel="Fraction of receivers",
    )
    hemi = np.array(
        [
            (
                "L"
                if "lh" in s or s.startswith("Left")
                else "R" if "rh" in s or s.startswith("Right") else "other"
            )
            for s in m.sources
        ]
    )
    groups = []
    for a in ["L", "R", "other"]:
        for b in ["L", "R", "other"]:
            cell = (hemi[:, None] == a) & (hemi[None, :] == b) & ~np.eye(len(y), dtype=bool)
            if cell.any():
                groups.append(
                    {
                        "source_hemisphere": a,
                        "receiver_hemisphere": b,
                        "coverage": float(mask[cell].mean()),
                        "pairs": int(cell.sum()),
                    }
                )
    pd.DataFrame(groups).to_csv("results/tables/hemisphere_coverage.csv", index=False)
    ok = np.isfinite(d) & ~np.eye(len(y), dtype=bool)
    bins = np.unique(np.quantile(d[ok], np.linspace(0, 1, 11)))
    bi = np.digitize(np.nan_to_num(d, nan=-1), bins[1:-1])
    rows = []
    for k in range(len(bins) - 1):
        sel = ok & (bi == k)
        rows.append(
            {
                "distance_bin": k,
                "distance_low": bins[k],
                "distance_high": bins[k + 1],
                "available_fraction": float(mask[sel].mean()) if sel.any() else None,
                "pairs": int(sel.sum()),
            }
        )
    pd.DataFrame(rows).to_csv("results/tables/distance_missingness.csv", index=False)
    ax[2].plot([r["distance_low"] for r in rows], [r["available_fraction"] for r in rows], "o-")
    ax[2].set(
        xlabel="Exported Euclidean distance (source units)",
        ylabel="Available fraction",
        title="Distance and availability",
    )
    fig.tight_layout()
    fig.savefig("results/figures/coverage_missingness.png", dpi=160)
    plt.close(fig)
    stats = {
        "shape": list(y.shape),
        "finite_off_diagonal": int(mask.sum()),
        "coverage": float(mask.sum() / (y.size - len(y))),
        "sources_with_any_response": int(mask.any(1).sum()),
        "fully_observed_sources_offdiag": int((mask.sum(1) == len(y) - 1).sum()),
        "distance_availability_spearman": (
            float(spearmanr(d[ok], mask[ok].astype(float)).statistic)
            if len(np.unique(mask[ok])) > 1
            else None
        ),
        "distance_missingness_limitation": "Exported distances are response-masked; unavailable pairs lack independent distances. Cannot identify distance dependence of missingness from this export.",
        "effective_independent_inputs": None,
        "effective_independent_inputs_reason": "No subject/center membership in numerical CSV exports; matrix rank is not an independent-input count",
    }
    Path("results/tables/identifiability.json").write_text(json.dumps(stats, indent=2))
    split_dir = Path("data/processed/splits")
    split_dir.mkdir(parents=True, exist_ok=True)
    for name in NAMES[:3]:
        for s in make_splits(mask, name, m.sources, m.receivers, seed, cfg["folds"]):
            s.save(split_dir / f"{name}_{s.fold}.json")
    Path("results/tables/split_status.json").write_text(
        json.dumps(
            {
                **{n: "materialized" for n in NAMES[:3]},
                NAMES[3]: "not created: no verified network map",
                NAMES[4]: "not created: no verified network map",
                NAMES[5]: "not created: patient independence not verifiable",
                NAMES[6]: "not created: no event-level correspondence or counts",
            },
            indent=2,
        )
    )
    # Rank pilot: held-out edge losses, including a separate nested estimate.
    splits = make_splits(mask, NAMES[0], m.sources, m.receivers, seed, cfg["folds"])
    rankrows = []
    nested = []
    for s in splits:
        train, test = s.masks()
        ty = np.where(train, y, np.nan)
        inner = make_splits(train, NAMES[0], m.sources, m.receivers, seed + 100 + s.fold, 3)
        for method in ["pca", "matrix_completion"]:
            inner_loss = {}
            for rank in cfg["ranks"]:
                losses = []
                for ins in inner:
                    tr, va = ins.masks()
                    iy = np.where(tr, y, np.nan)
                    p = (
                        np.tile(means(iy), (len(y), 1))
                        if rank == 0
                        else (
                            pca(iy, rank)
                            if method == "pca"
                            else completion(iy, rank, iterations=cfg["als_iterations"], seed=seed)
                        )
                    )
                    losses.extend((p[va] - y[va]) ** 2)
                inner_loss[rank] = float(np.mean(losses))
                p = (
                    np.tile(means(ty), (len(y), 1))
                    if rank == 0
                    else (
                        pca(ty, rank)
                        if method == "pca"
                        else completion(ty, rank, iterations=cfg["als_iterations"], seed=seed)
                    )
                )
                rankrows.append(
                    {
                        "method": method,
                        "fold": s.fold,
                        "rank": rank,
                        "test_mse": float(np.mean((p[test] - y[test]) ** 2)),
                        "inner_mse": inner_loss[rank],
                        "n_test": int(test.sum()),
                        "claim_scope": "CV0 edge completion only",
                    }
                )
            chosen = min(inner_loss, key=inner_loss.get)
            r = next(
                r
                for r in rankrows
                if r["method"] == method and r["fold"] == s.fold and r["rank"] == chosen
            )
            nested.append(dict(r, selected_by="inner CV only"))
    pd.DataFrame(rankrows).to_csv("results/tables/rank_cv.csv", index=False)
    pd.DataFrame(nested).to_csv("results/tables/rank_nested_cv.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    for method in ["pca", "matrix_completion"]:
        frame = pd.DataFrame(rankrows)
        g = frame[frame.method == method].groupby("rank").test_mse
        ax.errorbar(g.mean().index, g.mean(), yerr=g.std(), marker="o", label=method)
    ax.set(
        xlabel="Candidate rank (0 = column mean)",
        ylabel="Held-out edge MSE",
        title="CV0 diagnostic — no unseen-site claim",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/figures/rank_cv.png", dpi=160)
    plt.close(fig)
    # Primary-style pilot limited to distance, requiring finite distance features.
    # Entire test source rows are withheld. Bandwidth selected inside training sources.
    selected = mask & np.isfinite(d)
    cv = make_splits(selected, NAMES[2], m.sources, m.receivers, seed, cfg["folds"])
    out = []
    rr, cc = np.indices(y.shape)
    xx = np.stack([d, np.log1p(np.maximum(d, 0))], axis=-1)
    for s in cv:
        tr, te = s.masks()
        ty = np.where(tr, y, np.nan)
        model = fit_baseline(xx[tr], y[tr], rr[tr])
        pred = model.predict(xx[te])
        base_full = np.full_like(y, np.nan)
        base_full[te] = pred
        train_sources = np.unique(rr[tr])
        test_sources = np.unique(rr[te])
        bandwidths = [10.0, 30.0, 60.0, 100.0]
        inner = []
        # Residual transfer is fit to training responses after a distance baseline.
        fitted = np.full_like(y, np.nan)
        fitted[tr] = model.predict(xx[tr])
        residual = ty - fitted
        from sklearn.model_selection import KFold

        for bw in bandwidths:
            errors = []
            for it, iv in KFold(3, shuffle=True, random_state=seed).split(train_sources):
                ts = train_sources[it]
                vs = train_sources[iv]
                itr = tr & np.isin(rr, ts)
                ivm = tr & np.isin(rr, vs)
                im = fit_baseline(xx[itr], y[itr], rr[itr])
                iy = np.full_like(y, np.nan)
                iy[itr] = y[itr] - im.predict(xx[itr])
                ip = source_kernel_predict(iy, d, ts, vs, bw)
                for q, site in enumerate(vs):
                    valid = ivm[site]
                    if valid.any():
                        errors.extend(
                            (
                                im.predict(xx[site, valid])
                                + np.nan_to_num(ip[q, valid])
                                - y[site, valid]
                            )
                            ** 2
                        )
            inner.append(float(np.mean(errors)))
        bw = bandwidths[int(np.argmin(inner))]
        delta = source_kernel_predict(residual, d, train_sources, test_sources, bw)
        for q, site in enumerate(test_sources):
            valid = te[site]
            basepred = base_full[site, valid]
            transfer = delta[q, valid]
            available = np.isfinite(transfer)
            # Explicit fallback where no training response exists for a receiver.
            aug = basepred + np.where(available, transfer, 0)
            out.append(
                {
                    "fold": s.fold,
                    "site": m.sources[site],
                    "n_test": int(valid.sum()),
                    "distance_mse": float(np.mean((basepred - y[site, valid]) ** 2)),
                    "distance_plus_response_mse": float(np.mean((aug - y[site, valid]) ** 2)),
                    "bandwidth": bw,
                    "fallback_receivers": int((~available).sum()),
                    "comparison": "conditional distance proxy only; response-masked geometry; not valid unseen-intervention evidence",
                }
            )
    pd.DataFrame(out).to_csv("results/tables/unseen_site_pilot.csv", index=False)
    print(json.dumps(stats, indent=2))
    print(pd.DataFrame(nested)[["method", "rank", "test_mse"]].to_string(index=False))
    print(
        "Unseen-site mean losses",
        pd.DataFrame(out)[["distance_mse", "distance_plus_response_mse"]].mean().to_dict(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/audit.json")
    main(parser.parse_args().config)
