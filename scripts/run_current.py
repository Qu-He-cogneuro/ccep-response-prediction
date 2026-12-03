"""Current atlas: conventional baselines, inductive residual transfer, and coverage."""

import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralClustering
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error
from scipy.stats import spearmanr
from potent.validation.splits import NAMES, make_splits
from potent.validation.prediction import fit_baseline, source_kernel_predict


def main():
    cfg = json.loads(Path("configs/current.json").read_text())
    seed = cfg["seed"]
    z = np.load("data/processed/normative_mmp360.npz")
    labels = tuple(z["labels"])
    distance = z["distance"]
    root = Path("data/external/ftract2307/MNI-HCP-MMP1")
    y = np.loadtxt(root / "probability.txt.gz")
    counts = np.loadtxt(root / "N_stimulations.txt.gz")
    np.fill_diagonal(y, np.nan)
    mask = np.isfinite(y)
    r, c = np.indices(y.shape)
    # Network definitions use only external healthy-participant FC.
    affinity = np.maximum(z["fc"], 0)
    np.fill_diagonal(affinity, 1)
    nets = SpectralClustering(
        n_clusters=cfg["network_count"],
        affinity="precomputed",
        random_state=seed,
        assign_labels="kmeans",
    ).fit_predict(affinity)
    pd.DataFrame(
        {"parcel": labels, "network": nets, "definition": cfg["network_definition"]}
    ).to_csv("data/metadata/operational_networks.csv", index=False)
    outdir = Path("data/processed/current_splits")
    outdir.mkdir(exist_ok=True, parents=True)
    splits = {}
    for name in NAMES[:5]:
        splits[name] = make_splits(
            mask,
            name,
            labels,
            labels,
            seed,
            cfg["folds"],
            source_networks=nets,
            target_networks=nets,
        )
        for s in splits[name]:
            s.save(outdir / f"{name}_{s.fold}.json")
    keys = ["distance", "SC", "FC", "SPE", "NE", "SI", "CMY", "DE"]
    x = np.stack([z["feature_" + k] for k in keys], axis=-1)
    # Use raw feature values with train-only scaling; add independent log-distance term.
    x = np.concatenate([x, np.log1p(distance)[..., None]], axis=2)
    comparisons = {
        "distance": [0, 8],
        "distance_SC": [0, 1, 8],
        "distance_SC_FC": [0, 1, 2, 8],
        "full_communication": list(range(9)),
    }
    metrics = []
    site_rows = []
    all_predictions = []
    for name in NAMES[:5]:
        for s in splits[name]:
            tr, te = s.masks()
            models = {}
            preds = {}
            # Full comparisons in primary CV2 and diagnostic CV0; full baseline in other gauntlets.
            for model, cols in comparisons.items():
                if name not in [NAMES[0], NAMES[2]] and model != "full_communication":
                    continue
                fit = fit_baseline(x[tr][:, cols], y[tr], r[tr], kind="lasso")
                models[model] = fit
                preds[model] = fit.predict(x[te][:, cols])
                metrics.append(
                    {
                        "cv": name,
                        "fold": s.fold,
                        "model": model,
                        "n_test": int(te.sum()),
                        "mse": mean_squared_error(y[te], preds[model]),
                        "r2": r2_score(y[te], preds[model]),
                        "alpha": fit.best_params_["lasso__alpha"],
                    }
                )
            if name != NAMES[2]:
                continue
            ts = np.unique(r[tr])
            vs = np.unique(r[te])
            baseline = models["full_communication"]
            loss_by_bw = []
            # Inner site split re-fits the entire conventional baseline and residuals.
            inner_cache = []
            for it, iv in GroupKFold(3).split(ts, groups=ts):
                its = ts[it]
                ivs = ts[iv]
                itr = tr & np.isin(r, its)
                ival = tr & np.isin(r, ivs)
                im = fit_baseline(x[itr], y[itr], r[itr], kind="lasso")
                res = np.full_like(y, np.nan)
                res[itr] = y[itr] - im.predict(x[itr])
                bp = np.full_like(y, np.nan)
                bp[ival] = im.predict(x[ival])
                inner_cache.append((its, ivs, ival, res, bp))
            for bw in cfg["bandwidths_mm"]:
                site_loss = []
                for its, ivs, ival, res, bp in inner_cache:
                    transfer = source_kernel_predict(res, distance, its, ivs, bw)
                    for q, site in enumerate(ivs):
                        m = ival[site]
                        if m.any():
                            site_loss.append(
                                np.mean(
                                    (bp[site, m] + np.nan_to_num(transfer[q, m]) - y[site, m]) ** 2
                                )
                            )
                loss_by_bw.append(float(np.mean(site_loss)))
            bw = cfg["bandwidths_mm"][int(np.argmin(loss_by_bw))]
            res = np.full_like(y, np.nan)
            res[tr] = y[tr] - baseline.predict(x[tr])
            transfer = source_kernel_predict(res, distance, ts, vs, bw)
            bp = np.full_like(y, np.nan)
            bp[te] = preds["full_communication"]
            aug = bp.copy()
            for q, site in enumerate(vs):
                m = te[site]
                aug[site, m] += np.nan_to_num(transfer[q, m])
                site_rows.append(
                    {
                        "fold": s.fold,
                        "source": labels[site],
                        "n_test": int(m.sum()),
                        "baseline_mse": float(np.mean((bp[site, m] - y[site, m]) ** 2)),
                        "augmented_mse": float(np.mean((aug[site, m] - y[site, m]) ** 2)),
                        "bandwidth_mm": bw,
                        "fallback_receivers": int((~np.isfinite(transfer[q, m])).sum()),
                    }
                )
            metrics.append(
                {
                    "cv": name,
                    "fold": s.fold,
                    "model": "full_plus_response_transfer",
                    "n_test": int(te.sum()),
                    "mse": mean_squared_error(y[te], aug[te]),
                    "r2": r2_score(y[te], aug[te]),
                    "alpha": baseline.best_params_["lasso__alpha"],
                }
            )
            all_predictions.extend(
                {
                    "source": labels[i],
                    "receiver": labels[j],
                    "observed": y[i, j],
                    "baseline": bp[i, j],
                    "augmented": aug[i, j],
                    "fold": s.fold,
                }
                for i, j in zip(*np.where(te))
            )
        print("Completed", name, flush=True)
    pd.DataFrame(metrics).to_csv("results/tables/current_baseline_metrics.csv", index=False)
    sites = pd.DataFrame(site_rows)
    sites.to_csv("results/tables/current_unseen_site.csv", index=False)
    pd.DataFrame(all_predictions).to_csv("results/tables/current_predictions.csv", index=False)
    delta = sites.baseline_mse - sites.augmented_mse
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(delta, len(delta), replace=True).mean() for _ in range(2000)])
    report = {
        "n_evaluable_sources": len(sites),
        "mean_site_baseline_mse": float(sites.baseline_mse.mean()),
        "mean_site_augmented_mse": float(sites.augmented_mse.mean()),
        "mean_site_mse_improvement": float(delta.mean()),
        "source_bootstrap_interval_descriptive": np.quantile(boot, [0.025, 0.975]).tolist(),
        "interval_limitation": "Sources are spatially correlated and share patients; this interval is descriptive, not independent replication evidence",
        "external_cohort_lockbox": False,
        "network_groups": cfg["network_definition"],
    }
    Path("results/tables/current_primary_summary.json").write_text(json.dumps(report, indent=2))
    # Availability association: independent geometry and independent normative networks.
    off = ~np.eye(len(y), dtype=bool)
    coverage = mask.mean(1)
    strength = z["sc"].sum(1)
    missing = {
        "distance_availability_spearman": float(spearmanr(distance[off], mask[off]).statistic),
        "source_SC_strength_coverage_spearman": float(spearmanr(strength, coverage).statistic),
        "association_scope": "descriptive; no independent-edge p-values",
        "sources_no_data": [labels[i] for i in np.where(~mask.any(1))[0]],
        "counts_are_recording_pairs_not_independent_pulses": True,
    }
    Path("results/tables/current_missingness.json").write_text(json.dumps(missing, indent=2))
    pd.DataFrame(
        {
            "source": labels,
            "network": nets,
            "coverage": coverage,
            "recording_pairs": counts.sum(1),
            "SC_strength": strength,
        }
    ).to_csv("results/tables/current_source_coverage.csv", index=False)
    networkrows = []
    for a in range(cfg["network_count"]):
        for b in range(cfg["network_count"]):
            cell = (nets[:, None] == a) & (nets[None, :] == b) & off
            networkrows.append(
                {
                    "source_network": a,
                    "receiver_network": b,
                    "pairs": int(cell.sum()),
                    "coverage": float(mask[cell].mean()),
                }
            )
    pd.DataFrame(networkrows).to_csv("results/tables/current_network_coverage.csv", index=False)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].imshow(mask, aspect="auto")
    ax[0].set(title="v2307 HCP-MMP availability", xlabel="Receiver", ylabel="Stimulation site")
    ax[1].scatter(strength, coverage, s=9)
    ax[1].set(xlabel="Independent SC strength", ylabel="Response coverage")
    ax[2].scatter(sites.baseline_mse, sites.augmented_mse, s=9)
    lim = max(sites.baseline_mse.max(), sites.augmented_mse.max())
    ax[2].plot([0, lim], [0, lim], "k--")
    ax[2].set(
        xlabel="Conventional baseline site MSE",
        ylabel="With training-response transfer",
        title="CV2 unseen stimulation sites",
    )
    fig.tight_layout()
    fig.savefig("results/figures/current_generalization.png", dpi=160)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
