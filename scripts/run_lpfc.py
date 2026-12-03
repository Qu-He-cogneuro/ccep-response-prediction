"""LPFC weighted / probabilistic rank pilot and mask-preserving null comparisons."""

import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from potent.baselines.lowrank import completion, weighted_pca, ppca, means
from potent.validation.splits import make_splits, NAMES
from potent.simulation.nulls import permute_observed, matched_rank


def run():
    cfg = json.loads(Path("configs/audit.json").read_text())
    seed = cfg["seed"]
    root = Path("data/external/lpfc/Results_Zth5/Lausanne2008-125_Lausanne2008-33")
    suffix = "125to33_0_100_ms.txt"
    y = np.loadtxt(root / ("p_" + suffix))
    n = np.loadtxt(root / ("N_" + suffix))
    imp = np.loadtxt(root / ("I_" + suffix))
    ci = np.loadtxt(root / ("CI_" + suffix))
    mask = np.isfinite(y)
    assert y.shape == n.shape == imp.shape == ci.shape
    a = np.loadtxt(root / ("index_x_" + suffix), dtype=int)
    b = np.loadtxt(root / ("index_y_" + suffix), dtype=int)
    sources = tuple(f"LPFC125:index_{x}" for x in a)
    receivers = tuple(f"Lausanne33:index_{x}" for x in b)
    # These indices refer to the newer label definition file, not to the 2112 labels.
    splits = make_splits(mask, NAMES[0], sources, receivers, seed, 3)
    rows = []
    for s in splits:
        tr, te = s.masks()
        ty = np.where(tr, y, np.nan)
        for method in ["matrix_completion", "weighted_pca", "ppca"]:
            for rank in [0, 1, 2, 3]:
                status = {}
                if rank == 0:
                    p = np.tile(means(ty), (len(y), 1))
                elif method == "ppca":
                    p, status = ppca(ty, rank, maxiter=180)
                elif method == "weighted_pca":
                    p = weighted_pca(ty, rank, np.where(tr, n, 0), iterations=60, seed=seed)
                else:
                    p = completion(ty, rank, iterations=60, seed=seed)
                rows.append(
                    {
                        "method": method,
                        "fold": s.fold,
                        "rank": rank,
                        "test_mse": float(np.mean((p[te] - y[te]) ** 2)),
                        "n_test": int(te.sum()),
                        "converged": status.get("converged", True),
                        "optimizer_message": status.get(
                            "message", "fixed 60 ALS iterations" if rank else "mean"
                        ),
                        "scope": "CV0 LPFC edge reconstruction only; rank curve not independent dimensionality estimate",
                    }
                )
    pd.DataFrame(rows).to_csv("results/tables/lpfc_rank_cv.csv", index=False)

    def gain(z):
        errors = []
        base = []
        for s in splits:
            tr, te = s.masks()
            ty = np.where(tr, z, np.nan)
            mu = np.tile(means(ty), (len(z), 1))
            base.extend((mu[te] - z[te]) ** 2)
            p = completion(ty, 2, iterations=40, seed=seed)
            errors.extend((p[te] - z[te]) ** 2)
        return 1 - float(np.mean(errors) / np.mean(base))

    actual = gain(y)
    nullrows = []
    for rep in range(cfg["null_repetitions"]):
        z = permute_observed(y, seed + rep)
        nullrows.append(
            {
                "null": "missingness_preserving_shuffle",
                "rep": rep,
                "rank": 2,
                "cv_gain_over_columnmean": gain(z),
            }
        )
        z = matched_rank(y.shape, 2, mask, seed + rep)
        nullrows.append(
            {
                "null": "matched_rank_random",
                "rep": rep,
                "rank": 2,
                "cv_gain_over_columnmean": gain(z),
            }
        )
    pd.DataFrame(nullrows).to_csv("results/tables/lpfc_nulls.csv", index=False)
    # Descriptive implantation concentration proxy, not independent-input sample size.
    mass = n.sum(1)
    kish = float(mass.sum() ** 2 / (mass @ mass))
    stats = {
        "shape": list(y.shape),
        "observed": int(mask.sum()),
        "coverage": float(mask.mean()),
        "N_total_pair_recordings": float(n.sum()),
        "implantations_per_pair_range": [float(imp.min()), float(imp.max())],
        "probability_mask_matches_N50_I3": bool(np.array_equal(mask, (n >= 50) & (imp >= 3))),
        "CI_semantics": "Agresti-Coull half-width, not two bounds; not cluster-robust",
        "source_count_concentration_kish": kish,
        "independent_input_count": None,
        "reason": "Implantation counts lack identities; contacts/recordings are clustered",
        "rank2_cv_gain": actual,
        "null_repetitions": cfg["null_repetitions"],
        "empirical_shuffle_tail_fraction": float(
            (
                1
                + sum(
                    r["cv_gain_over_columnmean"] >= actual
                    for r in nullrows
                    if r["null"] == "missingness_preserving_shuffle"
                )
            )
            / (1 + cfg["null_repetitions"])
        ),
        "tail_fraction_limitation": "Exploratory fixed-rank comparison; simple exchangeability null is not a spatially matched null",
    }
    Path("results/tables/lpfc_identifiability.json").write_text(json.dumps(stats, indent=2))
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].imshow(mask, aspect="auto")
    ax[0].set(
        title="LPFC probability availability", xlabel="Receiver index", ylabel="Stimulation index"
    )
    im = ax[1].imshow(np.log1p(n), aspect="auto")
    ax[1].set(title="log(1 + recording count)")
    fig.colorbar(im, ax=ax[1])
    ax[2].scatter(imp.ravel(), n.ravel(), c=mask.ravel(), s=7)
    ax[2].set(
        xlabel="Implantations per pair",
        ylabel="Recordings per pair",
        yscale="symlog",
        title="Observed / masked pairs",
    )
    fig.tight_layout()
    fig.savefig("results/figures/lpfc_sampling.png", dpi=160)
    plt.close(fig)
    coverage = pd.read_csv("results/tables/coverage.csv")
    c = coverage[coverage.parcel.str.startswith("ctx-")]
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.barh(c.parcel, c.observed_receivers / c.total_receivers)
    ax.set(
        xlabel="Fraction of exported receiver parcels with probability",
        title="Cortical source coverage — Lausanne2008-33\nAtlas-labelled chart; no surface coordinates inferred",
    )
    ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig("results/figures/cortical_coverage.png", dpi=140)
    plt.close(fig)
    print(json.dumps(stats, indent=2))
    print("PPCA nonconverged", sum(not r["converged"] for r in rows))


if __name__ == "__main__":
    run()
