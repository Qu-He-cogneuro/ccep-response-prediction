"""Fixed-rank exploratory diagnostics against seven explicit matched references."""

import json
from pathlib import Path
import numpy as np, pandas as pd
from potent.validation.splits import make_splits, NAMES
from potent.baselines.lowrank import pca, means
from potent.simulation.nulls import (
    permute_observed,
    smooth_null,
    matched_rank,
    degree_preserving,
    sc_propagation,
    fc_covariance,
)


def main():
    cfg = json.loads(Path("configs/current.json").read_text())
    seed = cfg["seed"]
    z = np.load("data/processed/normative_mmp360.npz")
    labels = tuple(z["labels"])
    d = z["distance"]
    sc = z["sc"]
    fc = z["fc"]
    y = np.loadtxt("data/external/ftract2307/MNI-HCP-MMP1/probability.txt.gz")
    np.fill_diagonal(y, np.nan)
    mask = np.isfinite(y)
    splits = make_splits(mask, NAMES[0], labels, labels, seed, 3)

    def score(a):
        base = []
        loss = []
        for s in splits:
            tr, te = s.masks()
            ty = np.where(tr, a, np.nan)
            pred = pca(ty, 2)
            mu = np.tile(means(ty), (len(y), 1))
            base.extend((mu[te] - a[te]) ** 2)
            loss.extend((pred[te] - a[te]) ** 2)
        return 1 - float(np.mean(loss) / np.mean(base))

    actual = score(y)
    bins = np.digitize(d, [20, 40, 60, 80, 100])
    rows = []
    for name, a in [
        ("SC_derived_propagation", sc_propagation(sc, time=1 / max(sc.sum(1)))),
        ("FC_derived_covariance", fc_covariance(fc, 2)),
    ]:
        rows.append(
            {
                "reference": name,
                "rep": 0,
                "rank": 2,
                "cv_gain": score(np.where(mask, a, np.nan)),
                "role": "deterministic reference; not null p-value",
            }
        )
    for rep in range(cfg["null_repetitions"]):
        references = {
            "missingness_preserving": permute_observed(y, seed + rep),
            "distance_matched": permute_observed(y, seed + rep, bins),
            "spatially_smooth": smooth_null(d, mask, scale=30, seed=seed + rep),
            "matched_rank_random": matched_rank(y.shape, 2, mask, seed + rep),
        }
        # Degree-preserving binary graph; explicitly not strength- or distance-preserving.
        a = degree_preserving(sc, swaps=5000, seed=seed + rep)
        references["degree_preserving_connectome"] = np.where(
            mask, sc_propagation(a, time=1 / max(a.sum(1))), np.nan
        )
        for name, a in references.items():
            rows.append(
                {
                    "reference": name,
                    "rep": rep,
                    "rank": 2,
                    "cv_gain": score(a),
                    "role": "exploratory reference distribution",
                }
            )
        print("Null replicate", rep + 1, flush=True)
    pd.DataFrame(rows).to_csv("results/tables/current_matched_nulls.csv", index=False)
    summary = {
        "observed_rank2_pca_cv_gain": actual,
        "rank_selected": False,
        "interpretation": "Fixed rank 2 diagnostic only; no perturbational dimension inferred",
        "null_repetitions": cfg["null_repetitions"],
        "spatial_scale_mm": 30,
        "degree_null_swaps": 5000,
        "degree_null_limitation": "Preserves binary degree only; 5000 swaps may not fully mix dense connectome; no strength/distance matching",
        "tail_fractions": {
            name: (1 + sum(r["cv_gain"] >= actual for r in rows if r["reference"] == name))
            / (1 + cfg["null_repetitions"])
            for name in [
                "missingness_preserving",
                "distance_matched",
                "spatially_smooth",
                "matched_rank_random",
                "degree_preserving_connectome",
            ]
        },
    }
    Path("results/tables/current_null_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
