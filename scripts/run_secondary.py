"""Amplitude and peak-delay approximate reproduction; no new intervention claim."""

import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import mean_squared_error, r2_score
from potent.validation.splits import NAMES, make_splits
from potent.validation.prediction import fit_baseline


def main():
    cfg = json.loads(Path("configs/current.json").read_text())
    z = np.load("data/processed/normative_mmp360.npz")
    labels = tuple(z["labels"])
    keys = ["distance", "SC", "FC", "SPE", "NE", "SI", "CMY", "DE"]
    x = np.stack([z["feature_" + k] for k in keys] + [np.log1p(z["distance"])], axis=-1)
    r, c = np.indices(x.shape[:2])
    rows = []
    for response in ["amplitude", "peak_delay"]:
        y = np.loadtxt(f"data/external/ftract2307/MNI-HCP-MMP1/{response}__median.txt.gz")
        np.fill_diagonal(y, np.nan)
        mask = np.isfinite(y)
        for name in [NAMES[0], NAMES[2]]:
            for s in make_splits(mask, name, labels, labels, cfg["seed"], cfg["folds"]):
                tr, te = s.masks()
                model = fit_baseline(x[tr], y[tr], r[tr], kind="lasso")
                p = model.predict(x[te])
                rows.append(
                    {
                        "response": response,
                        "scale": "raw exported median",
                        "cv": name,
                        "fold": s.fold,
                        "n_test": int(te.sum()),
                        "mse": mean_squared_error(y[te], p),
                        "r2": r2_score(y[te], p),
                        "alpha": model.best_params_["lasso__alpha"],
                        "model": "full_communication",
                    }
                )
    pd.DataFrame(rows).to_csv("results/tables/secondary_baseline_metrics.csv", index=False)
    print(pd.DataFrame(rows).groupby(["response", "cv"])[["mse", "r2"]].mean().to_string())


if __name__ == "__main__":
    main()
