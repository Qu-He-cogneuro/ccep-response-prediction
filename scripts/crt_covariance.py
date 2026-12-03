"""Cross-fitted covariance of the training-source residuals (exploratory)."""

import json
import numpy as np, pandas as pd
from potent.validation.crt import *


def compute(name):
    x, kd, desc, counts, impl = external()
    y = outcome(name)
    covariances = []
    rows = []
    for f, (train, test) in enumerate(saved_folds()):
        candidates = json.loads((OUT / "checkpoints" / f"{name}_baseline_{f}.json").read_text())
        best = min(
            [
                c
                for c in candidates
                if c["inner_mse"] is not None and c["spec"]["key"].startswith("B3_sampling_")
            ],
            key=lambda c: c["inner_mse"],
        )["spec"]
        residual = np.full_like(y, np.nan)
        for it, iv in inner_folds(train):
            residual[iv] = y[iv] - fit_predict(x, y, it, best, iv)
        # Receiver centering is fitted only on training sources; missing residuals
        # are zero-centered imputation, explicitly not pairwise unbiased covariance.
        m = np.isfinite(residual)
        mean = np.divide(np.nansum(residual, 0), m.sum(0), out=np.zeros(len(y)), where=m.sum(0) > 0)
        a = np.where(m, residual - mean, 0)
        a /= np.sqrt(np.maximum(m.sum(1), 1))[:, None]
        cov = a @ a.T
        cov = 0.9 * cov + 0.1 * np.diag(np.diag(cov))
        cov[np.setdiff1d(np.arange(len(y)), train), :] = np.nan
        cov[:, np.setdiff1d(np.arange(len(y)), train)] = np.nan
        covariances.append(cov)
        rows.append(
            dict(
                outcome=name,
                fold=f,
                training_sources=len(train),
                supported_residuals=int(m.sum()),
                estimator="cross-fitted B3_sampling residuals; receiver centered; zero-imputed; row normalized; 10% diagonal shrinkage",
                mean_residual_variance=float(np.nanmean(np.diag(cov))),
            )
        )
    np.savez_compressed(
        OUT / "checkpoints" / f"{name}_conditional_covariance.npz", covariance=np.array(covariances)
    )
    pd.DataFrame(rows).to_csv(OUT / "tables" / f"{name}_covariance_summary.csv", index=False)


if __name__ == "__main__":
    import sys

    compute(sys.argv[1] if len(sys.argv) > 1 else "probability")
