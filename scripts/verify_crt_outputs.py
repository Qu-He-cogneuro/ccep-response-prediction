"""Check the stage-2 outputs for completeness and internal consistency."""

import numpy as np
import pandas as pd

from potent.validation.crt import OUT, saved_folds


def main():
    saved_folds()  # checks the five CV2 folds against results/crt/fold_checksums.json
    tables = OUT / "tables"
    sites = pd.read_csv(tables / "probability_transfer_sites.csv")
    summary = pd.read_csv(tables / "probability_transfer_summary.csv")
    assert len(sites) == 356 * 18 * 7 and sites.failure.isna().all()
    for _, r in summary.iterrows():
        a = sites[
            (sites.condition == r.condition)
            & np.isclose(sites.value, r.value)
            & (sites.kernel == r.kernel)
        ]
        assert len(a) == 356
        np.testing.assert_allclose(
            (a.baseline_mse - a.augmented_mse).mean(), r.delta_mse, atol=1e-12
        )
    controls = pd.read_csv(tables / "probability_negative_controls.csv")
    assert controls.groupby("control").size().eq(19).all()
    print(
        f"Checked {len(summary)} condition and kernel summaries against {len(sites)} "
        f"source-level results, and {len(controls)} control replicates."
    )


if __name__ == "__main__":
    main()
