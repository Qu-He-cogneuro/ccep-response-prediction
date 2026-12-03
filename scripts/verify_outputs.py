"""Check that the stage-1 outputs exist and that every JSON table parses."""

import hashlib, json
from pathlib import Path
import pandas as pd


def main():
    required = [
        "docs/data.md",
        "docs/methods.md",
        "docs/results.md",
        "data/metadata/dataset_inventory.csv",
        "data/metadata/provenance.csv",
        "results/tables/current_primary_summary.json",
        "results/tables/current_matched_nulls.csv",
        "results/figures/cortical_surface_coverage.png",
    ]
    for f in required:
        if not Path(f).is_file():
            raise ValueError("Missing output " + f)
    for f in Path("results/tables").glob("*.json"):
        json.loads(
            f.read_text(),
            parse_constant=lambda c: (_ for _ in ()).throw(
                ValueError(f"{f}: invalid JSON constant {c}")
            ),
        )
    metrics = pd.read_csv("results/tables/current_baseline_metrics.csv")
    assert metrics.mse.notna().all()
    assert len(pd.read_csv("results/tables/current_unseen_site.csv")) == 356
    print("Stage-1 outputs present; all JSON tables parse")


if __name__ == "__main__":
    main()
