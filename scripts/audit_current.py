import json
from pathlib import Path
import numpy as np, pandas as pd


def main():
    rows = []
    quality = []
    for d in sorted(Path("data/external/ftract2307").iterdir()):
        if not d.is_dir():
            continue
        labels = (d / (d.name + ".txt")).read_text().splitlines()
        labels = [s.strip() for s in labels if s.strip()]
        for p in sorted(d.glob("*.txt.gz")):
            a = np.loadtxt(p)
            if a.shape != (len(labels), len(labels)):
                raise ValueError(f"{p}: label dimensions disagree")
            rows.append(
                {
                    "dataset": "F-TRACT",
                    "release": "P_11_v2307",
                    "atlas": d.name,
                    "feature": p.name,
                    "sources": len(labels),
                    "receivers": len(labels),
                    "finite": int(np.isfinite(a).sum()),
                    "missing": int(np.isnan(a).sum()),
                    "min": float(np.nanmin(a)) if np.isfinite(a).any() else None,
                    "max": float(np.nanmax(a)) if np.isfinite(a).any() else None,
                    "file": str(p),
                }
            )
        y = np.loadtxt(d / "probability.txt.gz")
        n = np.loadtxt(d / "N_stimulations.txt.gz")
        i = np.loadtxt(d / "N_implantations.txt.gz")
        mask = np.isfinite(y)
        off = ~np.eye(len(y), dtype=bool)
        quality.append(
            {
                "atlas": d.name,
                "parcels": len(y),
                "observed_offdiag": int((mask & off).sum()),
                "offdiag_coverage": float(mask[off].mean()),
                "sources_any": int((mask & off).any(1).sum()),
                "count_total_pair_recordings": int(n.sum()),
                "max_implantations_per_pair": int(i.max()),
                "mask_equals_N_gt10": bool(np.array_equal(mask, n > 10)),
                "mask_equals_N_ge10": bool(np.array_equal(mask, n >= 10)),
                "finite_below10": int((mask & (n < 10)).sum()),
                "missing_with_ge10": int((~mask & (n >= 10)).sum()),
            }
        )
    pd.DataFrame(rows).to_csv("data/metadata/current_file_inventory.csv", index=False)
    pd.DataFrame(quality).to_csv("results/tables/current_coverage.csv", index=False)
    print(pd.DataFrame(quality).to_string(index=False))


if __name__ == "__main__":
    main()
