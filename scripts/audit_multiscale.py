"""Test lexical hierarchy candidates against independent count-conservation evidence."""

from pathlib import Path
import re, json
import numpy as np, pandas as pd


def main():
    root = Path("data/external/ftract2307")
    coarse = root / "Lausanne2008-33"
    labels = (coarse / "Lausanne2008-33.txt").read_text().splitlines()
    n0 = np.loadtxt(coarse / "N_stimulations.txt.gz")
    p0 = np.loadtxt(coarse / "probability.txt.gz")
    rows = []

    def canon(s):
        return s.replace("ctx-lh-", "lh.").replace("ctx-rh-", "rh.")

    lookup = {canon(s): i for i, s in enumerate(labels)}
    for atlas in ["Lausanne2008-60", "Lausanne2008-125", "Lausanne2008-250", "Lausanne2008-500"]:
        d = root / atlas
        fine = (d / (atlas + ".txt")).read_text().splitlines()
        mapping = []
        unknown = []
        for s in fine:
            base = re.sub(r"_\d+$", "", canon(s))
            if base not in lookup:
                unknown.append(s)
            else:
                mapping.append(lookup[base])
        if unknown:
            rows.append(
                {"atlas": atlas, "status": "unmapped", "unmapped_labels": ";".join(unknown)}
            )
            continue
        n = np.loadtxt(d / "N_stimulations.txt.gz")
        p = np.loadtxt(d / "probability.txt.gz")
        mapping = np.array(mapping)
        den = np.zeros_like(n0)
        lo = np.zeros_like(p0)
        unknown_n = np.zeros_like(p0)
        for i in range(len(fine)):
            np.add.at(den, (np.repeat(mapping[i], len(fine)), mapping), n[i])
            np.add.at(
                lo,
                (np.repeat(mapping[i], len(fine)), mapping),
                np.where(np.isfinite(p[i]), p[i] * n[i], 0),
            )
            np.add.at(
                unknown_n,
                (np.repeat(mapping[i], len(fine)), mapping),
                np.where(np.isfinite(p[i]), 0, n[i]),
            )
        target = np.nan_to_num(p0) * n0
        observed = np.isfinite(p0)
        inside = (target >= lo - 1e-5) & (target <= lo + unknown_n + 1e-5)
        rows.append(
            {
                "atlas": atlas,
                "status": "candidate mapping tested, not assumed",
                "unmapped_labels": "",
                "count_equal_pairs": int(np.isclose(den, n0).sum()),
                "total_coarse_pairs": n0.size,
                "max_count_difference": float(np.abs(den - n0).max()),
                "observed_coarse_probability_in_bounds": int((inside & observed).sum()),
                "observed_coarse_probabilities": int(observed.sum()),
                "masked_fine_pair_recordings": float(unknown_n.sum()),
                "exact_probability_transfer_identifiable": bool(
                    np.all(unknown_n == 0) and np.allclose(den, n0)
                ),
            }
        )
    pd.DataFrame(rows).to_csv("results/tables/multiscale_audit.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
