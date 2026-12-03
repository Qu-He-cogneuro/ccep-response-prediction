"""Inventory safe numeric archive exports without deserializing Python pickles."""

import csv, hashlib, io, json, zipfile
from pathlib import Path
import numpy as np
from potent.io.matrices import read_ftract


def main():
    archive = Path("data/raw/f-tract_v2112.zip")
    z = zipfile.ZipFile(archive)
    rows = []
    members = []
    regional = []
    for entry in z.infolist():
        n = entry.filename
        if n.startswith("__MACOSX/") or "/." in n or entry.is_dir():
            continue
        if not (
            n.endswith(".csv") or n.endswith(".txt") and n.count("/") == 7 and "/synaptic_" in n
        ):
            continue
        b = z.read(n)
        sha = hashlib.sha256(b).hexdigest()
        parts = n.split("/")
        members.append(dict(member=n, bytes=len(b), sha256=sha, crc32=entry.CRC))
        if not n.endswith(".csv"):
            lines = [line.split("\t") for line in b.decode().splitlines() if line.strip()]
            vals = np.array([float(line[1]) for line in lines])
            regional.append(
                {
                    "member": n,
                    "atlas": parts[4],
                    "age_group": parts[0],
                    "feature": parts[6],
                    "n_regions": len(vals),
                    "finite": int(np.isfinite(vals).sum()),
                    "sha256": sha,
                }
            )
            out = Path("data/interim/ftract2112") / n
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b)
            continue
        m = read_ftract(io.BytesIO(b))
        a = m.values
        rows.append(
            dict(
                dataset="F-TRACT",
                release="2112",
                age_group=parts[0],
                processing="/".join(parts[1:4]),
                atlas=parts[4],
                feature=parts[6],
                n_stimulation=len(m.sources),
                n_receiver=len(m.receivers),
                finite=int(np.isfinite(a).sum()),
                missing=int(np.isnan(a).sum()),
                min=float(np.nanmin(a)) if np.isfinite(a).any() else None,
                max=float(np.nanmax(a)) if np.isfinite(a).any() else None,
                member=n,
                sha256=sha,
            )
        )
        # Keep all numeric matrices: only a small fraction of the archive.
        out = Path("data/interim/ftract2112") / n
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b)
    for name, data in [
        ("archive_inventory.csv", rows),
        ("archive_members.csv", members),
        ("regional_feature_inventory.csv", regional),
    ]:
        with open("data/metadata/" + name, "w") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)
    print(
        json.dumps(
            {
                "numeric_matrices": len(rows),
                "parcellations": sorted({r["atlas"] for r in rows}),
                "features": sorted({r["feature"] for r in rows}),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
