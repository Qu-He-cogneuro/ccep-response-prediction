"""Align independent MICA and surface geometry to F-TRACT by explicit parcel names."""

from pathlib import Path
import json
import nibabel as nib
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from potent.io.matrices import Matrix
from potent.baselines.communication import features


def main():
    root = Path("data/external/mica")
    lookup = pd.read_csv(root / "parcellations/lut/lut_glasser-360_mics.csv")
    names = tuple(
        ("L_" if r.side.strip() == "left" else "R_") + str(r.label).strip()
        for r in lookup.itertuples()
        if str(r.label).strip() != "medial wall"
    )
    target = tuple(
        (Path("data/external/ftract2307/MNI-HCP-MMP1/MNI-HCP-MMP1.txt")).read_text().splitlines()
    )
    if len(names) != 360 or set(names) != set(target):
        raise ValueError("Unresolved HCP-MMP label mismatch")
    keep = np.r_[np.arange(15, 195), np.arange(196, 376)]
    sc = []
    fc = []
    subject_ids = []
    for p in sorted(root.rglob("*desc-sc.txt")):
        f = next(p.parent.parent.glob("func/*desc-fc.txt"))
        a = np.loadtxt(p, delimiter=",")
        b = np.loadtxt(f, delimiter=",")
        if a.shape != (376, 376) or b.shape != (376, 376):
            raise ValueError("Unexpected native matrix size")
        if np.count_nonzero(np.tril(a, -1)) or np.count_nonzero(np.tril(b, -1)):
            raise ValueError("Expected upper triangular storage")
        a = np.triu(a, 1)
        a = a + a.T
        b = np.triu(b, 1)
        b = b + b.T
        a = a[np.ix_(keep, keep)]
        b = b[np.ix_(keep, keep)]
        sc.append(Matrix(a, names, names).aligned(target, target).values)
        fc.append(Matrix(b, names, names).aligned(target, target).values)
        subject_ids.append(p.name.split("_")[0])
    if len(sc) != 50 or len(set(subject_ids)) != 50:
        raise ValueError("Expected 50 unique subjects")
    sc = np.asarray(sc)
    fc = np.asarray(fc)
    frequency = (sc > 0).mean(0)
    group = np.mean(np.log1p(sc), axis=0)
    group[frequency < 0.5] = 0.0
    np.fill_diagonal(group, 0)
    group /= group.max()
    groupfc = np.tanh(np.arctanh(np.clip(fc, -0.999999, 0.999999)).mean(0))
    np.fill_diagonal(groupfc, 0)
    coords = {}
    surface_records = []
    for h in ["L", "R"]:
        surface = nib.load(root / f"surfaces/fsLR-32k.{h}.midthickness.surf.gii")
        vertices = surface.darrays[0].data
        lab = nib.load(root / f"parcellations/glasser-360_conte69_{h.lower()}h.label.gii")
        labels = lab.darrays[0].data
        for key, name in lab.labeltable.get_labels_as_dict().items():
            if key:
                coords[name.removesuffix("_ROI")] = vertices[labels == key].mean(0)
    if set(coords) != set(target):
        raise ValueError("Surface labels mismatch")
    xyz = np.array([coords[t] for t in target])
    distance = cdist(xyz, xyz)
    pd.DataFrame(
        {
            "parcel": target,
            "x": xyz[:, 0],
            "y": xyz[:, 1],
            "z": xyz[:, 2],
            "coordinate_system": "micapipe fsLR32k midthickness template; mm",
        }
    ).to_csv("data/metadata/atlas_coordinates.csv", index=False)
    pd.DataFrame(
        {
            "ftract_label": target,
            "mica_cortical_index": [names.index(t) for t in target],
            "mica_original_index": [int(keep[names.index(t)]) for t in target],
        }
    ).to_csv("data/metadata/atlas_mapping.csv", index=False)
    f = features(group, distance, groupfc)
    f["SC"] = np.log1p(group)
    f["SC_frequency"] = frequency
    np.savez_compressed(
        "data/processed/normative_mmp360.npz",
        labels=np.array(target),
        coordinates=xyz,
        sc=group,
        fc=groupfc,
        distance=distance,
        **{"feature_" + k: v for k, v in f.items()},
    )
    Path("results/tables/normative_status.json").write_text(
        json.dumps(
            {
                "subjects": subject_ids,
                "n_subjects": 50,
                "SC_consensus": "mean log1p individual weights; frequency >=0.5; normalized maximum to 1",
                "FC": "Fisher-z average of symmetrized subject matrices",
                "space": "360 cortex only; subcortical nodes and medial walls explicitly excluded",
                "ED": "independent template midthickness centroid Euclidean distance in mm",
                "SC_density": float(np.count_nonzero(group) / (360 * 359)),
                "exact_implementation_of_Seguin": False,
            },
            indent=2,
        )
    )
    print(
        "Aligned 50 SC/FC datasets and independent surface coordinates; SC density",
        np.count_nonzero(group) / (360 * 359),
    )


if __name__ == "__main__":
    main()
