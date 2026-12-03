"""Render F-TRACT source coverage on independent labelled cortical surfaces."""

from pathlib import Path
import numpy as np, pandas as pd, nibabel as nib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def main():
    table = pd.read_csv("results/tables/current_source_coverage.csv").set_index("source")
    root = Path("data/external/mica")
    fig = plt.figure(figsize=(12, 5))
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(0, 1)
    for i, h in enumerate(["L", "R"]):
        surf = nib.load(root / f"surfaces/fsLR-32k.{h}.midthickness.surf.gii")
        v = surf.darrays[0].data
        faces = surf.darrays[1].data
        atlas = nib.load(root / f"parcellations/glasser-360_conte69_{h.lower()}h.label.gii")
        keys = atlas.darrays[0].data
        values = np.full(len(keys), np.nan)
        for k, label in atlas.labeltable.get_labels_as_dict().items():
            if k:
                values[keys == k] = table.loc[label.removesuffix("_ROI"), "coverage"]
        face_value = values[faces[:, 0]]
        colors = cmap(norm(np.nan_to_num(face_value)))
        colors[~np.isfinite(face_value)] = (0.7, 0.7, 0.7, 1)
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        poly = Poly3DCollection(v[faces], facecolors=colors, edgecolors="none")
        ax.add_collection3d(poly)
        ax.set_xlim(v[:, 0].min(), v[:, 0].max())
        ax.set_ylim(v[:, 1].min(), v[:, 1].max())
        ax.set_zlim(v[:, 2].min(), v[:, 2].max())
        ax.set_box_aspect(np.ptp(v, axis=0))
        ax.view_init(elev=0, azim=180 if h == "L" else 0)
        ax.set_axis_off()
        ax.set_title(f"{h} lateral cortex")
    fig.suptitle(
        "F-TRACT P_11_v2307 — stimulation-site response coverage\nFraction of all 360 receivers; diagonal excluded as missing",
        fontsize=12,
    )
    bar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=fig.axes, shrink=0.6, pad=0.01
    )
    bar.set_label("Available receiver fraction")
    fig.savefig("results/figures/cortical_surface_coverage.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
