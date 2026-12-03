"""Summary tables and figures of the stage-2 analyses (results/crt/tables and results/crt/figures)."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from potent.validation.crt import OUT, outcome, source_weights  # noqa: E402

SAMPLERS = ["separable", "mask_aware", "flexible", "conditional"]


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / "figures" / name, dpi=180)
    plt.close(fig)


def main():
    tables = OUT / "tables"
    s = pd.read_csv(tables / "probability_transfer_summary.csv")
    sites = pd.read_csv(tables / "probability_transfer_sites.csv")
    base = pd.read_csv(tables / "probability_baseline_comparison.csv")

    def get(kind, value, kernel="selected"):
        rows = s[(s.condition == kind) & np.isclose(s.value, value) & (s.kernel == kernel)]
        return rows.iloc[0]

    zero, b30, b60, joint = (
        get("spatial", 0),
        get("spatial", 30),
        get("spatial", 60),
        get("joint", 0),
    )
    assert len(sites) == 356 * 18 * 7 and sites.failure.isna().all()

    # Held-out calibration of the selected baseline, with equal weight per source (descriptive).
    y = outcome("probability")
    p = np.load(OUT / "checkpoints" / "probability_baseline_predictions.npz")["prediction"]
    m = np.isfinite(y) & np.isfinite(p)
    w = source_weights(m)
    w /= w.sum()
    xx, yy = p[m], y[m]
    xm, ym = w @ xx, w @ yy
    slope = np.sum(w * (xx - xm) * (yy - ym)) / np.sum(w * (xx - xm) ** 2)
    cal = dict(
        equal_source_mse=float(w @ ((xx - yy) ** 2)),
        mean_bias=float(xm - ym),
        slope=float(slope),
        intercept=float(ym - slope * xm),
        outside_0_1_weight=float(w @ ((xx < 0) | (xx > 1))),
    )
    (tables / "probability_prediction_calibration.json").write_text(json.dumps(cal, indent=2))
    cal_rows = []
    bins = pd.qcut(xx, 10, labels=False, duplicates="drop")
    for b in np.unique(bins):
        q = bins == b
        cal_rows.append(
            dict(
                bin=int(b),
                predicted=float(np.average(xx[q], weights=w[q])),
                observed=float(np.average(yy[q], weights=w[q])),
                n_edges=int(q.sum()),
            )
        )
    pd.DataFrame(cal_rows).to_csv(tables / "probability_calibration_bins.csv", index=False)

    # Mean held-out error of the best specification of each baseline family.
    bc = base.groupby("family", as_index=False).agg(
        equal_source_mse=("mse", "mean"),
        mean_observed=("mean_observed", "mean"),
        mean_predicted=("mean_predicted", "mean"),
    )
    bc["mean_bias"] = bc.mean_predicted - bc.mean_observed
    bc.to_csv(tables / "probability_baseline_family_summary.csv", index=False)

    fs = (
        sites.groupby(["fold", "condition", "value", "kernel"])
        .apply(
            lambda a: pd.Series(
                dict(
                    n_sources=len(a),
                    equal_source_delta=(a.baseline_mse - a.augmented_mse).mean(),
                    edge_delta=np.average(a.baseline_mse - a.augmented_mse, weights=a.n_test),
                )
            ),
            include_groups=False,
        )
        .reset_index()
    )
    fs.to_csv(tables / "probability_transfer_fold_metrics.csv", index=False)

    failures = []
    for f in range(5):
        candidates = json.loads(
            (OUT / "checkpoints" / f"probability_baseline_{f}.json").read_text()
        )
        failures.extend(dict(fold=f, **c) for c in candidates if c["failure"])
    (tables / "baseline_search_failures.json").write_text(json.dumps(failures, indent=2))

    pilot = json.loads(Path("results/tables/current_primary_summary.json").read_text())
    pilot_rel = pilot["mean_site_mse_improvement"] / pilot["mean_site_baseline_mse"]
    fig, ax = plt.subplots(figsize=(7, 4))
    gains = [pilot_rel, get("spatial", 0, "geo").relative_reduction, zero.relative_reduction]
    ax.bar(["Stage-1 pilot", "B* + geographic", "B* + inner-selected"], 100 * np.array(gains))
    ax.set(
        ylabel="Equal-source MSE reduction (%)",
        title="A. Transfer gain against a stronger baseline",
    )
    save(fig, "A_baseline.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    for k in ["geo", "selected"]:
        a = s[(s.condition == "spatial") & (s.kernel == k)].sort_values("value")
        ax.plot(a.value, a.delta_mse, "o-", label=k)
        ax.fill_between(a.value, a.ci_low, a.ci_high, alpha=0.15)
    ax.axhline(0, color="k", lw=0.8)
    ax.set(
        xlabel="Spatial exclusion radius (mm)",
        ylabel="Equal-source ΔMSE",
        title="B. Transfer gain as nearby training sources are excluded",
    )
    ax.legend()
    save(fig, "B_buffers.png")

    controls = pd.read_csv(tables / "probability_negative_controls.csv")
    ct = controls.groupby("control", as_index=False).agg(
        n=("delta_mse", "size"),
        mean_delta=("delta_mse", "mean"),
        min_delta=("delta_mse", "min"),
        max_delta=("delta_mse", "max"),
    )
    ct.to_csv(tables / "probability_negative_control_summary.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(controls[controls.control == "N1"].delta_mse, bins=10, label="19 spatial replacements")
    ax.axvline(zero.delta_mse, color="r", label="Observed")
    ax.set(
        xlabel="Equal-source ΔMSE",
        ylabel="Replacements",
        title="C. Spatially sampled training residuals (uncalibrated)",
    )
    ax.legend()
    save(fig, "C_spatial_controls.png")

    compare = [
        ("No exclusion", zero),
        ("30 mm", b30),
        ("60 mm", b60),
        ("FC top 50%", get("FC", 0.5)),
        ("SC top 50%", get("SC", 0.5)),
        ("Joint", joint),
    ]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([a for a, _ in compare], [b.relative_reduction * 100 for _, b in compare])
    ax.axhline(0, color="k", lw=0.8)
    ax.set(
        ylabel="Equal-source MSE reduction (%)", title="D. Adversarial training-source exclusions"
    )
    save(fig, "D_adversarial.png")

    a = s[(s.condition == "spatial") & (s.value == 0)]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(a.kernel, a.relative_reduction * 100)
    ax.set(
        ylabel="Equal-source MSE reduction (%)", title="E. Separately inner-tuned transfer kernels"
    )
    save(fig, "E_kernels.png")

    rows = []
    for name in SAMPLERS:
        d = json.loads((tables / f"probability_sampler_calibration_{name}.json").read_text())
        for key, val in d["diagnostics"].items():
            rows.append(
                dict(
                    sampler=name,
                    diagnostic=key,
                    fraction_inside=val["fraction_inside"],
                    passed=val["passed"],
                    n_draws=199,
                    training_fold=0,
                )
            )
    dev = pd.DataFrame(rows)
    dev.to_csv(tables / "sampler_calibration_summary.csv", index=False)
    a = dev.pivot(index="diagnostic", columns="sampler", values="fraction_inside")[SAMPLERS]
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(a.values, vmin=0, vmax=1, cmap="RdYlGn", aspect="auto")
    ax.set_xticks(range(len(SAMPLERS)), [c.replace("_", " ") for c in a.columns])
    ax.set_yticks(range(len(a)), a.index)
    ax.set_title("Sampler calibration on training fold 0 (criterion: 0.90)")
    fig.colorbar(im, ax=ax, label="Fraction inside 95% Monte Carlo envelope")
    save(fig, "sampler_calibration.png")

    d = json.loads((tables / "probability_sampler_calibration_flexible.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    centres = np.array([5, 15, 25, 35, 50, 70, 90, 115, 165])
    for ax, key in zip(axes, ["source_variogram", "receiver_variogram"]):
        v = d["diagnostics"][key]
        ax.fill_between(centres, v["lower"], v["upper"], alpha=0.3, label="95% sampler envelope")
        ax.plot(centres, v["observed"], "o-", label="Training residuals")
        ax.set(
            xlabel="Pair distance bin centre (mm)",
            ylabel="Semivariance",
            title=key.replace("_", " "),
        )
    axes[0].legend(fontsize=8)
    fig.suptitle("Flexible sampler: variograms on training fold 0")
    save(fig, "sampler_variograms_flexible.png")

    fig, ax = plt.subplots(figsize=(4, 4))
    q = pd.DataFrame(cal_rows)
    ax.plot(q.predicted, q.observed, "o-")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set(
        xlabel="Predicted probability",
        ylabel="Observed probability",
        title="B* held-out calibration",
    )
    save(fig, "baseline_calibration.png")
    print(
        f"B*: equal-source MSE {zero.baseline_mse:.7f}; with transfer {zero.augmented_mse:.7f} "
        f"({100 * zero.relative_reduction:.2f}% lower). {len(failures)} candidate fits did not converge."
    )


if __name__ == "__main__":
    main()
