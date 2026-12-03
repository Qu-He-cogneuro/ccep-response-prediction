"""Response transfer under spatial, connectomic and joint exclusions, with one checkpoint per
fold and condition.

    python scripts/run_crt_transfer.py probability 8    # outcome, number of worker processes
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, time, pickle
import numpy as np, pandas as pd
from potent.validation.crt import *


def conditions():
    return (
        [("spatial", b) for b in [0, 10, 20, 30, 40, 50, 60]]
        + [(k, f) for k in ["FC", "SC"] for f in [0.05, 0.1, 0.2, 0.3, 0.5]]
        + [("joint", 0)]
    )


def evaluate(name, fold, train, test, spec, x, kd, desc, bank, condition):
    kind, value = condition
    key = f"{name}_{fold}_{kind}_{value}"
    path = OUT / "checkpoints" / (key + ".pkl")
    if path.exists():
        return pickle.loads(path.read_bytes())
    y = outcome(name)
    rows = []
    start = time.time()
    cache0 = None
    choices0 = None
    for q in test:
        ids = allowed(train, q, condition, kd)
        ids = ids[np.isfinite(y[ids]).any(1)]
        if len(ids) < 6:
            rows.append(
                dict(
                    outcome=name,
                    fold=fold,
                    source=int(q),
                    condition=kind,
                    value=value,
                    kernel="selected",
                    n_train=len(ids),
                    n_test=int(np.isfinite(y[q]).sum()),
                    failure="Fewer than six supported training sources",
                )
            )
            continue
        if kind == "spatial" and value == 0 and cache0 is not None:
            cache = cache0
        else:
            cache = prep(x, y, ids, spec, desc)
        if kind == "spatial" and value == 0:
            cache0 = cache
        choices = (
            choices0
            if kind == "spatial" and value == 0 and choices0 is not None
            else choose_transfer(cache, y, bank)
        )
        if kind == "spatial" and value == 0:
            choices0 = choices
        for family, choice in choices.items():
            p = predict_transfer(cache, [q], bank, choice)[0]
            m = np.isfinite(y[q])
            bp = cache["bp"][q]
            rows.append(
                dict(
                    outcome=name,
                    fold=fold,
                    source=int(q),
                    condition=kind,
                    value=value,
                    kernel=family,
                    choice=choice[0],
                    shrinkage=choice[1],
                    n_train=len(ids),
                    n_test=int(m.sum()),
                    baseline_mse=float(site_mse(y[q : q + 1], bp[None])[0]),
                    augmented_mse=float(site_mse(y[q : q + 1], p[None])[0]),
                    mean_observed=float(np.nanmean(y[q])) if m.any() else np.nan,
                    mean_baseline=float(np.mean(bp[m])) if m.any() else np.nan,
                    mean_augmented=float(np.mean(p[m])) if m.any() else np.nan,
                    failure=None,
                )
            )
        if (
            kind == "spatial"
            and value == 0
            and not (OUT / "checkpoints" / f"{name}_cache_{fold}.pkl").exists()
        ):
            (OUT / "checkpoints" / f"{name}_cache_{fold}.pkl").write_bytes(pickle.dumps(cache))
    result = dict(rows=rows, seconds=time.time() - start, condition=condition, fold=fold)
    path.write_bytes(pickle.dumps(result))
    print("BUFFER", name, fold, condition, round(result["seconds"], 1), flush=True)
    return result


def worker_init():
    global WORK_X, WORK_KD, WORK_DESC, WORK_BANK
    WORK_X, WORK_KD, WORK_DESC, _, _ = external()
    WORK_BANK = kernel_bank(WORK_KD)
    WORK_BANK["response:external"] = None


def worker_job(args):
    name, f, tr, te, spec, condition = args
    return evaluate(name, f, tr, te, spec, WORK_X, WORK_KD, WORK_DESC, WORK_BANK, condition)


def main(name, workers=4):
    from concurrent.futures import ProcessPoolExecutor

    x, kd, desc, counts, impl = external()
    bank = kernel_bank(kd)
    bank["response:external"] = None
    specs = json.loads((OUT / "tables" / f"{name}_bstar.json").read_text())
    jobs = []
    with ProcessPoolExecutor(max_workers=workers, initializer=worker_init) as pool:
        for f, (tr, te) in enumerate(saved_folds()):
            for condition in conditions():
                jobs.append(pool.submit(worker_job, (name, f, tr, te, specs[f], condition)))
        result = [j.result() for j in jobs]
    rows = [r for c in result for r in c["rows"]]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tables" / f"{name}_transfer_sites.csv", index=False)
    summaries = []
    rng = np.random.default_rng(SEED)
    for (kind, val, kernel), g in df.groupby(["condition", "value", "kernel"]):
        g = g.dropna(subset=["baseline_mse", "augmented_mse"])
        delta = g.baseline_mse - g.augmented_mse
        boot = (
            [rng.choice(delta, len(delta), replace=True).mean() for _ in range(1000)]
            if len(delta)
            else [np.nan]
        )
        summaries.append(
            dict(
                outcome=name,
                condition=kind,
                value=val,
                kernel=kernel,
                n_sources=len(g),
                n_train_mean=g.n_train.mean(),
                n_train_min=g.n_train.min(),
                baseline_mse=g.baseline_mse.mean(),
                augmented_mse=g.augmented_mse.mean(),
                delta_mse=delta.mean(),
                relative_reduction=delta.mean() / g.baseline_mse.mean(),
                edge_baseline_mse=(
                    np.average(g.baseline_mse, weights=g.n_test) if len(g) else np.nan
                ),
                edge_augmented_mse=(
                    np.average(g.augmented_mse, weights=g.n_test) if len(g) else np.nan
                ),
                ci_low=np.quantile(boot, 0.025),
                ci_high=np.quantile(boot, 0.975),
            )
        )
    pd.DataFrame(summaries).to_csv(OUT / "tables" / f"{name}_transfer_summary.csv", index=False)


if __name__ == "__main__":
    import sys

    main(
        sys.argv[1] if len(sys.argv) > 1 else "probability",
        int(sys.argv[2]) if len(sys.argv) > 2 else 4,
    )
