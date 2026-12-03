"""Search 345 conventional baseline specifications inside each training fold and keep the best."""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import json, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.exceptions import ConvergenceWarning
from potent.validation.crt import *


def main(name):
    start = time.time()
    x, kd, desc, counts, impl = external()
    y = outcome(name)
    rows = []
    specs = []
    pred = np.full_like(y, np.nan)
    for fold, (train, test) in enumerate(saved_folds()):
        path = OUT / "checkpoints" / f"{name}_baseline_{fold}.json"
        if path.exists():
            data = json.loads(path.read_text())
        else:
            data = []
            for j, spec in enumerate(candidates()):
                losses = []
                failed = None
                t = time.time()
                try:
                    with warnings.catch_warnings(record=True) as ws:
                        warnings.simplefilter("always", ConvergenceWarning)
                        for it, iv in inner_folds(train):
                            losses.extend(site_mse(y[iv], fit_predict(x, y, it, spec, iv)))
                        convergence = sum(issubclass(w.category, ConvergenceWarning) for w in ws)
                    if convergence:
                        failed = f"{convergence} inner fits did not converge"
                except Exception as e:
                    failed = repr(e)
                data.append(
                    dict(
                        spec=spec,
                        inner_mse=float(np.nanmean(losses)) if losses and not failed else None,
                        failure=failed,
                        seconds=time.time() - t,
                    )
                )
                if j % 30 == 0:
                    print(
                        name,
                        "fold",
                        fold,
                        "candidate",
                        j,
                        "elapsed",
                        round(time.time() - start),
                        flush=True,
                    )
            path.write_text(json.dumps(data, indent=2))
        valid = [d for d in data if d["inner_mse"] is not None]
        best = min(valid, key=lambda d: d["inner_mse"])
        specs.append(best["spec"])
        groups = {d["spec"]["key"].rsplit("_", 1)[0] for d in valid}
        for group in sorted(groups):
            chosen = min(
                [d for d in valid if d["spec"]["key"].rsplit("_", 1)[0] == group],
                key=lambda d: d["inner_mse"],
            )
            p = fit_predict(x, y, train, chosen["spec"], test)
            if chosen is best:
                pred[test] = p
            for j, q in enumerate(test):
                m = np.isfinite(y[q])
                yy = y[q, m]
                pp = p[j, m]
                rows.append(
                    dict(
                        outcome=name,
                        fold=fold,
                        source=int(q),
                        family=group,
                        spec=json.dumps(chosen["spec"]),
                        n_test=int(m.sum()),
                        mse=float(np.mean((yy - pp) ** 2)) if m.any() else np.nan,
                        mean_observed=float(np.mean(yy)) if m.any() else np.nan,
                        mean_predicted=float(np.mean(pp)) if m.any() else np.nan,
                    )
                )
        # Explicit best prediction, independent of object identity after deserialization.
        pred[test] = fit_predict(x, y, train, best["spec"], test)
        print("SELECTED", name, fold, best, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "tables" / f"{name}_baseline_comparison.csv", index=False)
    (OUT / "tables" / f"{name}_bstar.json").write_text(json.dumps(specs, indent=2))
    np.savez_compressed(OUT / "checkpoints" / f"{name}_baseline_predictions.npz", prediction=pred)


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "probability")
