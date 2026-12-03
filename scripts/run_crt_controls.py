"""Negative controls for response transfer: 19 replacements of the training residuals per control.

N1 draws residual fields from the flexible spatial sampler; N2 relabels sources within distance
strata; N3 and N4 take residual rows from the most SC- or FC-similar training sources; N5 from
sources with similar coverage; N6 uses smooth fields of matched rank. Every replicate reruns
the inner selection of the transfer kernel. No p-values are computed from them.
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
import copy, pickle, json, time
import numpy as np, pandas as pd
from potent.validation.crt import *
from potent.simulation.crt_surrogates import FlexibleSpatialSurrogate


def main():
    start = time.time()
    x, kd, desc, counts, impl = external()
    y = outcome("probability")
    bank = kernel_bank(kd)
    bank["response:external"] = None
    contexts = []
    for f, (tr, te) in enumerate(saved_folds()):
        cache = pickle.loads((OUT / "checkpoints" / f"probability_cache_{f}.pkl").read_bytes())
        ss = [FlexibleSpatialSurrogate(cache["res"], tr, kd["geo"], counts, impl)] + [
            FlexibleSpatialSurrogate(c["res"], c["train"], kd["geo"], counts, impl)
            for c in cache["inner"]
        ]
        contexts.append((cache, ss, tr, te))
    rows = []
    for rep in range(19):
        path = OUT / "checkpoints" / f"controls_{rep:02d}.json"
        if path.exists():
            rows.extend(json.loads(path.read_text()))
            continue
        rr = []
        for control in ["N1", "N2", "N3", "N4", "N5", "N6"]:
            deltas = []
            for f, (original, ss, tr, te) in enumerate(contexts):
                rng = np.random.default_rng(SEED + rep * 1000 + f * 10 + int(control[1:]))
                cache = copy.copy(original)
                cache["inner"] = [copy.copy(c) for c in original["inner"]]
                cache["res"] = ss[0].control(rng, control, kd)
                cache["response"] = response_kernel(cache["res"], tr, desc)
                for c, sampler in zip(cache["inner"], ss[1:]):
                    c["res"] = sampler.control(rng, control, kd)
                    c["response"] = response_kernel(c["res"], c["train"], desc)
                choice = choose_transfer(cache, y, bank)["selected"]
                p = predict_transfer(cache, te, bank, choice)
                deltas.extend(site_mse(y[te], cache["bp"][te]) - site_mse(y[te], p))
            rr.append(dict(replicate=rep, control=control, delta_mse=float(np.nanmean(deltas))))
        path.write_text(json.dumps(rr))
        rows.extend(rr)
        print("Completed controls", rep, round(time.time() - start), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "tables" / "probability_negative_controls.csv", index=False)


if __name__ == "__main__":
    main()
