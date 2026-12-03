"""Calibrate a spatial residual sampler on the training residuals of outer fold 0.

Draws 199 residual fields and compares their directed variograms and stratified variances with
those of the training residuals (potent.simulation.crt_surrogates.calibration).

    python scripts/check_crt_surrogates.py {separable,mask_aware,flexible,conditional}

Writes results/crt/tables/probability_sampler_calibration_<sampler>.json.
"""

import json
import pickle
import sys
import time

import numpy as np

from potent.simulation.crt_surrogates import (
    ConditionalSpatialSurrogate,
    FlexibleSpatialSurrogate,
    MaskAwareSpatialSurrogate,
    SpatialSurrogate,
    calibration,
    diagnostics,
)
from potent.validation.crt import OUT, SEED, external

SAMPLERS = {
    "separable": SpatialSurrogate,
    "mask_aware": MaskAwareSpatialSurrogate,
    "flexible": FlexibleSpatialSurrogate,
    "conditional": ConditionalSpatialSurrogate,
}


def main(name):
    x, kd, desc, counts, impl = external()
    cache = pickle.loads((OUT / "checkpoints" / "probability_cache_0.pkl").read_bytes())
    kwargs = {}
    if name == "conditional":
        kwargs["coordinates"] = np.load("data/processed/normative_mmp360.npz")["coordinates"]
    sampler = SAMPLERS[name](cache["res"], cache["train"], kd["geo"], counts, impl, **kwargs)
    rng = np.random.default_rng(SEED)
    start = time.time()
    draws = []
    for k in range(199):
        draws.append(diagnostics(sampler.draw(rng), kd["geo"], sampler.groups))
        if k % 25 == 0:
            print("draw", k, round(time.time() - start), flush=True)
    report = dict(
        source_fit=sampler.source_fit,
        receiver_fit=sampler.receiver_fit,
        diagnostics=calibration(sampler.empirical, draws),
        seconds=time.time() - start,
    )
    path = OUT / "tables" / f"probability_sampler_calibration_{name}.json"
    path.write_text(json.dumps(report, indent=2))
    print({k: v["fraction_inside"] for k, v in report["diagnostics"].items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "flexible")
