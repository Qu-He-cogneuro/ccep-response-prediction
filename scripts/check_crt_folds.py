"""Check the five saved CV2 folds before the stage-2 analyses use them.

run_current.py writes the folds. The first run of this script saves their SHA-256 checksums to
results/crt/fold_checksums.json; later runs check the files against them. It also checks that
each fold separates stimulation sources and that the five test sets together cover every
observed probability entry exactly once.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from potent.validation.splits import Split

CHECKSUMS = Path("results/crt/fold_checksums.json")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    paths = sorted(Path("data/processed/current_splits").glob("CV2_*.json"))
    assert len(paths) == 5
    if CHECKSUMS.exists():
        saved = json.loads(CHECKSUMS.read_text())
        for p in paths:
            assert sha256(p) == saved[str(p)], p
    else:
        CHECKSUMS.write_text(json.dumps({str(p): sha256(p) for p in paths}, indent=2) + "\n")

    labels = np.load("data/processed/normative_mmp360.npz")["labels"].tolist()
    label_hash = hashlib.sha256(json.dumps([labels, labels]).encode()).hexdigest()
    y = np.loadtxt("data/external/ftract2307/MNI-HCP-MMP1/probability.txt.gz")
    np.fill_diagonal(y, np.nan)
    tested = np.zeros(y.shape, int)
    print("| File | Test sources | Test entries |")
    print("|---|---:|---:|")
    for p in paths:
        split = Split(**json.loads(p.read_text()))
        train, test = split.masks()
        assert split.label_hash == label_hash
        assert not np.any(train & test) and np.array_equal(train | test, np.isfinite(y))
        assert not np.intersect1d(np.where(train.any(1))[0], np.where(test.any(1))[0]).size
        tested += test
        print(f"| {p.name} | {test.any(1).sum()} | {test.sum()} |")
    assert np.array_equal(tested, np.isfinite(y).astype(int))
    print("The five folds match their checksums and split the observed entries by source.")


if __name__ == "__main__":
    main()
