"""Train/test splits of a response matrix (CV0-CV4) and between data sets (CV5, CV6)."""

from dataclasses import dataclass, asdict
import hashlib, json
import numpy as np

NAMES = [
    "CV0_random_edges",
    "CV1_unseen_receiver",
    "CV2_unseen_stimulation_site",
    "CV3_unseen_stimulation_network",
    "CV4_unseen_source_target_network_pair",
    "CV5_historical_release_lockbox",
    "CV6_resolution_transfer",
]


@dataclass(frozen=True)
class Split:
    name: str
    fold: int
    train: tuple
    test: tuple
    shape: tuple
    label_hash: str

    def masks(self):
        a = np.zeros(np.prod(self.shape), bool)
        b = a.copy()
        a[list(self.train)] = True
        b[list(self.test)] = True
        return a.reshape(self.shape), b.reshape(self.shape)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


def make_splits(
    observed,
    name,
    sources,
    receivers,
    seed=20260914,
    n_folds=5,
    source_networks=None,
    target_networks=None,
):
    if name not in NAMES:
        raise ValueError(name)
    if name in NAMES[5:]:
        raise ValueError(
            "Requires separately proven cohort independence / cross-resolution correspondence; disabled"
        )
    mask = np.asarray(observed, bool)
    r, c = np.indices(mask.shape)
    if mask.shape != (len(sources), len(receivers)):
        raise ValueError("Label mismatch")
    ids = np.flatnonzero(mask)
    rng = np.random.default_rng(seed)
    if name == NAMES[0]:
        groups = np.arange(mask.size).reshape(mask.shape)
    elif name == NAMES[1]:
        groups = c
    elif name == NAMES[2]:
        groups = r
    else:
        if source_networks is None or len(source_networks) != mask.shape[0]:
            raise ValueError("Missing verified source network assignments")
        if name == NAMES[3]:
            groups = np.broadcast_to(np.asarray(source_networks)[:, None], mask.shape)
        else:
            if target_networks is None or len(target_networks) != mask.shape[1]:
                raise ValueError("Missing verified target networks")
            groups = np.array(
                [[str(a) + "::" + str(b) for b in target_networks] for a in source_networks]
            )
    unique = np.unique(groups.ravel()[ids])
    rng.shuffle(unique)
    if len(unique) < n_folds:
        raise ValueError("Insufficient independent groups for requested folds")
    digest = hashlib.sha256(json.dumps([list(sources), list(receivers)]).encode()).hexdigest()
    result = []
    for k, held in enumerate(np.array_split(unique, n_folds)):
        test = ids[np.isin(groups.ravel()[ids], held)]
        train = np.setdiff1d(ids, test)
        result.append(
            Split(name, k, tuple(map(int, train)), tuple(map(int, test)), mask.shape, digest)
        )
    return result


@dataclass(frozen=True)
class ExternalSplit:
    """Different input files/shapes; membership is explicit and hash-bound."""

    name: str
    train_data_sha256: str
    test_data_sha256: str
    train_indices: tuple
    test_indices: tuple
    train_shape: tuple
    test_shape: tuple
    evidence: str

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)


def make_external_split(
    name,
    train_observed,
    test_observed,
    train_hash,
    test_hash,
    *,
    evidence,
    train_subject_ids=None,
    test_subject_ids=None,
    train_source_parents=None,
    test_source_parents=None,
    mapping_validated=False
):
    """CV5 requires disjoint identities. CV6 requires validated, source-disjoint mapping.

    Caller provides verifiable provenance in evidence, not merely release dates.
    No eligible empirical object can currently be instantiated for this project.
    """
    if name not in NAMES[5:]:
        raise ValueError("Use make_splits for within-matrix CV")
    if not evidence or any(
        len(h) != 64 or any(c not in "0123456789abcdef" for c in h) for h in [train_hash, test_hash]
    ):
        raise ValueError("Hash-bound data and evidence are required")
    a = np.asarray(train_observed, bool)
    b = np.asarray(test_observed, bool)
    if a.ndim != 2 or b.ndim != 2 or not a.any() or not b.any():
        raise ValueError("Nonempty matrix masks required")
    if name == NAMES[5]:
        if not train_subject_ids or not test_subject_ids:
            raise ValueError("Subject provenance is required")
        if set(train_subject_ids) & set(test_subject_ids):
            raise ValueError("Patient overlap invalidates temporal lockbox")
    else:
        if not mapping_validated or train_source_parents is None or test_source_parents is None:
            raise ValueError("Validated anatomical mapping required")
        if len(train_source_parents) != a.shape[0] or len(test_source_parents) != b.shape[0]:
            raise ValueError("Source mapping shape mismatch")
        x = np.asarray(train_source_parents)[a.any(1)]
        y = np.asarray(test_source_parents)[b.any(1)]
        if set(x) & set(y):
            raise ValueError("Fine/coarse descendants of a test source appear in training")
    return ExternalSplit(
        name,
        train_hash,
        test_hash,
        tuple(map(int, np.flatnonzero(a))),
        tuple(map(int, np.flatnonzero(b))),
        a.shape,
        b.shape,
        evidence,
    )
