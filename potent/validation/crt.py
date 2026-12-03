"""Response transfer to held-out stimulation sources: baselines, exclusions and kernels.

Every function that uses responses receives an explicit set of training sources. The
external features and kernel geometry (MICA connectomes, template coordinates) contain no
stimulation responses.
"""

from pathlib import Path
import hashlib, json, time, warnings
import numpy as np
from scipy.linalg import solve
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold

ROOT = Path("data/external/ftract2307/MNI-HCP-MMP1")
OUT = Path("results/crt")
SEED = 20260915


def outcome(name):
    y = np.loadtxt(
        ROOT / ("probability.txt.gz" if name == "probability" else name + "__median.txt.gz")
    )
    np.fill_diagonal(y, np.nan)
    return y


def saved_folds():
    """The five CV2 folds saved by run_current.py, checked against results/crt/fold_checksums.json."""
    checksums = json.loads((OUT / "fold_checksums.json").read_text())
    ans = []
    for p in sorted(Path("data/processed/current_splits").glob("CV2_*.json")):
        assert hashlib.sha256(p.read_bytes()).hexdigest() == checksums[str(p)], p
        d = json.loads(p.read_text())
        n = d["shape"][1]
        ans.append((np.unique(np.array(d["train"]) // n), np.unique(np.array(d["test"]) // n)))
    return ans


def inner_folds(ids):
    ids = np.asarray(ids)
    if len(ids) < 6:
        raise ValueError("Fewer than six training sources")
    return [(ids[a], ids[b]) for a, b in KFold(3, shuffle=True, random_state=SEED).split(ids)]


def correlation_distance(a):
    a = np.nan_to_num(a)
    a = a - a.mean(1, keepdims=True)
    a = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)
    return np.maximum(0, 1 - np.clip(a @ a.T, -1, 1))


def external():
    z = dict(np.load("data/processed/normative_mmp360.npz"))
    d = z["distance"]
    n = len(d)
    raw = np.stack(
        [z["feature_" + k] for k in ["SC", "FC", "SPE", "NE", "SI", "CMY", "DE"]], axis=-1
    )
    # Fixed knots depend on physical units, not response values or test statistics.
    spline = SplineTransformer(
        knots=np.array([0, 20, 40, 60, 80, 120, 180])[:, None], degree=3, include_bias=False
    ).fit(np.array([[0.0], [180.0]]))
    bases = {
        "log": np.stack([d, np.log1p(d)], -1),
        "spline": spline.transform(d.reshape(-1, 1)).reshape(n, n, -1),
        "rbf": np.exp(-(((d[..., None] - np.array([0, 15, 30, 50, 75, 100, 140, 180])) / 20) ** 2)),
    }
    x = {}
    counts = np.loadtxt(ROOT / "N_stimulations.txt.gz")
    impl = np.loadtxt(ROOT / "N_implantations.txt.gz")
    coords = z["coordinates"] / 100
    geo = np.concatenate(
        [
            np.broadcast_to(coords[:, None, :], (n, n, 3)),
            np.broadcast_to(coords[None, :, :], (n, n, 3)),
        ],
        -1,
    )
    for basis, a in bases.items():
        x["B0_" + basis] = a
        x["B1_" + basis] = np.concatenate([a, raw[..., :2]], -1)
        x["B2_" + basis] = np.concatenate([a, raw], -1)
        nonlinear = np.concatenate(
            [
                np.sign(raw) * np.log1p(np.abs(raw)),
                raw[..., :2] ** 2,
                raw[..., 0:1] * raw[..., 1:2],
                raw[..., :2] * np.log1p(d)[..., None],
            ],
            -1,
        )
        x["B3_" + basis] = np.concatenate([a, raw, nonlinear], -1)
        x["B3_sampling_" + basis] = np.concatenate(
            [x["B3_" + basis], geo, geo**2, np.log1p(counts)[..., None], np.log1p(impl)[..., None]],
            -1,
        )
    comm = raw[..., 2:].transpose(0, 2, 1).reshape(n, -1)
    comm = (comm - np.nanmean(comm, axis=0)) / np.maximum(np.nanstd(comm, axis=0), 1e-8)
    kd = {
        "geo": d,
        "SC": correlation_distance(z["sc"]),
        "FC": correlation_distance(z["fc"]),
        "comm": correlation_distance(comm),
    }
    # Source descriptors known even for an entirely unseen stimulation source.
    desc = np.concatenate([coords, z["sc"], z["fc"]], 1)
    return x, kd, desc, counts, impl


def candidates():
    ans = []
    for group in ["B0", "B1", "B2", "B3", "B3_sampling"]:
        for basis in ["log", "spline", "rbf"]:
            key = group + "_" + basis
            for alpha in [0.01, 0.1, 1, 10, 100, 1000]:
                ans.append(dict(key=key, model="ridge", alpha=alpha))
            for ratio in [0.1, 0.5, 1.0]:
                for alpha in [0.00001, 0.0001, 0.001, 0.01, 0.1]:
                    ans.append(dict(key=key, model="elastic", alpha=alpha, l1_ratio=ratio))
        for leaf in [7, 15, 31]:
            for reg in [1.0, 10.0]:
                ans.append(dict(key=group + "_log", model="boost", leaves=leaf, alpha=reg))
    return ans


def source_weights(mask):
    return (
        np.broadcast_to((1 / np.maximum(mask.sum(1), 1))[:, None], mask.shape)[mask]
        * mask.sum()
        / max(mask.any(1).sum(), 1)
    )


def fit_predict(x, y, train, spec, query=None):
    """Fit only supplied rows. Returns predictions for all requested source rows."""
    a = x[spec["key"]]
    yt = y[train]
    mask = np.isfinite(yt)
    xx = a[train][mask]
    yy = yt[mask]
    if not len(yy):
        raise ValueError("No supported training responses")
    if spec["model"] == "ridge":
        model = Ridge(alpha=spec["alpha"])
    elif spec["model"] == "elastic":
        model = ElasticNet(alpha=spec["alpha"], l1_ratio=spec["l1_ratio"], max_iter=4000, tol=1e-4)
    else:
        model = HistGradientBoostingRegressor(
            max_iter=100,
            max_leaf_nodes=spec["leaves"],
            l2_regularization=spec["alpha"],
            learning_rate=0.08,
            early_stopping=False,
            random_state=SEED,
        )
    pipe = make_pipeline(SimpleImputer(keep_empty_features=True), StandardScaler(), model)
    pipe.fit(xx, yy, **{pipe.steps[-1][0] + "__sample_weight": source_weights(mask)})
    q = np.arange(len(y)) if query is None else np.asarray(query)
    return pipe.predict(a[q].reshape(-1, a.shape[-1])).reshape(len(q), y.shape[1])


def site_mse(y, p):
    m = np.isfinite(y)
    den = m.sum(1)
    return np.divide(
        np.where(m, (np.nan_to_num(y) - p) ** 2, 0).sum(1),
        den,
        out=np.full(len(y), np.nan),
        where=den > 0,
    )


def allowed(train, q, condition, kd):
    train = np.asarray(train)
    kind, value = condition
    if kind == "spatial":
        return train[kd["geo"][q, train] >= value]
    if kind in ["FC", "SC", "comm"]:
        order = np.lexsort((train, kd[kind][q, train]))
        remove = int(np.ceil(len(train) * value))
        return train[order[remove:]]
    if kind == "joint":
        keep = kd["geo"][q, train] >= 30
        for key in ["FC", "SC"]:
            a = kd[key][np.ix_(train, train)]
            threshold = np.median(a[~np.eye(len(train), dtype=bool)])
            keep &= kd[key][q, train] > threshold
        return train[keep]
    raise ValueError(condition)


def kernel_bank(kd):
    bank = {}
    for key, a in kd.items():
        scales = [10, 20, 40, 80, 160] if key == "geo" else [0.1, 0.25, 0.5, 1, 2]
        for scale in scales:
            bank[f"{key}:{scale}"] = np.exp(-a * a / (2 * scale**2))
    for j in range(5):
        bank[f"multi:{j}"] = (
            sum(
                bank[f'{key}:{([10,20,40,80,160] if key=="geo" else [.1,.25,.5,1,2])[j]}']
                for key in kd
            )
            / 4
        )
    return bank


def transfer(res, train, query, kernel):
    r = res[train]
    w = kernel[np.ix_(query, train)]
    m = np.isfinite(r)
    den = w @ m.astype(float)
    return np.divide(
        w @ np.nan_to_num(r), den, out=np.zeros((len(query), r.shape[1])), where=den > 1e-12
    )


def response_kernel(res, train, desc):
    """External-to-response regression; no query response or latent score is accessed."""
    r = res[train]
    means = np.divide(
        np.nansum(r, 0),
        np.isfinite(r).sum(0),
        out=np.zeros(r.shape[1]),
        where=np.isfinite(r).sum(0) > 0,
    )
    filled = np.where(np.isfinite(r), r, means)
    p = make_pipeline(StandardScaler(), Ridge(alpha=100)).fit(desc[train], filled).predict(desc)
    return np.exp(-correlation_distance(p) ** 2 / (2 * 0.5**2))


def prep(x, y, train, spec, desc, with_response=True):
    bp = fit_predict(x, y, train, spec)
    res = np.full_like(y, np.nan)
    res[train] = y[train] - bp[train]
    cache = []
    for it, iv in inner_folds(train):
        p = fit_predict(x, y, it, spec)
        rr = np.full_like(y, np.nan)
        rr[it] = y[it] - p[it]
        cache.append(
            dict(
                train=it,
                valid=iv,
                bp=p,
                res=rr,
                response=response_kernel(rr, it, desc) if with_response else None,
            )
        )
    return dict(
        train=np.asarray(train),
        bp=bp,
        res=res,
        inner=cache,
        response=response_kernel(res, train, desc) if with_response else None,
    )


def choose_transfer(cache, y, bank, groups=None):
    choices = {}
    scores = []
    for name, k in bank.items():
        family = name.split(":")[0]
        if groups is not None and family not in groups:
            continue
        losses = {sh: [] for sh in [0.0, 0.5, 1.0]}
        for c in cache["inner"]:
            kk = c["response"] if family == "response" else k
            t = transfer(c["res"], c["train"], c["valid"], kk)
            for sh in losses:
                losses[sh].extend(site_mse(y[c["valid"]], c["bp"][c["valid"]] + sh * t))
        for sh, err in losses.items():
            scores.append((float(np.nanmean(err)), name, sh))
    for family in sorted(set(v[1].split(":")[0] for v in scores)):
        choices[family] = min(
            (v for v in scores if v[1].split(":")[0] == family), key=lambda a: a[0]
        )[1:]
    choices["selected"] = min(scores, key=lambda a: a[0])[1:]
    return choices


def predict_transfer(cache, query, bank, choice):
    name, shrink = choice
    k = cache["response"] if name.startswith("response:") else bank[name]
    return cache["bp"][query] + shrink * transfer(cache["res"], cache["train"], query, k)
