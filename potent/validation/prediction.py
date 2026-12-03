"""Training-only feature scaling and nested regularization selection."""

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, Lasso
from sklearn.model_selection import GroupKFold, GridSearchCV


def fit_baseline(x, y, groups, kind="ridge"):
    if len(np.unique(groups)) < 3:
        raise ValueError("Need at least three training sources")
    model = Ridge() if kind == "ridge" else Lasso(max_iter=20000)
    pipe = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), model
    )
    key = "ridge__alpha" if kind == "ridge" else "lasso__alpha"
    grid = [0.01, 0.1, 1, 10, 100] if kind == "ridge" else [0.0001, 0.001, 0.01, 0.1]
    fit = GridSearchCV(pipe, {key: grid}, cv=GroupKFold(3), scoring="neg_mean_squared_error")
    return fit.fit(x, y, groups=groups)


def source_kernel_predict(train_y, distance, train_sources, test_sources, bandwidth):
    """Inductive response transfer. No held-out response used to get source scores."""
    ys = train_y[train_sources]
    ds = distance[np.ix_(test_sources, train_sources)]
    w = np.where(np.isfinite(ds), np.exp(-(ds**2) / (2 * bandwidth**2)), 0.0)
    o = np.isfinite(ys)
    den = w @ o.astype(float)
    num = w @ np.nan_to_num(ys)
    return np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
