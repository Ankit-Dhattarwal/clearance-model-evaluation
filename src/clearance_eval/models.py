"""Common estimators on a caller-supplied scale. Kind is -1 (<), 0 (=), 1 (>)."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
from scipy.special import log_ndtr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer

from .censoring import make_one_sided_squared_error_objective

BASE = "exact_l2"
TOBIT = {"tobit": 1.0, "tobit_half": 0.5, "tobit_wide": 1.5}


def gaussian_limit_objective(kind: np.ndarray, sigma: float):
    """Gaussian negative log likelihood times sigma squared for common curvature."""
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("A positive working scale is required")
    limited = kind != 0
    sign = kind[limited].astype(float)

    def objective(pred, data):
        diff = pred - data.get_label()
        # For a lower bound P(Y > L) = Phi((mu - L) / sigma).
        # For an upper bound P(Y < U) = Phi((U - mu) / sigma).
        z = sign * diff[limited] / sigma
        mills = np.exp(-0.5 * z**2 - 0.5 * np.log(2 * np.pi) - log_ndtr(z))
        grad = diff.copy()
        grad[limited] = -sign * sigma * mills
        hess = np.ones_like(diff)
        hess[limited] = np.maximum(mills * (mills + z), 1e-8)
        return grad, hess

    return objective


def predict(X, target, kind, train, valid, seed=42):
    """Fit using train indices only. All outputs are on the given score scale."""
    if np.intersect1d(train, valid).size or len(valid) == 0:
        raise ValueError("Train/validation assignment is invalid")
    if not np.isfinite(target[train]).all() or not np.isin(kind[train], [-1, 0, 1]).all():
        raise ValueError("Only measured training rows can be used")
    exact = train[kind[train] == 0]
    offset = target[exact].mean()
    scale = target[exact].std(ddof=1)
    params = dict(learning_rate=0.1, num_leaves=31, seed=seed, num_threads=2,
                  verbosity=-1, deterministic=True, force_col_wise=True)

    def fit(ids, objective):
        data = lgb.Dataset(X[ids], label=target[ids] - offset)
        model = lgb.train(dict(params, objective=objective), data, num_boost_round=100)
        return model.predict(X[valid], num_threads=2) + offset

    out = {BASE: fit(exact, "regression"), "exact_l1": fit(exact, "regression_l1")}
    imputer = SimpleImputer(strategy="median")
    forest = ExtraTreesRegressor(n_estimators=150, min_samples_leaf=2, random_state=seed, n_jobs=2)
    forest.fit(imputer.fit_transform(X[exact]), target[exact])
    out["extra_trees"] = forest.predict(imputer.transform(X[valid]))
    if len(exact) != len(train):
        types = np.select([kind[train] < 0, kind[train] > 0], [1, 2], default=0)
        out["substitute"] = fit(train, "regression")
        out["one_sided"] = fit(train, make_one_sided_squared_error_objective(types))
        for key, mult in TOBIT.items():
            out[key] = fit(train, gaussian_limit_objective(kind[train], mult * scale))
    if not all(np.isfinite(values).all() for values in out.values()):
        raise ValueError("Invalid predictions")
    return out
