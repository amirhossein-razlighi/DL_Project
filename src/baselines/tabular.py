"""Shared helpers for the tabular baselines: build X/y per split, fit/predict."""
import itertools

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import Ridge

from src.data.features import CATEGORICAL_FEATURES, ID_FEATURES, NUMERIC_FEATURES, TabularPreprocessor
from src.utils import SEED, SPLIT_COLS


def load_split(ads, splits, split):
    """Returns {"train": df, "val": df, "test": df} of ads for one split ('by_ad' / 'by_model')."""
    col = SPLIT_COLS[split]
    df = ads.merge(splits[["adv_id", col]], on="adv_id", validate="one_to_one")
    return {s: df[df[col] == s].reset_index(drop=True) for s in ["train", "val", "test"]}


def tree_features(parts, use_id=False):
    """Raw numeric (NaN kept) + categoricals as pandas category dtype.
    Categories are learned from train only; unseen values in val/test become NaN (missing)."""
    cats = CATEGORICAL_FEATURES + (ID_FEATURES if use_id else [])
    cols = NUMERIC_FEATURES + cats
    dtypes = {c: pd.CategoricalDtype(sorted(parts["train"][c].dropna().unique())) for c in cats}
    out = {}
    for s, df in parts.items():
        x = df[cols].copy()
        for c in cats:
            x[c] = x[c].astype(dtypes[c])
        out[s] = x
    return out


def ridge_features(parts):
    prep = TabularPreprocessor().fit(parts["train"])
    return {s: prep.transform(df) for s, df in parts.items()}, prep.feature_names


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def grid(d):
    """{'a': [1,2], 'b': 3} -> [{'a':1,'b':3}, {'a':2,'b':3}]"""
    keys = list(d)
    vals = [v if isinstance(v, list) else [v] for v in d.values()]
    return [dict(zip(keys, combo)) for combo in itertools.product(*vals)]


def fit_ridge(x, y, alpha):
    return Ridge(alpha=alpha, random_state=SEED).fit(x, y)


def fit_xgb(X, y, cfg, rounds, n_jobs=6):
    """Early stopping on val. X, y are dicts with 'train' and 'val'."""
    m = xgb.XGBRegressor(tree_method="hist", enable_categorical=True, random_state=SEED, n_jobs=n_jobs,
                         early_stopping_rounds=rounds, **cfg)
    m.fit(X["train"], y["train"], eval_set=[(X["val"], y["val"])], verbose=False)
    return m


def fit_lgb(X, y, cfg, rounds, n_jobs=6):
    m = lgb.LGBMRegressor(random_state=SEED, n_jobs=n_jobs, verbose=-1, subsample_freq=1, **cfg)
    m.fit(X["train"], y["train"], eval_set=[(X["val"], y["val"])], eval_metric="l1",
          callbacks=[lgb.early_stopping(rounds, verbose=False)])
    return m


def best_iteration(model):
    """Number of trees used (best round + 1 for XGBoost; LightGBM's best_iteration_ is already a count)."""
    if isinstance(model, xgb.XGBRegressor):
        return int(model.best_iteration) + 1
    return int(model.best_iteration_)


def contributions(model, X):
    """Per-feature SHAP values (n, n_features) using the library's native TreeSHAP (handles categoricals)."""
    if isinstance(model, xgb.XGBRegressor):
        c = model.get_booster().predict(xgb.DMatrix(X, enable_categorical=True),
                                        pred_contribs=True, iteration_range=(0, best_iteration(model)))
    else:
        c = model.predict(X, pred_contrib=True, num_iteration=model.best_iteration_)
    return c[:, :-1]
