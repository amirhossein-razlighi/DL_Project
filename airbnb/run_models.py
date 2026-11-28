"""Airbnb ladder (frozen features): mean baseline, XGBoost, tabular MLP, CLIP probes, XGB + CLIP PCA, frozen fusion MLP.

    uv run python airbnb/run_models.py --part xgb      # CPU
    uv run python airbnb/run_models.py --part mlp      # CPU/GPU (needs data/airbnb/emb/*.npy for the CLIP rows)

Selection on val only; test predicted once per final model. Predictions: airbnb/results/<model>_<split>.csv (+ val/).
One photo per listing, so there is no per-ad averaging.
"""
import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from airbnb.build_data import CATEGORICAL_FEATURES, NUMERIC_FEATURES  # noqa: E402
from airbnb.common import ClippedPreprocessor, DATA, SEED, SPLITS, load_emb, load_split, write_pred  # noqa: E402
from src.data.features import TabularPreprocessor  # noqa: E402
from src.models.probes import predict, standardize, train_mlp  # noqa: E402

PARTS = ["train", "val", "test"]
XGB_BASE = dict(learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, n_estimators=3000)
XGB_GRID = [dict(max_depth=d, min_child_weight=m) for d, m in itertools.product([6, 8], [1, 5])]
MLP = dict(hidden=[512, 256], dropout=0.15, epochs=40, patience=8, batch_size=512, lrs=[1e-3, 3e-4], wds=[1e-4, 1e-2])


def xgb_frame(parts, cats):
    """Raw numerics (NaN kept) + categoricals as pandas 'category' with train-fitted levels (unseen -> NaN)."""
    levels = {c: sorted(parts["train"][c].fillna("Unknown").unique()) for c in cats}
    out = {}
    for p in PARTS:
        d = parts[p][NUMERIC_FEATURES].copy()
        for c in cats:
            d[c] = pd.Categorical(parts[p][c].fillna("Unknown"), categories=levels[c])
        out[p] = d
    return out


def fit_xgb(X, y, cfg):
    m = xgb.XGBRegressor(tree_method="hist", enable_categorical=True, random_state=SEED, n_jobs=8,
                         early_stopping_rounds=100, **XGB_BASE, **cfg)
    m.fit(X["train"], y["train"], eval_set=[(X["val"], y["val"])], verbose=False)
    return m


def run_xgb_models(split, parts, y, ids, emb=None):
    """Selects (depth, min_child_weight) on val MAE log; writes val + test predictions."""
    def go(name, X):
        best = None
        for cfg in XGB_GRID:
            m = fit_xgb(X, y, cfg)
            v = float(np.abs(m.predict(X["val"]) - y["val"]).mean())
            print(f"  {name} {split} {cfg}: val_mae_log={v:.4f} trees={m.best_iteration + 1}", flush=True)
            if best is None or v < best[0]:
                best = (v, m, cfg)
        v, m, cfg = best
        for p, is_val in [("val", True), ("test", False)]:
            write_pred(ids[p], y[p], m.predict(X[p]), name, split, val=is_val)
        print(f"{name} {split}: chose {cfg} val_mae_log={v:.4f}", flush=True)

    go("xgboost_tabular", xgb_frame(parts, CATEGORICAL_FEATURES))
    # reference only (like xgboost_tabular_id in the car project): + neighbourhood identity
    go("xgboost_tabular_hood", xgb_frame({p: parts[p].assign(neighbourhood=parts[p]["neighbourhood"]) for p in PARTS},
                                        CATEGORICAL_FEATURES + ["neighbourhood"]))
    for bb, name in [("clip_b32", "xgboost_tabular_clip_b32_pca"), ("clip_l14", "xgboost_tabular_clip_l14_pca")]:
        if not os.path.exists(os.path.join(DATA, "emb", f"{bb}.npy")):
            print(f"  skip {name}: no embeddings yet")
            continue
        e = load_emb(bb)
        pca = PCA(32, random_state=SEED).fit(e.loc[parts["train"]["adv_id"]].to_numpy())  # train listings only
        X = xgb_frame(parts, CATEGORICAL_FEATURES)
        for p in PARTS:
            z = pca.transform(e.loc[parts[p]["adv_id"]].to_numpy())
            X[p] = pd.concat([X[p].reset_index(drop=True), pd.DataFrame(z, columns=[f"pca{i}" for i in range(32)])], axis=1)
        go(name, X)


def run_mlp_models(split, parts, y, ids):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def run(name, x):
        best = None
        for lr, wd in itertools.product(MLP["lrs"], MLP["wds"]):
            m, curve, val = train_mlp(x["train"], y["train"], x["val"], y["val"], ids["val"], lr, wd, MLP["epochs"],
                                      MLP["patience"], MLP["hidden"], MLP["dropout"], device, MLP["batch_size"], SEED)
            print(f"  {name} {split} lr={lr} wd={wd} epochs={len(curve)} val_mae_log={val:.4f}", flush=True)
            if best is None or val < best[0]:
                best = (val, m, lr, wd)
        val, m, lr, wd = best
        for p, is_val in [("val", True), ("test", False)]:
            pred = predict(m, torch.as_tensor(x[p], dtype=torch.float32), device) + m.y_mean
            write_pred(ids[p], y[p], pred, name, split, val=is_val)
        print(f"{name} {split}: chose lr={lr} wd={wd} val_mae_log={val:.4f}", flush=True)

    prep = ClippedPreprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit(parts["train"])
    xtab = {p: prep.transform(parts[p]) for p in PARTS}
    run("tabular_mlp", xtab)
    for bb in ["clip_b32", "clip_l14"]:
        if not os.path.exists(os.path.join(DATA, "emb", f"{bb}.npy")):
            print(f"  skip {bb}: no embeddings yet")
            continue
        e = load_emb(bb)
        xe = standardize(*[e.loc[parts[p]["adv_id"]].to_numpy() for p in PARTS])  # train-listing stats
        run(f"{bb}_probe_mlp", dict(zip(PARTS, xe)))
        run(f"{bb}_frozen_fusion_mlp", {p: np.concatenate([xe[i], xtab[p]], 1) for i, p in enumerate(PARTS)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["xgb", "mlp"], required=True)
    ap.add_argument("--splits", nargs="*", default=list(SPLITS))
    a = ap.parse_args()
    torch.manual_seed(SEED)
    for split in a.splits:
        parts = load_split(split)
        print(f"== {split}: " + ", ".join(f"{p}={len(parts[p])}" for p in PARTS), flush=True)
        y = {p: parts[p]["log_price"].to_numpy() for p in PARTS}
        ids = {p: parts[p]["adv_id"].to_numpy() for p in PARTS}
        if a.part == "xgb":
            for p, is_val in [("val", True), ("test", False)]:  # mean baseline
                write_pred(ids[p], y[p], np.full(len(y[p]), y["train"].mean()), "mean_baseline", split, val=is_val)
            run_xgb_models(split, parts, y, ids)
        else:
            run_mlp_models(split, parts, y, ids)


if __name__ == "__main__":
    main()
