"""Does the photo add anything? Frozen-embedding fusion experiments.

  clip_b32_frozen_fusion_mlp  : per-image rows, [standardized CLIP | tabular features] -> MLP
  tabular_mlp_frozen          : same MLP + grid, tabular features only (per ad) = control
  xgboost_tabular_clip_pca    : xgboost_tabular features + 32 PCA comps of ad-averaged CLIP
  xgboost_tabular_dinov2_pca  : same with DINOv2

Usage: uv run python scripts/run_frozen_fusion.py [--smoke] [--results-dir DIR] [--part all|mlp|xgb]
CPU only. torch and xgboost segfault when loaded in one process on macOS (two OpenMP runtimes), so
`--part all` (default) runs the MLP part and the XGBoost part as two subprocesses.
"""
import argparse
import os
import subprocess
import sys
import time

if "mlp" in sys.argv:  # torch must be imported before xgboost/lightgbm (OpenMP clash)
    import torch  # noqa: F401

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.baselines import tabular as T  # noqa: E402
from src.data.features import TabularPreprocessor  # noqa: E402
from src.utils import REPO_ROOT, SEED, SPLIT_COLS, set_seed, write_predictions  # noqa: E402

PARTS = ["train", "val", "test"]
EMB_DIR = os.path.join(REPO_ROOT, "data/emb")


def load_emb(backbone):
    """Per-image embeddings (float32) with their adv_id."""
    emb = np.load(os.path.join(EMB_DIR, f"{backbone}.npy")).astype(np.float32)
    idx = pd.read_parquet(os.path.join(EMB_DIR, f"{backbone}_index.parquet"))
    assert len(idx) == len(emb)
    return emb, idx["adv_id"].to_numpy()


def ad_mean_emb(emb, adv_ids, ads_ids):
    """Mean embedding per ad, rows ordered as ads_ids."""
    df = pd.DataFrame(emb)
    df["adv_id"] = adv_ids
    return df.groupby("adv_id").mean().loc[list(ads_ids)].to_numpy(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(REPO_ROOT, "results"))
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/frozen_fusion.yaml"))
    ap.add_argument("--smoke", action="store_true", help="500 train ads, tiny grid; use a temp --results-dir")
    ap.add_argument("--skip-dinov2", action="store_true")
    ap.add_argument("--part", default="all", choices=["all", "mlp", "xgb"])
    a = ap.parse_args()
    if a.part == "all":
        for part in ["mlp", "xgb"]:
            subprocess.run([sys.executable] + sys.argv + ["--part", part], check=True)
        return
    do_mlp = a.part == "mlp"
    if do_mlp:
        from src.models.probes import predict, standardize, train_mlp
        torch.set_num_threads(4)
        device = torch.device("cpu")

    cfg = yaml.safe_load(open(a.config))
    mc, xc = cfg["mlp"], cfg["xgboost"]
    if a.smoke:
        mc.update(epochs=2, lrs=mc["lrs"][:1], weight_decays=mc["weight_decays"][:1])
        xc["common"]["n_estimators"], xc["early_stopping_rounds"] = 20, 5
    R = a.results_dir
    os.makedirs(os.path.join(R, "curves"), exist_ok=True)
    os.makedirs(os.path.join(R, "logs"), exist_ok=True)
    set_seed(SEED)

    ads = pd.read_parquet(os.path.join(REPO_ROOT, "data/ads_clean.parquet"))
    splits = pd.read_parquet(os.path.join(REPO_ROOT, "data/splits.parquet"))
    embs = {"clip_b32": load_emb("clip_b32")}
    if not do_mlp and not a.skip_dinov2:
        embs["dinov2_s"] = load_emb("dinov2_s")
    tuning = []

    def run_mlp(name, split, x, y, ids):
        """Grid over lr / wd, best by val MAE log (per ad); write val + test predictions and the curve."""
        best = None
        for lr in mc["lrs"]:
            for wd in mc["weight_decays"]:
                m, curve, val = train_mlp(x["train"], y["train"], x["val"], y["val"], ids["val"], lr, wd, mc["epochs"],
                                          mc["patience"], mc["hidden"], mc["dropout"], device, mc["batch_size"], SEED)
                tuning.append(dict(model=name, split=split, lr=lr, wd=wd, epochs_run=len(curve), val_mae_log=val))
                print(f"  {name} {split} lr={lr} wd={wd} epochs={len(curve)} val_mae_log={val:.4f}", flush=True)
                if best is None or val < best[0]:
                    best = (val, m, curve, lr, wd)
        val, m, curve, lr, wd = best
        pd.DataFrame(curve).to_csv(os.path.join(R, "curves", f"{name}_{split}.csv"), index=False)
        for p, is_val in [("val", True), ("test", False)]:
            pred = predict(m, torch.as_tensor(x[p], dtype=torch.float32), device) + m.y_mean
            write_predictions(ids[p], y[p], pred, name, split, val=is_val, results_dir=R)
        print(f"{name} {split}: best lr={lr} wd={wd} val_mae_log={val:.4f}", flush=True)

    def mlp_models(split, parts, y, ids):
        prep = TabularPreprocessor().fit(parts["train"])  # train ads only
        xtab = {p: prep.transform(parts[p]) for p in PARTS}

        # 2. tabular-only MLP (per ad) = control
        t0 = time.time()
        run_mlp("tabular_mlp_frozen", split, xtab, y, ids)
        print(f"  tabular_mlp_frozen {split}: {time.time() - t0:.0f}s", flush=True)

        # 1. CLIP + tabular MLP (per image)
        t0 = time.time()
        emb, emb_ids = embs["clip_b32"]
        rows = {}
        for p in PARTS:
            pos = pd.DataFrame({"adv_id": emb_ids, "row": np.arange(len(emb_ids))})
            ad_pos = parts[p][["adv_id"]].reset_index().rename(columns={"index": "ad_row"})
            rows[p] = pos.merge(ad_pos, on="adv_id")
        xe = standardize(*[emb[rows[p]["row"].to_numpy()] for p in PARTS])  # train image stats
        xf = {p: np.concatenate([xe[i], xtab[p][rows[p]["ad_row"].to_numpy()]], 1) for i, p in enumerate(PARTS)}
        yi = {p: y[p][rows[p]["ad_row"].to_numpy()] for p in PARTS}
        idi = {p: ids[p][rows[p]["ad_row"].to_numpy()] for p in PARTS}
        print(f"  fusion images { {p: len(xf[p]) for p in PARTS} }, dim {xf['train'].shape[1]}", flush=True)
        run_mlp("clip_b32_frozen_fusion_mlp", split, xf, yi, idi)
        print(f"  clip_b32_frozen_fusion_mlp {split}: {time.time() - t0:.0f}s", flush=True)

    def xgb_models(split, parts, y, ids):
        # 3./4. XGBoost (xgboost_tabular features and config) + PCA of ad-averaged embeddings
        X0 = T.tree_features(parts)
        mcw = xc["min_child_weight"][split]
        xcfg = dict(xc["common"], min_child_weight=mcw)
        for bb, name in [("clip_b32", "xgboost_tabular_clip_pca"), ("dinov2_s", "xgboost_tabular_dinov2_pca")]:
            if bb not in embs:
                continue
            t0 = time.time()
            e, eids = embs[bb]
            avg = {p: ad_mean_emb(e, eids, ids[p]) for p in PARTS}
            pca = PCA(cfg["pca_components"], random_state=SEED).fit(avg["train"])  # train ads only
            X = {}
            for p in PARTS:
                x = X0[p].copy()
                z = pca.transform(avg[p])
                for k in range(z.shape[1]):
                    x[f"pc{k}"] = z[:, k]
                X[p] = x
            m = T.fit_xgb(X, y, xcfg, xc["early_stopping_rounds"], n_jobs=4)
            pv, pt = m.predict(X["val"]), m.predict(X["test"])
            write_predictions(ids["val"], y["val"], pv, name, split, val=True, results_dir=R)
            write_predictions(ids["test"], y["test"], pt, name, split, results_dir=R)
            tuning.append(dict(model=name, split=split, min_child_weight=mcw, n_trees=T.best_iteration(m),
                               val_mae_log=T.mae(y["val"], pv)))
            print(f"{name} {split}: trees={T.best_iteration(m)} val_mae_log={T.mae(y['val'], pv):.4f} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    for split in SPLIT_COLS:
        col = SPLIT_COLS[split]
        df = ads.merge(splits[["adv_id", col]], on="adv_id", validate="one_to_one")
        parts = {p: df[df[col] == p].reset_index(drop=True) for p in PARTS}
        if a.smoke:
            parts["train"] = parts["train"].sample(500, random_state=SEED).reset_index(drop=True)
        print(f"== {split} ({a.part}): ads { {p: len(parts[p]) for p in PARTS} }", flush=True)
        y = {p: parts[p]["log_price"].to_numpy() for p in PARTS}
        ids = {p: parts[p]["adv_id"].to_numpy() for p in PARTS}
        (mlp_models if do_mlp else xgb_models)(split, parts, y, ids)

    # the two parts share one tuning log: keep the other part's rows, replace this part's
    log = os.path.join(R, "logs", "frozen_fusion_tuning.csv")
    new = pd.DataFrame(tuning)
    if os.path.exists(log):
        old = pd.read_csv(log)
        new = pd.concat([old[~old["model"].isin(set(new["model"]))], new])
    new.to_csv(log, index=False)


if __name__ == "__main__":
    main()
