"""Data-efficiency curves: deep vs shallow as the amount of training data shrinks.

    uv run python scripts/data_efficiency.py [--device cuda] [--fracs 0.05 0.1 0.25 0.5 1.0] [--seeds 3]

For each training fraction (a random subset of the train ads, seed 42; val/test unchanged), on both splits:
  deep      : the headline deep_ensemble member config (frozen CLIP B/32 + PLR + identity tokens, configs/deep_fusion.yaml
              'ensemble' entry), early stopping on the selection set exactly as run_deep_fusion.py; mean over N seeds and
              the N-seed ensemble.
  XGBoost   : xgboost_tabular config (configs/frozen_fusion.yaml common + min_child_weight) on the specs, and
              XGBoost + 32 CLIP PCA components (PCA fit on the training subset only); early stopping on val.
No hyper-parameter is re-tuned per fraction (all fixed in advance). Writes results/tables/data_efficiency.csv and
results/figures/extras_data_efficiency.png. Nothing in results/<model>_<split>.csv is written.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_deep_fusion as rdf  # noqa: E402
from src.baselines import tabular as T  # noqa: E402
from src.evaluate import compute_metrics  # noqa: E402
from src.utils import SEED, SPLIT_COLS  # noqa: E402

R = os.path.join(ROOT, "results")


def xgb_rows(split, data, frac, xc, mean_emb):
    """XGBoost on the same training subset as the deep model (data.P['train'])."""
    parts = {"train": data.P["train"], "val": data.P["val"], "test": data.P["test"]}
    y = {p: parts[p]["log_price"].to_numpy() for p in parts}
    cfg = dict(xc["common"], min_child_weight=xc["min_child_weight"][split])
    X0 = T.tree_features(parts)
    out = []
    m = T.fit_xgb(X0, y, cfg, xc["early_stopping_rounds"], n_jobs=8)
    out.append(("xgboost_tabular", m.predict(X0["test"])))
    avg = {p: mean_emb.loc[parts[p]["adv_id"]].to_numpy(np.float32) for p in parts}
    pca = PCA(32, random_state=SEED).fit(avg["train"])
    X = {}
    for p in parts:
        x = X0[p].copy()
        z = pca.transform(avg[p])
        for k in range(32):
            x[f"pc{k}"] = z[:, k]
        X[p] = x
    m = T.fit_xgb(X, y, cfg, xc["early_stopping_rounds"], n_jobs=8)
    out.append(("xgboost_tabular_clip_pca", m.predict(X["test"])))
    return [dict(split=split, frac=frac, n_train=len(parts["train"]), model=n, **_m(y["test"], p)) for n, p in out]


def _m(y, p):
    m = compute_metrics(y, p)
    return dict(mape=m["mape"], mae_log=m["mae_log"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fracs", type=float, nargs="*", default=[0.05, 0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    rdf.DEVICE = torch.device(a.device)
    torch.set_num_threads(4)
    cfgs = yaml.safe_load(open(os.path.join(ROOT, "configs", "deep_fusion.yaml")))
    xc = yaml.safe_load(open(os.path.join(ROOT, "configs", "frozen_fusion.yaml")))["xgboost"]
    emb = np.load(os.path.join(ROOT, "data", "emb", "clip_b32.npy")).astype(np.float32)
    df = pd.DataFrame(emb)
    df["adv_id"] = pd.read_parquet(os.path.join(ROOT, "data", "emb", "clip_b32_index.parquet"))["adv_id"].to_numpy()
    mean_emb = df.groupby("adv_id").mean()
    rows = []
    out_csv = os.path.join(R, "tables", "data_efficiency.csv")
    for split in SPLIT_COLS:
        mname, label = cfgs["ensemble"][split].split(":")
        use_img, use_id = rdf.MODELS[mname]
        cfg = dict(cfgs["base"], **next(o for o in cfgs["experiments"][mname] if o.get("label") == label))
        for frac in a.fracs:
            data = rdf.Data(split, train_frac=frac if frac < 1 else None)
            preds = []
            for k in range(a.seeds):
                model, curve, best = rdf.train_one(data, cfg, use_img, use_id, SEED + k, verbose=False)
                preds.append(rdf.evaluate(data, model, use_img, use_id, ["test"])["test"])
            yt = data.A["test"]["y"]
            n_tr = len(data.P["train"])
            single = [_m(yt, p) for p in preds]
            rows.append(dict(split=split, frac=frac, n_train=n_tr, model="deep (single seed, mean)",
                             mape=np.mean([s["mape"] for s in single]), mae_log=np.mean([s["mae_log"] for s in single]),
                             mape_sd=np.std([s["mape"] for s in single])))
            rows.append(dict(split=split, frac=frac, n_train=n_tr, model=f"deep ({a.seeds}-seed ensemble)", **_m(yt, np.mean(preds, 0))))
            rows += xgb_rows(split, data, frac, xc, mean_emb)
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(pd.DataFrame(rows[-4:]).round(3).to_string(index=False), flush=True)
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    style = {"deep (single seed, mean)": ("#55A868", "o-"), f"deep ({a.seeds}-seed ensemble)": ("#1B7837", "s-"),
             "xgboost_tabular": ("#C44E52", "^--"), "xgboost_tabular_clip_pca": ("#DD8452", "v--")}
    for a_, split in zip(ax, SPLIT_COLS):
        s = t[t.split == split]
        for name, (c, ls) in style.items():
            q = s[s.model == name]
            a_.plot(q["n_train"], q["mape"], ls, color=c, label=name)
        a_.set(xscale="log", xlabel="training ads", ylabel="test MAPE (%)",
               title=f"{split}: {'seen' if split == 'by_ad' else 'unseen'} car models")
        a_.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.suptitle("Data efficiency: deep fusion vs gradient-boosted trees")
    fig.tight_layout()
    fig.savefig(os.path.join(R, "figures", "extras_data_efficiency.png"), dpi=150)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
