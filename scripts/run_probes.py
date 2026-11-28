"""Ridge / MLP probes on frozen embeddings, plus the image + mileage + year MLP.

Usage: uv run python scripts/run_probes.py [--smoke] [--emb-dir DIR] [--results-dir results]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.probes import ad_mae, fit_ridge, predict, standardize, train_mlp  # noqa: E402
from src.utils import REPO_ROOT, SPLIT_COLS, set_seed, write_predictions  # noqa: E402

BACKBONES = ["dinov2_s", "clip_b32"]
DEFAULT_EMB_DIR = os.path.join(REPO_ROOT, "data", "emb")
PARTS = ["train", "val", "test"]


def load_split(backbone, split, emb_dir, ads, smoke):
    """Per-image embeddings and metadata for train/val/test of one split: dict part -> (X, df)."""
    emb = np.load(os.path.join(emb_dir, f"{backbone}.npy")).astype(np.float32)
    idx = pd.read_parquet(os.path.join(emb_dir, f"{backbone}_index.parquet"))
    assert len(idx) == len(emb)
    splits = pd.read_parquet(os.path.join(REPO_ROOT, "data/splits.parquet"))
    meta = idx.merge(ads, on="adv_id", how="inner").merge(splits[["adv_id", SPLIT_COLS[split]]], on="adv_id")
    out = {}
    for part in PARTS:
        df = meta[meta[SPLIT_COLS[split]] == part]
        if smoke and part == "train":
            df = df[df["adv_id"].isin(set(df["adv_id"].drop_duplicates().iloc[:500]))]
        out[part] = (emb[df["row"].to_numpy()], df.reset_index(drop=True))
    return out


def mileage_year(parts):
    """2 numbers per image: log1p(runned_miles) (train-median imputed) and reg_year, standardized with train-ad stats."""
    tr = parts["train"][1].drop_duplicates("adv_id")
    med = np.log1p(tr["runned_miles"]).median()

    def raw(df):
        m = np.log1p(df["runned_miles"]).fillna(med).to_numpy()
        return np.stack([m, df["reg_year"].to_numpy(dtype=float)], 1)
    mu, sd = raw(tr).mean(0, keepdims=True), raw(tr).std(0, keepdims=True)
    return {p: (raw(parts[p][1]) - mu) / sd for p in PARTS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", default=DEFAULT_EMB_DIR)
    ap.add_argument("--results-dir", default=None, help="default: results/ (a temp dir with --smoke)")
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/probes.yaml"))
    ap.add_argument("--smoke", action="store_true", help="500 train ads, 2 epochs; use a temp --results-dir")
    a = ap.parse_args()
    if a.results_dir is None:  # never let a smoke run overwrite the real results
        import tempfile
        a.results_dir = tempfile.mkdtemp(prefix="probes_smoke_") if a.smoke else os.path.join(REPO_ROOT, "results")
    cfg = yaml.safe_load(open(a.config))
    mc = cfg["mlp"]
    if a.smoke:
        mc.update(epochs=2, lrs=mc["lrs"][:1], weight_decays=mc["weight_decays"][:1])
        cfg["ridge_alphas"] = cfg["ridge_alphas"][:3]
    set_seed(cfg["seed"])
    device = torch.device("cpu")  # tiny models; keeps the GPU free
    os.makedirs(os.path.join(a.results_dir, "curves"), exist_ok=True)
    ads = pd.read_parquet(os.path.join(REPO_ROOT, "data/ads_clean.parquet"))[["adv_id", "log_price", "runned_miles", "reg_year"]]
    tuning, scores = [], {}  # scores[(name, split)] = best val MAE log

    def log(name, split, kind, params, val):
        tuning.append({"model": name, "split": split, "kind": kind, **params, "val_mae_log": val})
        print(f"  {name} {split} {params} val_mae_log={val:.4f}", flush=True)

    def save(name, split, ids, y, pred_fn):
        for p, is_val in [("val", True), ("test", False)]:
            write_predictions(ids[p], y[p], pred_fn(p), name, split, val=is_val, results_dir=a.results_dir)

    def run_mlp(name, split, x, parts):
        """Grid over lr / weight decay; keep the best by val; write predictions and the best run's curve."""
        y = {p: parts[p][1]["log_price"].to_numpy() for p in PARTS}
        ids = {p: parts[p][1]["adv_id"].to_numpy() for p in PARTS}
        best = None
        for lr in mc["lrs"]:
            for wd in mc["weight_decays"]:
                m, curve, val = train_mlp(x["train"], y["train"], x["val"], y["val"], ids["val"], lr, wd, mc["epochs"],
                                          mc["patience"], mc["hidden"], mc["dropout"], device, mc["batch_size"], cfg["seed"])
                log(name, split, "mlp", {"lr": lr, "wd": wd, "epochs_run": len(curve)}, val)
                if best is None or val < best[0]:
                    best = (val, m, curve, lr, wd)
        val, m, curve, lr, wd = best
        pd.DataFrame(curve).to_csv(os.path.join(a.results_dir, "curves", f"{name}_{split}.csv"), index=False)
        save(name, split, ids, y, lambda p: predict(m, torch.as_tensor(x[p], dtype=torch.float32), device) + m.y_mean)
        scores[(name, split)] = val
        print(f"{name} {split}: best lr={lr} wd={wd} val_mae_log={val:.4f}", flush=True)

    for split in SPLIT_COLS:
        for bb in BACKBONES:
            parts = load_split(bb, split, a.emb_dir, ads, a.smoke)
            xs = dict(zip(PARTS, standardize(*[parts[p][0] for p in PARTS])))
            y = {p: parts[p][1]["log_price"].to_numpy() for p in PARTS}
            ids = {p: parts[p][1]["adv_id"].to_numpy() for p in PARTS}
            print(f"== {bb} {split}: images {({p: len(parts[p][1]) for p in PARTS})}", flush=True)
            # ridge: alpha grid on val
            name, best = f"{bb}_probe_ridge", None
            for alpha in cfg["ridge_alphas"]:
                r = fit_ridge(xs["train"], y["train"], alpha)
                val = ad_mae(ids["val"], y["val"], r.predict(xs["val"]))
                log(name, split, "ridge", {"alpha": alpha}, val)
                if best is None or val < best[0]:
                    best = (val, r, alpha)
            val, r, alpha = best
            save(name, split, ids, y, lambda p: r.predict(xs[p]))
            scores[(name, split)] = val
            print(f"{name} {split}: best alpha={alpha} val_mae_log={val:.4f}", flush=True)
            # MLP probe, then embedding + mileage + year MLP
            run_mlp(f"{bb}_probe_mlp", split, xs, parts)
            my = mileage_year(parts)
            run_mlp(f"{bb}_mileage_year_mlp", split, {p: np.concatenate([xs[p], my[p]], 1) for p in PARTS}, parts)
        logs = os.path.join(a.results_dir, "logs")
        os.makedirs(logs, exist_ok=True)
        pd.DataFrame(tuning).to_csv(os.path.join(logs, "probes_tuning.csv"), index=False)

    # The backbone whose plain MLP probe has the best val MAE on by_ad is the one used downstream
    # (fine-tuning / fusion). Both <backbone>_mileage_year_mlp rows stay in the results table.
    best_bb = min(BACKBONES, key=lambda b: scores[(f"{b}_probe_mlp", "by_ad")])
    print(f"best backbone on val (by_ad, MLP probe): {best_bb}")
    with open(os.path.join(a.results_dir, "logs", "probes_best_backbone.txt"), "w") as f:
        f.write(best_bb + "\n")


if __name__ == "__main__":
    main()
