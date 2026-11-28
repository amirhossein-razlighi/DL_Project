"""Re-train the two CLIP B/32 MLP probes used by the demo and save them to checkpoints/demo/.

Same data, architecture and hyperparameters as scripts/run_probes.py (split_by_ad, lr 1e-3, wd 1e-2, early stopping
on val), but the weights are kept. Saves per head: <name>.pt (state dict + y_mean) and <name>.json (standardization
stats, hyperparameters, val MAE, test MAPE).

Usage: uv run python scripts/train_demo_probes.py [--out checkpoints/demo]
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from run_probes import DEFAULT_EMB_DIR, PARTS, load_split  # noqa: E402
from src.models.probes import predict, train_mlp  # noqa: E402
from src.utils import REPO_ROOT, set_seed  # noqa: E402

LR, WD, SPLIT, BACKBONE = 1e-3, 1e-2, "by_ad", "clip_b32"


def mileage_year_raw(df, med):
    """[log1p(mileage) (NaN -> train median), reg_year] per row."""
    m = np.log1p(df["runned_miles"]).fillna(med).to_numpy()
    return np.stack([m, df["reg_year"].to_numpy(dtype=float)], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "checkpoints/demo"))
    ap.add_argument("--emb-dir", default=DEFAULT_EMB_DIR)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(os.path.join(REPO_ROOT, "configs/probes.yaml")))
    mc = cfg["mlp"]
    set_seed(cfg["seed"])
    os.makedirs(a.out, exist_ok=True)
    ads = pd.read_parquet(os.path.join(REPO_ROOT, "data/ads_clean.parquet"))[["adv_id", "log_price", "runned_miles", "reg_year"]]
    parts = load_split(BACKBONE, SPLIT, a.emb_dir, ads, smoke=False)

    # Same standardization as run_probes: embedding stats over train image rows; mileage/year stats over train ads.
    e_tr = parts["train"][0]
    e_mu, e_sd = e_tr.mean(0), e_tr.std(0)
    e_sd[e_sd == 0] = 1.0
    emb = {p: (parts[p][0] - e_mu) / e_sd for p in PARTS}
    tr_ads = parts["train"][1].drop_duplicates("adv_id")
    med = float(np.log1p(tr_ads["runned_miles"]).median())
    raw_ads = mileage_year_raw(tr_ads, med)
    my_mu, my_sd = raw_ads.mean(0), raw_ads.std(0)
    my = {p: (mileage_year_raw(parts[p][1], med) - my_mu) / my_sd for p in PARTS}
    y = {p: parts[p][1]["log_price"].to_numpy() for p in PARTS}
    ids = {p: parts[p][1]["adv_id"].to_numpy() for p in PARTS}

    heads = {"photo_only": emb, "photo_mileage_year": {p: np.concatenate([emb[p], my[p]], 1) for p in PARTS}}
    for name, x in heads.items():
        m, curve, val = train_mlp(x["train"], y["train"], x["val"], y["val"], ids["val"], LR, WD, mc["epochs"],
                                  mc["patience"], mc["hidden"], mc["dropout"], torch.device("cpu"), mc["batch_size"], cfg["seed"])
        # test MAPE (per-ad mean in log space), for the UI's error band only
        pred = predict(m, torch.as_tensor(x["test"], dtype=torch.float32), torch.device("cpu")) + m.y_mean
        df = pd.DataFrame({"a": ids["test"], "t": y["test"], "p": pred}).groupby("a").mean()
        mape = float((np.abs(np.exp(df["p"]) - np.exp(df["t"])) / np.exp(df["t"])).mean() * 100)
        torch.save({"state_dict": m.state_dict(), "y_mean": m.y_mean}, os.path.join(a.out, f"{name}.pt"))
        meta = {"name": name, "d_in": int(x["train"].shape[1]), "hidden": mc["hidden"], "dropout": mc["dropout"], "lr": LR,
                "wd": WD, "epochs_run": len(curve), "val_mae_log": val, "test_mape_by_ad": mape, "split": SPLIT,
                "emb_mean": e_mu.tolist(), "emb_std": e_sd.tolist(),
                "mileage_log_median": med, "my_mean": my_mu.tolist(), "my_std": my_sd.tolist()}
        json.dump(meta, open(os.path.join(a.out, f"{name}.json"), "w"))
        print(f"{name}: val_mae_log={val:.4f} test_mape={mape:.1f}% epochs={len(curve)} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
