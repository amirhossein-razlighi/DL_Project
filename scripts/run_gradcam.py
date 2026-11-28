"""Grad-CAM figure for one trained model: 5 best, 5 worst and 6 typical test ads (by |error| in log price).

    uv run python scripts/run_gradcam.py --ckpt checkpoints/clip_b32_finetune_by_ad/best.pt --split by_ad \
        --n 16 --out results/figures/gradcam_clip_b32_finetune_by_ad.png --device cpu

Examples are picked from the model's test predictions CSV (results/<ckpt dir name>.csv, or --pred-csv). If that
file does not exist, the model is run over the test set (slow on CPU; limit with --max-eval).
"""
import argparse
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.datasets import REPO_ROOT, ImageDataset, ImageTabularDataset, load_tables  # noqa: E402
from src.explain.gradcam import eval_transform, gradcam_maps, overlay  # noqa: E402
from src.train import load_checkpoint, make_loader, predict  # noqa: E402
from src.utils import SPLIT_COLS, set_seed  # noqa: E402

SEED = 42


def pick_examples(df, n, seed=SEED):
    """df: adv_id, y_true, y_pred. Returns n rows with a `group` column: 5/16 best, 5/16 worst, rest typical."""
    n_best = n_worst = round(n * 5 / 16)
    n_typ = n - n_best - n_worst
    df = df.assign(abs_err=(df["y_pred"] - df["y_true"]).abs()).sort_values(["abs_err", "adv_id"]).reset_index(drop=True)
    best, worst = df.iloc[:n_best], df.iloc[len(df) - n_worst:]
    rest = df.iloc[n_best:len(df) - n_worst]
    med = df["abs_err"].median()
    near = rest.iloc[(rest["abs_err"] - med).abs().argsort(kind="stable")[:5 * n_typ]]  # 5*n_typ closest to the median
    typ = near.sample(n_typ, random_state=seed)
    out = pd.concat([best.assign(group="best"), worst.assign(group="worst"), typ.assign(group="typical")])
    return out.reset_index(drop=True)


def predictions_from_model(model, cfg, pre, split, device, max_eval):
    """Fallback: run the model over the test images and average per ad."""
    col, tf = SPLIT_COLS[split], eval_transform(cfg)
    ds = (ImageTabularDataset(col, "test", tf, pre) if model.kind == "both" else ImageDataset(col, "test", tf))
    if max_eval:
        keep = set(sorted(set(ds.images["adv_id"]))[:max_eval])
        mask = ds.images["adv_id"].isin(keep).to_numpy()
        ds.images = ds.images[mask].reset_index(drop=True)
        if hasattr(ds, "ad_row"):
            ds.ad_row = ds.ad_row[mask]
    ids, yt, yp = predict(model, make_loader(ds, cfg, False, SEED), device)
    d = pd.DataFrame({"adv_id": ids, "y": yt, "p": yp}).groupby("adv_id").agg(y_true=("y", "first"), y_pred=("p", "mean"))
    return d.reset_index()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="by_ad", choices=list(SPLIT_COLS))
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pred-csv", help="test predictions CSV (default results/<ckpt dir name>.csv)")
    ap.add_argument("--max-eval", type=int, default=None, help="only with the fallback: limit test ads")
    a = ap.parse_args(argv)
    set_seed(SEED)
    device = torch.device(a.device)

    model, cfg, pre = load_checkpoint(a.ckpt, device)
    if model.kind == "tab":
        raise SystemExit("Grad-CAM needs a model that uses images")
    if model.kind == "both" and pre is None:
        raise SystemExit("fusion model needs preprocessor.json next to the checkpoint")
    run_name = os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))  # <model_name>_<split>
    csv = a.pred_csv or os.path.join(REPO_ROOT, "results", f"{run_name}.csv")
    if os.path.exists(csv):
        preds = pd.read_csv(csv, dtype={"adv_id": str})
        print(f"examples picked from {csv}")
    else:
        print(f"{csv} not found: running the model on the test set")
        preds = predictions_from_model(model, cfg, pre, a.split, device, a.max_eval)
    ads, images, _ = load_tables()
    ads = ads.set_index("adv_id")
    first_img = images.sort_values(["adv_id", "image_idx"]).drop_duplicates("adv_id").set_index("adv_id")["image_path"]

    chosen = pick_examples(preds, a.n)
    tf, size = eval_transform(cfg), cfg["data"]["image_size"]
    pil = [Image.open(os.path.join(REPO_ROOT, first_img[i])).convert("RGB") for i in chosen["adv_id"]]
    imgs = torch.stack([tf(p) for p in pil])
    tabs = None
    if model.kind == "both":
        tabs = torch.from_numpy(pre.transform(ads.loc[chosen["adv_id"]].reset_index())).float().to(device)
    cam_pred, cams = gradcam_maps(model, imgs.to(device), tabs)

    chosen["maker"] = ads.loc[chosen["adv_id"], "maker"].to_numpy()
    chosen["genmodel"] = ads.loc[chosen["adv_id"], "genmodel"].to_numpy()
    chosen["true_gbp"] = np.exp(chosen["y_true"])
    chosen["pred_gbp"] = np.exp(chosen["y_pred"])
    chosen["ape_pct"] = (chosen["pred_gbp"] - chosen["true_gbp"]).abs() / chosen["true_gbp"] * 100
    chosen["image_path"] = first_img[chosen["adv_id"]].to_numpy()
    chosen["cam_image_pred_log"] = cam_pred  # prediction from the single image used for the CAM

    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.7 * rows))
    for ax, (_, r), p, cam in zip(axes.ravel(), chosen.iterrows(), pil, cams):
        rgb = np.asarray(p.resize((size, size)))
        ax.imshow(overlay(rgb, cam))
        ax.set_title(f"[{r['group']}] {r['maker']} {r['genmodel']}\ntrue £{r['true_gbp']:,.0f}  pred £{r['pred_gbp']:,.0f}  "
                     f"APE {r['ape_pct']:.1f}%", fontsize=8)
        ax.axis("off")
    for ax in axes.ravel()[len(chosen):]:
        ax.axis("off")
    fig.suptitle(f"Grad-CAM (red = pushes predicted price up): {run_name}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, dpi=150)
    csv_out = os.path.splitext(a.out)[0] + ".csv"
    chosen.drop(columns=["abs_err"]).to_csv(csv_out, index=False)
    print(f"saved {a.out} and {csv_out}")


if __name__ == "__main__":
    main()
