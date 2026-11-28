"""Error analysis on the saved test predictions (results/<model>_<split>.csv).

    uv run python scripts/error_analysis.py [--models a b c] [--pair xgboost_tabular clip_b32_mileage_year_mlp]

Outputs (per split): results/figures/error_by_bucket_<split>.png, error_by_maker_<split>.png,
helped_hurt_<split>.png, error_vs_age_mileage_<split>.png; results/logs/error_by_group_<split>.csv,
image_helped_summary_<split>.csv, image_helped_top10_<split>.csv.
"""
import argparse
import os
import sys

import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.datasets import REPO_ROOT  # noqa: E402
from src.evaluate import BUCKET_LABELS  # noqa: E402
from src.explain import errors as E  # noqa: E402

DEFAULT_MODELS = ["xgboost_tabular", "clip_b32_probe_mlp", "clip_b32_mileage_year_mlp",
                  "clip_b32_frozen_fusion_mlp", "late_fusion", "clip_b32_finetune"]
AGE_BINS, AGE_LABELS = [0, 2, 4, 6, 8, 10, 100], ["0-2", "2-4", "4-6", "6-8", "8-10", "10+"]
MILE_BINS = [0, 10e3, 20e3, 40e3, 60e3, 80e3, 1e9]
MILE_LABELS = ["<10k", "10-20k", "20-40k", "40-60k", "60-80k", "80k+"]


def pick_pair(preds, pair):
    """(baseline, image model): given pair, else xgboost_tabular vs the best (lowest MAE log) fusion model present,
    else vs clip_b32_mileage_year_mlp."""
    if pair:
        return pair
    fusion = [m for m in preds if "fusion" in m]
    img = min(fusion, key=lambda m: preds[m]["abs_err_log"].mean()) if fusion else "clip_b32_mileage_year_mlp"
    return ["xgboost_tabular", img]


def photo_grid(rows, title, path, n_per_row=5):
    """Photos of selected ads with maker/model, true price and both predictions."""
    n = len(rows)
    r = int(np.ceil(n / n_per_row))
    fig, axes = plt.subplots(r, n_per_row, figsize=(3 * n_per_row, 3.3 * r), squeeze=False)
    for ax, (_, x) in zip(axes.ravel(), rows.iterrows()):
        ax.imshow(Image.open(os.path.join(REPO_ROOT, x["image_path"])).convert("RGB"))
        ax.set_title(f"{x['kind']}: {x['maker']} {x['genmodel']}\ntrue £{x['true_gbp']:,.0f}\n"
                     f"base £{x['pred_gbp_base']:,.0f} | image £{x['pred_gbp_img']:,.0f}", fontsize=7)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--pair", nargs=2, metavar=("BASE", "IMAGE_MODEL"))
    ap.add_argument("--splits", nargs="+", default=["by_ad", "by_model"])
    ap.add_argument("--results-dir", default=os.path.join(REPO_ROOT, "results"))
    ap.add_argument("--out-dir", default=None, help="default: <results-dir>")
    a = ap.parse_args(argv)
    out = a.out_dir or a.results_dir
    fig_dir, log_dir = os.path.join(out, "figures"), os.path.join(out, "logs")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    meta = pd.read_parquet(os.path.join(REPO_ROOT, "data", "ads_clean.parquet"), columns=E.META_COLS)
    images = pd.read_parquet(os.path.join(REPO_ROOT, "data", "images.parquet"))
    first_img = images.sort_values(["adv_id", "image_idx"]).drop_duplicates("adv_id").set_index("adv_id")["image_path"]

    for split in a.splits:
        preds = {m: df for m in a.models if (df := E.load_model(a.results_dir, m, split, meta)) is not None}
        for m in a.models:
            if m not in preds:
                print(f"[{split}] missing predictions for {m}, skipped")
        print(f"\n[{split}] models: {list(preds)}")

        # a. MAPE by maker and price bucket
        makers = E.top_makers(next(iter(preds.values())))
        by_maker = E.group_errors(preds, "maker", makers)
        by_bucket = E.group_errors(preds, "bucket", BUCKET_LABELS)
        pd.concat([by_bucket, by_maker]).to_csv(os.path.join(log_dir, f"error_by_group_{split}.csv"), index=False)
        E.grouped_bar(by_bucket, BUCKET_LABELS, f"MAPE by true price bucket ({split} test)",
                      "true price bucket (GBP)", os.path.join(fig_dir, f"error_by_bucket_{split}.png"))
        E.grouped_bar(by_maker, makers, f"MAPE by maker, top {len(makers)} by test count ({split} test)",
                      "maker", os.path.join(fig_dir, f"error_by_maker_{split}.png"))

        # b. image helped vs hurt
        base_name, img_name = pick_pair(preds, a.pair)
        if base_name in preds and img_name in preds:
            d = E.compare_pair(preds[base_name], preds[img_name])
            summ = E.helped_summary(d, makers)
            summ.insert(0, "pair", f"{base_name} -> {img_name}")
            summ.to_csv(os.path.join(log_dir, f"image_helped_summary_{split}.csv"), index=False)
            helped = d.nlargest(10, "delta_log").assign(kind="helped")
            hurt = d.nsmallest(10, "delta_log").assign(kind="hurt")
            top = pd.concat([helped, hurt])
            top["image_path"] = first_img[top["adv_id"]].to_numpy()
            keep = ["kind", "adv_id", "maker", "genmodel", "bucket", "true_gbp", "pred_gbp_base", "pred_gbp_img",
                    "ape_base", "ape_img", "delta_log", "image_path"]
            top[keep].to_csv(os.path.join(log_dir, f"image_helped_top10_{split}.csv"), index=False)
            photo_grid(top, f"{split}: ads where '{img_name}' helped most (top 2 rows) / hurt most (bottom 2 rows) "
                            f"vs '{base_name}'", os.path.join(fig_dir, f"helped_hurt_{split}.png"))
            print(f"[{split}] {img_name} closer than {base_name} on {summ.iloc[0]['pct_improved']:.1f}% of ads "
                  f"(MAPE {summ.iloc[0]['mape_base']:.1f} -> {summ.iloc[0]['mape_img']:.1f})")
        else:
            print(f"[{split}] pair {base_name} / {img_name} not available, skipping helped/hurt")

        # c. error vs age and mileage
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
        age_t = E.binned_error(preds, "age", AGE_BINS, AGE_LABELS)
        mile_t = E.binned_error(preds, "runned_miles", MILE_BINS, MILE_LABELS)
        E.line_panel(axes[0], age_t, AGE_LABELS, "MAPE by car age", "age (years)")
        E.line_panel(axes[1], mile_t, MILE_LABELS, "MAPE by mileage", "mileage")
        axes[0].legend(fontsize=8)
        fig.suptitle(f"Error vs age and mileage ({split} test)")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"error_vs_age_mileage_{split}.png"), dpi=150)
        plt.close(fig)
        pd.concat([age_t, mile_t]).to_csv(os.path.join(log_dir, f"error_by_age_mileage_{split}.csv"), index=False)


if __name__ == "__main__":
    main()
