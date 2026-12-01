"""Re-draw the 'extras' figures from the saved tables (no model is re-run).

    uv run python scripts/make_extras_figures.py

Reads results/tables/photo_reliance.csv, results/tables/data_efficiency.csv, results/vlm/*.csv and the prediction files, and
writes results/figures/extras_photo_reliance.png, extras_data_efficiency.png, extras_vlm_appraiser.png and (from
results/tables/retrieval_gnn_ablation_<split>.csv) extras_retrieval_ablation.png.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.evaluate import compute_metrics  # noqa: E402

R = os.path.join(ROOT, "results")
F = os.path.join(R, "figures")
DEEP, SHALLOW, VLM = "#2E7D32", "#C62828", "#6A1B9A"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
SPLIT_TITLE = {"by_ad": "by_ad: seen car models", "by_model": "by_model: unseen car models"}


def photo_reliance():
    t = pd.read_csv(os.path.join(R, "tables", "photo_reliance.csv"))
    short = {"deep_ensemble (frozen CLIP B/32 + PLR + identity, 5 seeds)": "deep_ensemble\n(frozen CLIP + PLR)",
             "xgboost_tabular_clip_pca": "XGBoost\n+ CLIP PCA", "late_fusion (end to end)": "late_fusion B/32\n(end to end)",
             "late_fusion_l14 (end to end)": "late_fusion L/14\n(end to end)"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    for a, split in zip(ax, ["by_ad", "by_model"]):
        s = t[t.split == split].reset_index(drop=True)
        x = np.arange(len(s))
        a.bar(x - 0.2, s["mae_log"], 0.4, color=[SHALLOW if "xgboost" in m else DEEP for m in s["model"]], label="own photo")
        a.bar(x + 0.2, s["mae_log_swapped"], 0.4, color="#BDBDBD", label="photo of another car model")
        for i, r in s.iterrows():
            a.text(i + 0.2, r["mae_log_swapped"] + 0.005, f"+{r['relative_increase_pct']:.0f}%", ha="center", fontsize=8)
        a.set_xticks(x, [short.get(m, m) for m in s["model"]], fontsize=8)
        a.set(ylabel="test MAE log", title=SPLIT_TITLE[split])
    ax[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Photo reliance: test error when each car is shown with a photo of a different car model", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "extras_photo_reliance.png"), dpi=160)
    plt.close(fig)


def data_efficiency():
    t = pd.read_csv(os.path.join(R, "tables", "data_efficiency.csv"))
    style = [("deep (3-seed ensemble)", "deep fusion (3-seed ensemble)", DEEP, "s-"),
             ("deep (single seed, mean)", "deep fusion (single seed, mean)", "#81C784", "o-"),
             ("xgboost_tabular_clip_pca", "XGBoost + CLIP PCA", "#EF6C00", "v--"),
             ("xgboost_tabular", "XGBoost (specs only)", SHALLOW, "^--")]
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.3))
    for a, split in zip(ax, ["by_ad", "by_model"]):
        s = t[t.split == split]
        for key, lab, c, ls in style:
            q = s[s.model == key].sort_values("n_train")
            a.plot(q["n_train"], q["mape"], ls, color=c, label=lab, ms=5)
        a.set_xscale("log")
        ticks = sorted(s["n_train"].unique())
        a.set_xticks(ticks, [f"{v / 1000:.0f}k" if v >= 1000 else str(v) for v in ticks])
        a.minorticks_off()
        a.set(xlabel="training ads (5%, 10%, 25%, 50%, 100%)", ylabel="test MAPE (%)", title=SPLIT_TITLE[split])
        a.grid(alpha=0.3)
    ax[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Data efficiency: deep fusion vs gradient-boosted trees (fixed hyper-parameters, val-based early stopping)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "extras_data_efficiency.png"), dpi=160)
    plt.close(fig)


def vlm_appraiser():
    rows = []
    for split in ["by_ad", "by_model"]:
        sub = None
        for mode, lab in [("photo", "Qwen3-VL-8B\nzero-shot\nphoto"), ("photo_specs", "Qwen3-VL-8B\nzero-shot\nphoto + specs")]:
            p = os.path.join(R, "vlm", f"{mode}_{split}.csv")
            if not os.path.exists(p):
                continue
            v = pd.read_csv(p, dtype={"adv_id": str})
            sub = v["adv_id"]
            ok = v["y_pred"].notna()
            rows.append(dict(split=split, model=lab, kind="vlm", mape=compute_metrics(v.y_true[ok].values, v.y_pred[ok].values)["mape"]))
        if sub is None:
            continue
        for name, lab, kind in [("clip_b32_zero_shot_calibrated", "CLIP B/32\nzero-shot\n(calibrated)", "vlm"),
                                ("xgboost_tabular", "XGBoost\nspecs", "shallow"),
                                ("xgboost_tabular_clip_pca", "XGBoost\n+ CLIP PCA", "shallow"),
                                ("deep_ensemble", "deep_ensemble\n(ours)", "deep")]:
            p = os.path.join(R, f"{name}_{split}.csv")
            if os.path.exists(p):
                d = pd.read_csv(p, dtype={"adv_id": str}).set_index("adv_id").loc[sub]
                rows.append(dict(split=split, model=lab, kind=kind, mape=compute_metrics(d.y_true.values, d.y_pred.values)["mape"]))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(R, "tables", "vlm_appraiser_comparison.csv"), index=False)
    col = {"vlm": VLM, "shallow": SHALLOW, "deep": DEEP}
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True)
    for a, split in zip(ax, ["by_ad", "by_model"]):
        s = t[t.split == split].reset_index(drop=True)
        a.bar(range(len(s)), s["mape"], color=[col[k] for k in s["kind"]])
        for i, r in s.iterrows():
            a.text(i, r["mape"] + 0.8, f"{r['mape']:.1f}%", ha="center", fontsize=8)
        a.set_xticks(range(len(s)), s["model"], fontsize=8)
        a.set(ylabel="test MAPE (%)", title=SPLIT_TITLE[split])
    fig.suptitle("A general-purpose VLM appraiser vs our trained models (same 1,500 random test ads per split)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "extras_vlm_appraiser.png"), dpi=160)
    plt.close(fig)
    print(t.round(2).to_string(index=False))


def retrieval_ablation():
    fs = [os.path.join(R, "tables", f"retrieval_gnn_ablation_{s}.csv") for s in ("by_ad", "by_model")]
    if not all(os.path.exists(f) for f in fs):
        return
    t = pd.concat([pd.read_csv(f) for f in fs])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3), gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for a, split in zip(ax[:2], ["by_ad", "by_model"]):
        s = t[(t.split == split) & (t.group == "labels")].reset_index(drop=True)
        a.bar(range(len(s)), s["mape"], color=[DEEP] + ["#BDBDBD"] * (len(s) - 1))
        for i, r in s.iterrows():
            a.text(i, r["mape"] + 0.3, f"{r['mape']:.1f}%", ha="center", fontsize=8)
        a.set_xticks(range(len(s)), [x.replace("neighbour ", "neighbour\n").replace("random ", "random\n") for x in s["intervention"]],
                     fontsize=8)
        a.set(ylabel="test MAPE (%)", title=SPLIT_TITLE[split])
    for split, c in [("by_ad", DEEP), ("by_model", "#1565C0")]:
        s = t[(t.split == split) & (t.group == "k")].sort_values("k")
        k_tr = int(t[(t.split == split) & (t.intervention == "as trained")]["k"].iloc[0])
        ax[2].plot(s["k"], s["mape"], "o-", color=c, label=f"{split} (trained with k={k_tr})")
        ax[2].plot([k_tr], s[s.k == k_tr]["mape"], "*", color=c, ms=13)
    ax[2].set_xscale("log", base=2)
    ax[2].set(xlabel="neighbours retrieved at test time (k)", ylabel="test MAPE (%)", title="number of neighbours")
    ax[2].legend(fontsize=8, frameon=False)
    ax[2].grid(alpha=0.3)
    fig.suptitle("Retrieval GNN, test-time interventions on the trained model: it reads the neighbours' prices", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(F, "extras_retrieval_ablation.png"), dpi=160)
    plt.close(fig)
    print(t.round(3).to_string(index=False))


if __name__ == "__main__":
    photo_reliance()
    data_efficiency()
    vlm_appraiser()
    retrieval_ablation()
