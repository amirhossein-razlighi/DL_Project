"""Error-analysis helpers: load prediction CSVs, group errors, compare two models, plot.

All errors are computed on the true/predicted price in GBP (APE = |pred - true| / true * 100) unless a name says `log`.
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluate import BUCKET_LABELS, TOP_MAKERS, load_predictions, price_bucket

OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
META_COLS = ["adv_id", "maker", "genmodel", "bodytype", "age", "runned_miles", "price"]


def load_model(results_dir, model, split, meta):
    """Predictions of one model joined with ad metadata, plus ape (%), abs_err_log, bucket. None if the file is missing."""
    path = os.path.join(results_dir, f"{model}_{split}.csv")
    if not os.path.exists(path):
        return None
    df = load_predictions(path).merge(meta, on="adv_id", how="left")
    df["abs_err_log"] = (df["y_pred"] - df["y_true"]).abs()
    df["ape"] = np.abs(np.exp(df["y_pred"]) - np.exp(df["y_true"])) / np.exp(df["y_true"]) * 100
    df["bucket"] = price_bucket(np.exp(df["y_true"].to_numpy()))
    return df


def top_makers(df, k=TOP_MAKERS):
    return df["maker"].value_counts().index[:k].tolist()


def group_errors(preds, group_col, groups):
    """Tidy table: one row per (model, group) with n, MAPE, MedAPE. preds = {model: DataFrame}."""
    rows = []
    for model, df in preds.items():
        for g in groups:
            sub = df[df[group_col] == g]
            if len(sub):
                rows.append({"model": model, "group_type": group_col, "group": g, "n": len(sub),
                             "mape": sub["ape"].mean(), "medape": sub["ape"].median()})
    return pd.DataFrame(rows)


def grouped_bar(table, groups, title, xlabel, path, ylabel="MAPE (%)"):
    """Grouped bar chart: one group of bars per category, one bar per model."""
    models = list(dict.fromkeys(table["model"]))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(groups) * len(models) / 2.5), 4.5))
    for i, m in enumerate(models):
        t = table[table["model"] == m].set_index("group")["mape"].reindex(groups)
        ax.bar(np.arange(len(groups)) + i * w - 0.4 + w / 2, t.values, w, label=m, color=OKABE_ITO[i % 8])
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, rotation=45 if len(groups) > 6 else 0, ha="right" if len(groups) > 6 else "center")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def compare_pair(base, other):
    """Per-ad comparison of two models' predictions. delta_log = |err_base| - |err_other| in log price:
    positive = the second ('image') model is closer to the truth. Returns one DataFrame, one row per ad."""
    cols = ["adv_id", "y_true", "y_pred", "abs_err_log", "ape"]
    d = base[META_COLS[1:] + ["bucket"] + cols].merge(other[cols], on="adv_id", suffixes=("_base", "_img"))
    d["delta_log"] = d["abs_err_log_base"] - d["abs_err_log_img"]
    d["improved"] = d["delta_log"] > 0
    d["true_gbp"] = np.exp(d["y_true_base"])
    d["pred_gbp_base"] = np.exp(d["y_pred_base"])
    d["pred_gbp_img"] = np.exp(d["y_pred_img"])
    return d


def helped_summary(d, makers):
    """% of ads where the image model was closer, plus mean delta, overall / by bucket / by maker."""
    def row(level, name, sub):
        return {"level": level, "group": name, "n": len(sub), "pct_improved": 100 * sub["improved"].mean(),
                "mean_delta_log": sub["delta_log"].mean(), "mape_base": sub["ape_base"].mean(),
                "mape_img": sub["ape_img"].mean()}
    rows = [row("all", "all", d)]
    rows += [row("bucket", b, d[d["bucket"] == b]) for b in BUCKET_LABELS if (d["bucket"] == b).any()]
    rows += [row("maker", m, d[d["maker"] == m]) for m in makers]
    return pd.DataFrame(rows)


def binned_error(preds, col, bins, labels):
    """MAPE per bin of `col` (age or mileage) for each model. Returns tidy DataFrame."""
    rows = []
    for model, df in preds.items():
        b = pd.cut(df[col], bins=bins, labels=labels, right=False)
        g = df.groupby(b, observed=True)["ape"].agg(["mean", "count"])
        for lab, r in g.iterrows():
            rows.append({"model": model, "variable": col, "bin": lab, "n": int(r["count"]), "mape": r["mean"]})
    return pd.DataFrame(rows)


def line_panel(ax, table, labels, title, xlabel):
    for i, m in enumerate(dict.fromkeys(table["model"])):
        t = table[table["model"] == m].set_index("bin")["mape"].reindex(labels)
        ax.plot(range(len(labels)), t.values, marker="o", label=m, color=OKABE_ITO[i % 8])
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("MAPE (%)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
