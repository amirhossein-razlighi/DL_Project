"""Uncertainty from the retrieval GNN's neighbours: when the comparable training cars disagree on price, is the model less
accurate, and does that give tighter conformal intervals?

    uv run python scripts/gnn_uncertainty.py

Reads results/logs/retrieval_gnn_neighbours_<split>.csv (test) and _sel.csv (the selection set: val for by_ad, the
model-disjoint internal val for by_model), written by scripts/run_retrieval_gnn.py for the val-selected single model.
sigma = attention-weighted standard deviation of the log prices of the top-8 neighbours (weights renormalised).
Split-conformal intervals are calibrated on the selection set only (never on test):
  constant:              y_pred +- q,                          q = quantile of |y - y_pred|
  dispersion-normalised: y_pred +- q (sigma + beta),           q = quantile of |y - y_pred| / (sigma + beta),
                         beta = median sigma on the selection set.
Outputs: results/tables/gnn_uncertainty.csv, results/tables/gnn_uncertainty_quintiles.csv,
results/figures/extras_gnn_uncertainty.png.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
LEVELS = (0.8, 0.9, 0.95)
SPLIT_TITLE = {"by_ad": "by_ad: seen car models", "by_model": "by_model: unseen car models"}


def load(split, suffix):
    d = pd.read_csv(os.path.join(R, "logs", f"retrieval_gnn_neighbours_{split}{suffix}.csv"), dtype={"adv_id": str})
    k = sum(c.endswith("_weight") for c in d.columns)
    w = d[[f"nb{j}_weight" for j in range(k)]].to_numpy()
    w = w / w.sum(1, keepdims=True)
    p = d[[f"nb{j}_log_price" for j in range(k)]].to_numpy()
    mu = (w * p).sum(1)
    d["sigma"] = np.sqrt((w * (p - mu[:, None]) ** 2).sum(1))
    d["abs_err"] = (d["y_true"] - d["y_pred"]).abs()
    return d


def conformal_q(scores, level):
    n = len(scores)
    return np.quantile(scores, min(1.0, np.ceil((n + 1) * level) / n), method="higher")


def main():
    rows, qrows = [], []
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for a, split in zip(ax, ["by_ad", "by_model"]):
        sel, te = load(split, "_sel"), load(split, "")
        beta = float(np.median(sel["sigma"]))
        rho = spearmanr(te["sigma"], te["abs_err"]).correlation
        for level in LEVELS:
            for method, s_sel, s_te in [("constant", np.ones(len(sel)), np.ones(len(te))),
                                        ("neighbour-dispersion-normalised", sel["sigma"] + beta, te["sigma"] + beta)]:
                q = conformal_q(sel["abs_err"].to_numpy() / s_sel, level)
                half = q * np.asarray(s_te)
                cov = float((te["abs_err"].to_numpy() <= half).mean())
                yp = te["y_pred"].to_numpy()
                width_gbp = np.exp(yp + half) - np.exp(yp - half)
                rows.append(dict(split=split, level=level, method=method, coverage=cov, mean_width_log=float(2 * half.mean()),
                                 median_width_gbp=float(np.median(width_gbp)),
                                 median_rel_width=float(np.median(width_gbp / np.exp(yp))),
                                 spearman_sigma_vs_abs_error=rho, beta=beta, n_sel=len(sel), n_test=len(te)))
        te["quintile"] = pd.qcut(te["sigma"], 5, labels=False) + 1
        g = te.groupby("quintile").agg(sigma_mean=("sigma", "mean"), mae_log=("abs_err", "mean"), n=("abs_err", "size"))
        for qi, r in g.iterrows():
            qrows.append(dict(split=split, quintile=int(qi), **r.to_dict()))
        a.bar(g.index, g["mae_log"], color="#2E7D32")
        for qi, r in g.iterrows():
            a.text(qi, r["mae_log"] + 0.002, f"{r['mae_log']:.3f}", ha="center", fontsize=8)
        a.set(xlabel="neighbour price dispersion quintile (1 = neighbours agree)", ylabel="test MAE log",
              title=f"{SPLIT_TITLE[split]}\nSpearman(dispersion, |error|) = {rho:.2f}")
    fig.suptitle("Retrieval GNN: disagreement among the retrieved comparable cars flags harder predictions", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(R, "figures", "extras_gnn_uncertainty.png"), dpi=160)
    plt.close(fig)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(R, "tables", "gnn_uncertainty.csv"), index=False)
    pd.DataFrame(qrows).to_csv(os.path.join(R, "tables", "gnn_uncertainty_quintiles.csv"), index=False)
    print(t[["split", "level", "method", "coverage", "mean_width_log", "median_rel_width"]].round(3).to_string(index=False))
    print(pd.DataFrame(qrows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
