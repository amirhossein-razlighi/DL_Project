"""Paired bootstrap (2000 resamples over test ads, seed 42) of deep model vs XGBoost.

diff = MAE_log(deep) - MAE_log(xgb) on the same test ads; negative = deep better. Also reports the MAPE difference
(percentage points). Usage: uv run python scripts/deep_vs_xgb_bootstrap.py [--by_ad MODEL] [--by_model MODEL]
Writes results/logs/deep_vs_xgb_bootstrap.csv.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.utils import SEED  # noqa: E402

XGB = {"by_ad": ["xgboost_tabular"], "by_model": ["xgboost_tabular", "xgboost_tabular_clip_pca"]}


def load(model, split):
    return pd.read_csv(os.path.join(ROOT, "results", f"{model}_{split}.csv")).set_index("adv_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--by_ad", default="deep_ensemble")
    ap.add_argument("--by_model", default="deep_ensemble")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", default="results/logs/deep_vs_xgb_bootstrap.csv", help="output CSV (relative to repo)")
    a = ap.parse_args()
    rng = np.random.default_rng(SEED)
    rows = []
    for split, deep in [("by_ad", a.by_ad), ("by_model", a.by_model)]:
        d = load(deep, split)
        for xm in XGB[split]:
            x = load(xm, split).loc[d.index]
            y = d["y_true"].to_numpy()
            assert np.allclose(y, x["y_true"].to_numpy())
            ae_d, ae_x = np.abs(d["y_pred"].to_numpy() - y), np.abs(x["y_pred"].to_numpy() - y)
            ap_d = np.abs(np.exp(d["y_pred"].to_numpy() - y) - 1) * 100
            ap_x = np.abs(np.exp(x["y_pred"].to_numpy() - y) - 1) * 100
            n = len(y)
            idx = rng.integers(0, n, (a.n, n))
            dm = ae_d[idx].mean(1) - ae_x[idx].mean(1)
            dp = ap_d[idx].mean(1) - ap_x[idx].mean(1)
            rows.append(dict(split=split, deep=deep, baseline=xm, n_test=n,
                             mae_log_deep=ae_d.mean(), mae_log_xgb=ae_x.mean(),
                             diff_mae_log=ae_d.mean() - ae_x.mean(),
                             ci_lo=np.percentile(dm, 2.5), ci_hi=np.percentile(dm, 97.5),
                             mape_deep=ap_d.mean(), mape_xgb=ap_x.mean(), diff_mape=ap_d.mean() - ap_x.mean(),
                             mape_ci_lo=np.percentile(dp, 2.5), mape_ci_hi=np.percentile(dp, 97.5),
                             p_deep_better=float((dm < 0).mean())))
    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "results/logs"), exist_ok=True)
    out.to_csv(os.path.join(ROOT, a.out), index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    main()
