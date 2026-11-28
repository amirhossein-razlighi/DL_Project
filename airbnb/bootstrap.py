"""Paired bootstrap (2000 resamples over test listings, seed 42) of MAE log: deep model minus baseline.
diff < 0 means the deep model is better. Also MAPE difference (percentage points).

    uv run python airbnb/bootstrap.py --deep NAME [--deep-by_hood NAME2] [--baseline xgboost_tabular] [--out FILE]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from airbnb.common import RESULTS, SEED  # noqa: E402


def load(name, split):
    return pd.read_csv(os.path.join(RESULTS, f"{name}_{split}.csv")).set_index("adv_id")


def boot(deep, base, split, n=2000):
    a, b = load(deep, split), load(base, split)
    ids = a.index.intersection(b.index)
    assert len(ids) == len(a) == len(b), (len(ids), len(a), len(b))
    y = a.loc[ids, "y_true"].to_numpy()
    ad, ab = np.abs(a.loc[ids, "y_pred"].to_numpy() - y), np.abs(b.loc[ids, "y_pred"].to_numpy() - y)
    pd_, pb = 100 * np.abs(np.exp(a.loc[ids, "y_pred"].to_numpy() - y) - 1), 100 * np.abs(np.exp(b.loc[ids, "y_pred"].to_numpy() - y) - 1)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(ids), (n, len(ids)))
    d = (ad[idx] - ab[idx]).mean(1)
    dm = (pd_[idx] - pb[idx]).mean(1)
    return dict(split=split, deep=deep, baseline=base, n_test=len(ids), mae_log_deep=ad.mean(), mae_log_base=ab.mean(),
                diff_mae_log=ad.mean() - ab.mean(), ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5),
                mape_deep=pd_.mean(), mape_base=pb.mean(), diff_mape=pd_.mean() - pb.mean(),
                mape_ci_lo=np.percentile(dm, 2.5), mape_ci_hi=np.percentile(dm, 97.5))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", required=True, help="deep model name used for the random split")
    ap.add_argument("--deep-by_hood", default=None, help="deep model name for by_hood (default: same)")
    ap.add_argument("--baseline", default="xgboost_tabular")
    ap.add_argument("--out", default=os.path.join(RESULTS, "bootstrap.csv"))
    a = ap.parse_args()
    rows = [boot(a.deep, a.baseline, "random"), boot(a.deep_by_hood or a.deep, a.baseline, "by_hood")]
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))
    df.to_csv(a.out, index=False)
