"""Paired bootstrap over test ads (2000 resamples, seed 42) for any pairs of saved models.

    uv run python scripts/paired_bootstrap.py --pairs by_model:retrieval_gnn_ensemble:deep_ensemble ... --out results/logs/X.csv

Each pair is <split>:<model A>:<model B>, read from results/<model>_<split>.csv. diff = metric(A) - metric(B) on the same
resampled test ads; negative = A better. Reports MAE log and MAPE (percentage points) with 95% intervals and the share
of resamples in which A is better.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def load(model, split):
    return pd.read_csv(os.path.join(ROOT, "results", f"{model}_{split}.csv"), dtype={"adv_id": str}).set_index("adv_id")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--out", required=True, help="output CSV (relative to repo)")
    a = ap.parse_args()
    rows = []
    for pair in a.pairs:
        split, ma, mb = pair.split(":")
        A, B = load(ma, split), load(mb, split)
        B = B.loc[A.index]
        assert np.allclose(A["y_true"], B["y_true"])
        y = A["y_true"].to_numpy()
        ea, eb = np.abs(A["y_pred"].to_numpy() - y), np.abs(B["y_pred"].to_numpy() - y)
        pa = 100 * np.abs(np.exp(A["y_pred"].to_numpy() - y) - 1)
        pb = 100 * np.abs(np.exp(B["y_pred"].to_numpy() - y) - 1)
        rng = np.random.default_rng(42)
        idx = rng.integers(0, len(y), (a.n, len(y)))
        dm = ea[idx].mean(1) - eb[idx].mean(1)
        dp = pa[idx].mean(1) - pb[idx].mean(1)
        rows.append(dict(split=split, model_a=ma, model_b=mb, n=len(y), mae_log_a=ea.mean(), mae_log_b=eb.mean(),
                         diff_mae_log=ea.mean() - eb.mean(), ci_lo=np.quantile(dm, 0.025), ci_hi=np.quantile(dm, 0.975),
                         p_a_better=(dm < 0).mean(), mape_a=pa.mean(), mape_b=pb.mean(), diff_mape=pa.mean() - pb.mean(),
                         mape_ci_lo=np.quantile(dp, 0.025), mape_ci_hi=np.quantile(dp, 0.975)))
    t = pd.DataFrame(rows)
    out = os.path.join(ROOT, a.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t.to_csv(out, index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
