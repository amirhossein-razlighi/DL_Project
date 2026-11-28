"""Paired analysis: does adding the photo reduce test MAE log? Paired bootstrap over test ads.

diff = MAE_log(without photo) - MAE_log(with photo); positive = the photo helps.
Usage: uv run python scripts/photo_added_value.py [--results-dir results]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import REPO_ROOT  # noqa: E402

# (with photo, without photo)
PAIRS = [("clip_b32_frozen_fusion_mlp", "tabular_mlp_frozen"),
         ("xgboost_tabular_clip_pca", "xgboost_tabular"),
         ("xgboost_tabular_dinov2_pca", "xgboost_tabular")]
N_BOOT, SEED = 1000, 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=os.path.join(REPO_ROOT, "results"))
    R = ap.parse_args().results_dir
    rows = []
    for with_photo, without in PAIRS:
        for split in ["by_ad", "by_model"]:
            fa, fb = (os.path.join(R, f"{m}_{split}.csv") for m in (with_photo, without))
            if not (os.path.exists(fa) and os.path.exists(fb)):
                continue
            a, b = pd.read_csv(fa).set_index("adv_id"), pd.read_csv(fb).set_index("adv_id")
            assert a.index.equals(b.index), "different test ads"
            ea, eb = (a["y_true"] - a["y_pred"]).abs().to_numpy(), (b["y_true"] - b["y_pred"]).abs().to_numpy()
            d = eb - ea
            rng = np.random.default_rng(SEED)
            boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(N_BOOT)])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            rows.append(dict(split=split, with_photo=with_photo, without_photo=without, n_ads=len(d),
                             mae_log_without=eb.mean(), mae_log_with=ea.mean(), diff=d.mean(),
                             ci_low=lo, ci_high=hi, significant=bool(lo > 0 or hi < 0)))
    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(R, "logs"), exist_ok=True)
    out.to_csv(os.path.join(R, "logs", "photo_added_value.csv"), index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
