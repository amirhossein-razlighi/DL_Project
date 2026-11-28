"""Deep ensembles + selection of the best deep model by VAL + paired bootstrap vs XGBoost.

    uv run python airbnb/final_report.py

Ensembles (equal-weight mean of log-price predictions; members fixed in advance, not chosen on test):
  deep_ensemble_b16 : late_fusion_b16 seeds 42, 1, 2, 3, 4 (end-to-end CLIP B/16 + tabular MLP)
  deep_ensemble_mix : mean of [deep_ensemble_b16, late_fusion_l14, clip_b32_frozen_fusion_mlp, clip_l14_frozen_fusion_mlp]
"Deep" candidates = every neural model that uses the specs (not XGBoost, not photo-only). The best one per split is the
one with the lowest val MAE log. Bootstrap: 2000 paired resamples of the test listings, diff = deep - baseline.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from airbnb.bootstrap import boot  # noqa: E402
from airbnb.common import RESULTS, write_pred  # noqa: E402

SPLITS = ["random", "by_hood"]
SEEDS = ["late_fusion_b16"] + [f"late_fusion_b16_s{s}" for s in (1, 2, 3, 4)]
DEEP = ["tabular_mlp", "clip_b32_frozen_fusion_mlp", "clip_l14_frozen_fusion_mlp", "late_fusion_b16", "late_fusion_l14",
        "deep_ensemble_b16", "deep_ensemble_mix"]
BASELINES = ["xgboost_tabular", "xgboost_tabular_clip_l14_pca"]


def read(name, split, val):
    p = os.path.join(RESULTS, "val" if val else "", f"{name}_{split}.csv")
    return pd.read_csv(p).set_index("adv_id")


def mean_of(names, split, val):
    dfs = [read(n, split, val) for n in names]
    for d in dfs[1:]:
        assert d.index.equals(dfs[0].index), "member prediction files cover different listings"
    out = dfs[0][["y_true"]].copy()
    out["y_pred"] = np.mean([d["y_pred"].to_numpy() for d in dfs], 0)
    return out


def main():
    for sp in SPLITS:
        for val in (True, False):
            b16 = mean_of(SEEDS, sp, val)
            write_pred(b16.index, b16["y_true"], b16["y_pred"], "deep_ensemble_b16", sp, val=val)
            parts = [b16] + [read(n, sp, val) for n in ["late_fusion_l14", "clip_b32_frozen_fusion_mlp", "clip_l14_frozen_fusion_mlp"]]
            for d in parts[1:]:
                assert d.index.equals(b16.index)
            mix = b16[["y_true"]].copy()
            mix["y_pred"] = np.mean([d["y_pred"].to_numpy() for d in parts], 0)
            write_pred(mix.index, mix["y_true"], mix["y_pred"], "deep_ensemble_mix", sp, val=val)
    rows, sel = [], {}
    for sp in SPLITS:
        v = {n: float(np.abs(read(n, sp, True)["y_true"] - read(n, sp, True)["y_pred"]).mean()) for n in DEEP}
        sel[sp] = min(v, key=v.get)
        print(f"{sp}: val MAE log of deep candidates:", {k: round(x, 4) for k, x in v.items()}, "-> best by val:", sel[sp])
        for base in BASELINES:
            rows.append(boot(sel[sp], base, sp))
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))
    df.to_csv(os.path.join(RESULTS, "bootstrap.csv"), index=False)
    pd.Series(sel, name="best_deep_by_val").to_csv(os.path.join(RESULTS, "best_deep_by_val.csv"))


if __name__ == "__main__":
    main()
