"""Best deep model by VAL over ALL deep models (the first Airbnb round and the PLR round) + paired bootstrap vs XGBoost.

    uv run python airbnb/final_report_plr.py

The selection rule is the same as airbnb/final_report.py: the neural model that uses the specs with the lowest val MAE log
(random: official val; by_hood: neighbourhood-disjoint val). Candidates = the old list + the PLR round
(mlp_plr, mlp_plr_clip_id, mlp_plr_clipl14_id, deep_ensemble_plr, late_fusion_plr_b16). It does not change any earlier file:
results go to airbnb/results/bootstrap_plr.csv and airbnb/results/deep_val_ranking.csv.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from airbnb.bootstrap import boot  # noqa: E402
from airbnb.common import RESULTS  # noqa: E402
from airbnb.final_report import BASELINES, DEEP as OLD  # noqa: E402

NEW = ["mlp_plr", "mlp_plr_clip_id", "mlp_plr_clipl14_id", "deep_ensemble_plr", "late_fusion_plr_b16"]
SPLITS = ["random", "by_hood"]


def val_mae(name, split):
    p = os.path.join(RESULTS, "val", f"{name}_{split}.csv")
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    return float(np.abs(d["y_true"] - d["y_pred"]).mean())


def main():
    rows, rank = [], []
    for sp in SPLITS:
        v = {n: val_mae(n, sp) for n in OLD + NEW}
        v = {n: x for n, x in v.items() if x is not None}
        order = sorted(v, key=v.get)
        for n in order:
            rank.append(dict(split=sp, model=n, round="plr" if n in NEW else "first", val_mae_log=round(v[n], 4)))
        best = order[0]
        print(f"{sp}: best deep by val over ALL deep models = {best} (val {v[best]:.4f}); ranking:",
              [(n, round(v[n], 4)) for n in order])
        best_old = min([n for n in OLD if n in v], key=v.get)
        print(f"   (best of the first round by val was {best_old}, val {v[best_old]:.4f})")
        for base in BASELINES:
            rows.append(boot(best, base, sp))
        if best != best_old:
            rows.append(boot(best, best_old, sp))  # context: new pick vs the first-round pick
    pd.DataFrame(rank).to_csv(os.path.join(RESULTS, "deep_val_ranking.csv"), index=False)
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(df.round(4).to_string(index=False))
    df.to_csv(os.path.join(RESULTS, "bootstrap_plr.csv"), index=False)


if __name__ == "__main__":
    main()
