"""Results table for the Airbnb experiments: one row per model, test metrics for both splits.
    uv run python airbnb/make_table.py   -> airbnb/results/main_table.{md,csv}
MAE in listed price units (Inside Airbnb lists prices with a $ sign), not converted."""
import glob
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from airbnb.common import RESULTS, metrics  # noqa: E402

LADDER = ["mean_baseline", "xgboost_tabular", "xgboost_tabular_hood", "tabular_mlp", "clip_b32_probe_mlp",
          "clip_l14_probe_mlp", "xgboost_tabular_clip_b32_pca", "xgboost_tabular_clip_l14_pca",
          "clip_b32_frozen_fusion_mlp", "clip_l14_frozen_fusion_mlp", "clip_finetune_b16", "clip_finetune_l14",
          "late_fusion_b16", "late_fusion_l14", "mlp_plr", "mlp_plr_clip_id", "mlp_plr_clipl14_id", "deep_ensemble_plr",
          "late_fusion_plr_b16"]
rows = {}
for f in glob.glob(os.path.join(RESULTS, "*.csv")):
    m = re.fullmatch(r"(.+)_(random|by_hood)\.csv", os.path.basename(f))
    if not m:
        continue
    x = metrics(f)
    rows.setdefault(m.group(1), {})[m.group(2)] = x
order = [n for n in LADDER if n in rows] + sorted(n for n in rows if n not in LADDER)
out = []
for n in order:
    r = {"model": n}
    for sp in ["random", "by_hood"]:
        x = rows[n].get(sp)
        r.update({f"{sp}_mae": round(x["mae_gbp"], 1) if x else None, f"{sp}_mape": round(x["mape"], 1) if x else None,
                  f"{sp}_mae_log": round(x["mae_log"], 4) if x else None, f"{sp}_r2_log": round(x["r2_log"], 3) if x else None})
    out.append(r)
df = pd.DataFrame(out)
df.to_csv(os.path.join(RESULTS, "main_table.csv"), index=False)
md = ["| model | random MAE | random MAPE % | random MAE log | by_hood MAE | by_hood MAPE % | by_hood MAE log |", "|---|--:|--:|--:|--:|--:|--:|"]
for r in out:
    md.append(f"| {r['model']} | {r['random_mae']} | {r['random_mape']} | {r['random_mae_log']} | {r['by_hood_mae']} | {r['by_hood_mape']} | {r['by_hood_mae_log']} |")
open(os.path.join(RESULTS, "main_table.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
