"""How well does the zero-shot VLM recognise the car from its photo? (reads data/vlm/describe.parquet from vlm/describe.py)

    uv run python scripts/vlm_recognition.py

Make accuracy = the VLM's make equals the true maker (case and punctuation ignored). Model accuracy = make correct and the
VLM's model name contains, or is contained in, the true genmodel name. Also the Spearman correlation and MAPE of the VLM's
own photo-only price guess. Reported on all ads and on each split's test set. Output: results/tables/vlm_recognition.csv.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def norm(x):
    return x.fillna("").str.lower().str.replace(r"[^a-z0-9]", "", regex=True)


def main():
    a = pd.read_parquet(os.path.join(ROOT, "data", "ads_clean.parquet"))[["adv_id", "maker", "genmodel", "log_price"]]
    s = pd.read_parquet(os.path.join(ROOT, "data", "splits.parquet"))
    d = pd.read_parquet(os.path.join(ROOT, "data", "vlm", "describe.parquet")).drop_duplicates("adv_id")
    d = d.merge(a, on="adv_id").merge(s, on="adv_id")
    d["make_ok"] = norm(d["make"]) == norm(d["maker"])
    gm, md = norm(d["genmodel"]), norm(d["model"])
    d["model_ok"] = d["make_ok"] & np.array([len(m) > 0 and (g in m or m in g) for g, m in zip(gm, md)])
    rows = []
    sets = [("all ads", d)] + [(f"{c[6:]} test", d[d[c] == "test"]) for c in s.columns if c.startswith("split_")]
    for name, t in sets:
        ok = t["vlm_price"].notna() & (t["vlm_price"] > 0)
        p, y = t.loc[ok, "vlm_price"].to_numpy(float), np.exp(t.loc[ok, "log_price"].to_numpy())
        rows.append(dict(subset=name, n=len(t), make_accuracy=t["make_ok"].mean(), model_accuracy=t["model_ok"].mean(),
                         price_parsed=ok.mean(), price_spearman=spearmanr(np.log(p), np.log(y)).correlation,
                         price_mape=100 * np.mean(np.abs(p - y) / y)))
    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(ROOT, "results", "tables"), exist_ok=True)
    out.to_csv(os.path.join(ROOT, "results", "tables", "vlm_recognition.csv"), index=False)
    print(out.round(3).to_string(index=False))
    print(d["segment"].value_counts().to_string())


if __name__ == "__main__":
    main()
