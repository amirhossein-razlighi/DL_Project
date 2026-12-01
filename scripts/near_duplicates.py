"""Near-duplicate photos across train and test (not byte-identical, so not caught by the MD5 photo groups of the splits).

    uv run python scripts/near_duplicates.py

For every test ad: the maximum cosine similarity between its photo (ad-mean CLIP B/32 embedding, L2-normalised) and any
training ad's photo. Test ads above a threshold (0.97 / 0.99) are "near-duplicate" (e.g. a dealer's re-encoded or
re-cropped relisting, or the same stock photo template). Reports their share and each model's test error on them vs the
rest, so that any advantage of retrieval on near-duplicates is visible. Output: results/tables/near_duplicates.csv.
"""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = ["retrieval_gnn_ensemble", "deep_ensemble", "deep_ensemble_l14", "xgboost_tabular", "xgboost_tabular_clip_pca"]


def ad_emb():
    emb = np.load(os.path.join(ROOT, "data", "emb", "clip_b32.npy")).astype(np.float32)
    idx = pd.read_parquet(os.path.join(ROOT, "data", "emb", "clip_b32_index.parquet"))
    m = pd.DataFrame(emb).assign(adv_id=idx["adv_id"].to_numpy()).groupby("adv_id").mean()
    return m.div(np.linalg.norm(m.to_numpy(), axis=1), axis=0)


def main():
    E = ad_emb()
    sp = pd.read_parquet(os.path.join(ROOT, "data", "splits.parquet"))
    rows = []
    for split in ("by_ad", "by_model"):
        col = f"split_{split}"
        tr, te = sp.loc[sp[col] == "train", "adv_id"], sp.loc[sp[col] == "test", "adv_id"]
        A, B = E.loc[te].to_numpy(), E.loc[tr].to_numpy()
        mx = np.concatenate([(A[i:i + 2048] @ B.T).max(1) for i in range(0, len(A), 2048)])
        mx = pd.Series(mx, index=te.to_numpy())
        for thr in (0.97, 0.99):
            near = mx >= thr
            r = dict(split=split, threshold=thr, n_test=len(mx), share_near_duplicate=float(near.mean()))
            for m in MODELS:
                f = os.path.join(ROOT, "results", f"{m}_{split}.csv")
                if not os.path.exists(f):
                    continue
                d = pd.read_csv(f, dtype={"adv_id": str}).set_index("adv_id").loc[mx.index]
                e = (d["y_pred"] - d["y_true"]).abs()
                r[f"{m}/mae_near"] = float(e[near.to_numpy()].mean()) if near.any() else np.nan
                r[f"{m}/mae_rest"] = float(e[~near.to_numpy()].mean())
            rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(ROOT, "results", "tables", "near_duplicates.csv"), index=False)
    print(t.round(4).T.to_string())


if __name__ == "__main__":
    main()
