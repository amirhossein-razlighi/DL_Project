"""Leakage checks for the retrieval GNN (scripts/run_retrieval_gnn.py). Run: uv run python tests/test_retrieval_gnn_leakage.py

1. The candidate pool (whose labels the model reads) contains only training ads: no val, test or internal-val ad.
2. by_model: no genmodel of the test (or of the internal val) is in the pool, so test-time neighbours are other car models.
3. Every training query's own photo group (itself and any identical-photo relisting) is masked out of its neighbours.
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_retrieval_gnn as rg  # noqa: E402

G = {s: rg.Graph(s) for s in ("by_ad", "by_model")}


def test_pool_is_train_only():
    sp = pd.read_parquet(os.path.join(ROOT, "data", "splits.parquet")).set_index("adv_id")
    for s, g in G.items():
        pool = set(g.d.P["fit"]["adv_id"])
        assert set(sp.loc[list(pool), f"split_{s}"]) == {"train"}, s
        for p in [q for q in ("val", "test", "ival") if q in g.d.P]:
            assert not pool & set(g.d.P[p]["adv_id"]), f"{s}: {p} ads in the candidate pool"


def test_by_model_test_models_not_in_pool():
    g = G["by_model"]
    pool_gm = set(g.d.P["fit"]["genmodel_id"])
    for p in ("test", "ival"):
        assert not pool_gm & set(g.d.P[p]["genmodel_id"]), f"{p} genmodels present in the pool"


def test_self_group_masked():
    for s, g in G.items():
        grp = g.grp.numpy()
        idx = np.random.default_rng(0).choice(len(grp), 256, replace=False)
        mask = grp[None, :] == grp[idx][:, None]  # the rule used in train()
        assert mask[np.arange(len(idx)), idx].all(), s  # every query masks itself
        # every ad sharing a photo md5 with the query is masked
        im = pd.read_parquet(os.path.join(ROOT, "data", "images.parquet"))
        fit_ids = g.d.P["fit"]["adv_id"].to_numpy()
        pos = {a: i for i, a in enumerate(fit_ids)}
        im = im[im["adv_id"].isin(pos)]
        dup = im[im.duplicated("md5", keep=False)]
        for _, d in dup.groupby("md5"):
            members = [pos[a] for a in d["adv_id"].unique()]
            assert len(set(grp[members])) == 1, f"{s}: identical photo split across groups"


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("PASS", n)
    print("all tests passed")
