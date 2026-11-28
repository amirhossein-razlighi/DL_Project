"""Leakage / sanity tests. Run: uv run python tests/test_splits.py [data_dir]"""
import sys

import numpy as np
import pandas as pd

DATA = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "data"


def _load():
    return (pd.read_parquet(f"{DATA}/ads_clean.parquet"), pd.read_parquet(f"{DATA}/images.parquet"),
            pd.read_parquet(f"{DATA}/splits.parquet"))


def test_ids_unique_and_consistent():
    ads, images, splits = _load()
    assert splits["adv_id"].is_unique
    assert ads["adv_id"].is_unique
    assert set(ads["adv_id"]) == set(splits["adv_id"])
    assert set(images["adv_id"]) <= set(ads["adv_id"])
    assert set(ads["adv_id"]) <= set(images["adv_id"]), "every ad must have an image"


def test_splits_disjoint_and_valid():
    _, _, splits = _load()
    for col in ["split_by_ad", "split_by_model"]:
        assert set(splits[col].unique()) == {"train", "val", "test"}
        a, b, c = [set(splits.loc[splits[col] == s, "adv_id"]) for s in ["train", "val", "test"]]
        assert not (a & b) and not (a & c) and not (b & c)


def test_by_ad_ratios():
    _, _, splits = _load()
    f = splits["split_by_ad"].value_counts(normalize=True)
    for s, t in [("train", .70), ("val", .15), ("test", .15)]:
        assert abs(f[s] - t) <= 0.01, (s, f[s])


def test_by_model_no_leak():
    ads, _, splits = _load()
    m = ads.merge(splits, on="adv_id")
    g = {s: set(m.loc[m.split_by_model == s, "genmodel_id"]) for s in ["train", "val", "test"]}
    assert not (g["test"] & g["train"]) and not (g["test"] & g["val"])
    frac = len(g["test"]) / m["genmodel_id"].nunique()
    assert abs(frac - 0.12) <= 0.02, frac


def test_prices():
    ads, _, _ = _load()
    assert np.isfinite(ads["log_price"]).all()
    assert np.allclose(ads["log_price"], np.log(ads["price"]))
    if len(ads) > 5000:  # percentile cutoffs only meaningful on the full set
        assert 400 < ads["price"].min() and ads["price"].max() < 200_000


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
    print("all tests passed")
