"""Leakage checks for the Airbnb splits. Run: uv run python airbnb/tests/test_leakage.py"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from airbnb.build_splits import fingerprint  # noqa: E402

D = os.path.join(ROOT, "data", "airbnb")
ads = pd.read_parquet(os.path.join(D, "ads_clean.parquet"))
imgs = pd.read_parquet(os.path.join(D, "images.parquet"))
sp = pd.read_parquet(os.path.join(D, "splits.parquet"))
df = ads.merge(sp, on="adv_id", validate="one_to_one").merge(imgs[["adv_id", "md5"]], on="adv_id")


def test_one_row_per_ad():
    assert sp["adv_id"].is_unique and set(sp["adv_id"]) == set(ads["adv_id"])


def test_no_host_or_photo_across_splits():
    for col in ["split_random", "split_by_hood"]:
        d = df[df[col] != "drop"]
        for key in ["host_id", "md5"]:
            n = d.groupby(key)[col].nunique()
            assert (n == 1).all(), f"{key} straddles splits in {col}: {int((n > 1).sum())} keys"


def test_by_hood_disjoint():
    d = df[df["split_by_hood"] != "drop"]
    n = d.groupby("neighbourhood")["split_by_hood"].nunique()
    assert (n == 1).all(), "a neighbourhood appears in several parts of split_by_hood"
    assert {"train", "val", "test"} <= set(d["split_by_hood"])


def test_random_ratios():
    r = sp["split_random"].value_counts(normalize=True)
    assert abs(r["train"] - 0.70) < 0.05 and abs(r["val"] - 0.15) < 0.05 and abs(r["test"] - 0.15) < 0.05, r.to_dict()


def test_no_price_derived_features():
    from airbnb.build_data import CATEGORICAL_FEATURES, NUMERIC_FEATURES
    bad = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if any(k in c for k in ["price", "revenue", "occupancy", "review", "availab"])]
    assert not bad, bad


def test_no_empty_features():
    from airbnb.build_data import CATEGORICAL_FEATURES, NUMERIC_FEATURES
    empty = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if ads[c].isna().all()]
    assert not empty, f"all-NaN features: {empty}"


def test_fingerprint():
    want = open(os.path.join(ROOT, "airbnb", "SPLITS_FINGERPRINT.txt")).read().strip()
    assert fingerprint(sp) == want


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f()
            print("PASS", n)
    print("all tests passed")
