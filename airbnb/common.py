"""Shared helpers for the Airbnb experiments: data loading, prediction files, metrics."""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data.features import TabularPreprocessor  # noqa: E402
from src.evaluate import compute_metrics  # noqa: E402

DATA = os.path.join(ROOT, "data", "airbnb")
RESULTS = os.path.join(ROOT, "airbnb", "results")
SPLITS = {"random": "split_random", "by_hood": "split_by_hood"}
SEED = 42


def load_split(split):
    """dict part -> DataFrame (ads + features + image_path + md5); rows with split 'drop' are removed."""
    ads = pd.read_parquet(os.path.join(DATA, "ads_clean.parquet"))
    sp = pd.read_parquet(os.path.join(DATA, "splits.parquet"))
    im = pd.read_parquet(os.path.join(DATA, "images.parquet"))
    df = ads.merge(sp[["adv_id", SPLITS[split]]], on="adv_id", validate="one_to_one") \
            .merge(im[["adv_id", "image_path"]], on="adv_id", validate="one_to_one")
    df = df.rename(columns={SPLITS[split]: "part"})
    return {p: df[df["part"] == p].reset_index(drop=True) for p in ["train", "val", "test"]}


def write_pred(ids, y_true, y_pred, name, split, val=False, out_dir=RESULTS):
    """airbnb/results/<model>_<split>.csv (val: airbnb/results/val/...) with columns adv_id, y_true, y_pred (log price)."""
    d = os.path.join(out_dir, "val") if val else out_dir
    os.makedirs(d, exist_ok=True)
    df = pd.DataFrame({"adv_id": list(map(str, ids)), "y_true": np.asarray(y_true, float), "y_pred": np.asarray(y_pred, float)})
    assert np.isfinite(df[["y_true", "y_pred"]].to_numpy()).all()
    path = os.path.join(d, f"{name}_{split}.csv")
    df.to_csv(path, index=False)
    return path


def metrics(path):
    d = pd.read_csv(path)
    return compute_metrics(d["y_true"].to_numpy(), d["y_pred"].to_numpy())


def load_emb(name):
    emb = np.load(os.path.join(DATA, "emb", f"{name}.npy")).astype(np.float32)
    ids = pd.read_parquet(os.path.join(DATA, "emb", f"{name}_index.parquet"))["adv_id"].astype(str).to_numpy()
    return pd.DataFrame(emb, index=ids)


class ClippedPreprocessor(TabularPreprocessor):
    """TabularPreprocessor + clip every output column to [-5, 5] (standardized numerics; one-hot/flag columns are 0/1 so
    unaffected). Needed for the neural models: a host with ~158 sd on host_listings_count in the held-out
    neighbourhoods made unclipped inputs extrapolate (v1 results in airbnb/results/v1_unclipped). Trees ignore it."""

    def transform(self, df):
        return np.clip(super().transform(df), -5.0, 5.0).astype(np.float32)
