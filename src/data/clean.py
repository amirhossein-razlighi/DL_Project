"""Load the DVM-CAR Ad table, parse/clean it and join it to the front-view images."""
import hashlib
import os

import numpy as np
import pandas as pd

from src.data.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES

RAW_DIR = "data/raw"
AD_TABLE = f"{RAW_DIR}/tables_V2.0/Ad_table (extra).csv"
IMAGE_DIR = f"{RAW_DIR}/Confirmed_fronts/confirmed_fronts"


def load_ad_table(path=AD_TABLE):
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    return df


def _md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def list_images(image_dir=IMAGE_DIR):
    """Scan front images -> DataFrame(adv_id, image_path, image_idx, md5). Paths relative to repo root."""
    rows = []
    for root, _, files in os.walk(image_dir):
        for fn in files:
            if not fn.endswith(".jpg"):
                continue
            # maker $$ genmodel $$ reg_year $$ color $$ genmodel_id $$ adv_num $$ image_k
            parts = fn[:-4].split("$$")
            genmodel_id, adv_num, k = parts[4], parts[5], parts[6]
            path = os.path.join(root, fn)
            rows.append((f"{genmodel_id}$${adv_num}", path, int(k.replace("image_", "")), _md5(path)))
    out = pd.DataFrame(rows, columns=["adv_id", "image_path", "image_idx", "md5"])
    return out.sort_values(["adv_id", "image_idx"]).reset_index(drop=True)


def drop_placeholder_images(images, verbose=True):
    """Drop photos whose exact bytes appear under more than one car model (genmodel_id).
    These are dealer placeholders / wrong labels (e.g. one photo filed under Audi, BMW and Land Rover)."""
    gid = images["adv_id"].str.split("$$", regex=False).str[0]
    n_models = gid.groupby(images["md5"]).transform("nunique")
    bad = n_models > 1
    if verbose:
        print(f"  placeholder photos (same file under >1 car model) dropped: {int(bad.sum()):,} images, "
              f"{images.loc[bad, 'md5'].nunique():,} distinct files")
    return images[~bad].reset_index(drop=True)


def photo_groups(adv_ids, images):
    """Group id per ad: ads that share an identical photo (relisted cars, reused stock photos)
    end up in the same group, so they always land in the same split. Union-find over shared md5s."""
    parent = {a: a for a in adv_ids}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    im = images[images["adv_id"].isin(parent)]
    for ids in im.groupby("md5")["adv_id"].unique():
        root = find(ids[0])
        for other in ids[1:]:
            parent[find(other)] = root
    roots = pd.Series([find(a) for a in adv_ids])
    return pd.factorize(roots)[0]


def _num(s):
    """First number in strings like '2.0L', '179 mph', ' 140*', '1,200'."""
    s = s.astype(str).str.replace(",", "", regex=False)
    return pd.to_numeric(s.str.extract(r"(-?\d+\.?\d*)")[0], errors="coerce")


def normalize_fuel(x):
    if not isinstance(x, str):
        return np.nan
    x = " ".join(x.split()).lower()
    if "plug-in" in x:
        return "Plug-in Hybrid"
    if "hybrid" in x:
        return "Hybrid"
    if x in ("petrol", "diesel", "electric"):
        return x.capitalize()
    return "Other"


def clean_ads(raw, images, verbose=True):
    """raw: Ad table (stripped column names); images: images DataFrame. Returns ads_clean."""
    def log(msg, n):
        if verbose:
            print(f"  {msg:<58s} {n:>8,d}")

    log("ads in table", len(raw))
    df = raw.rename(columns=str.lower)
    df = df[df["adv_id"].isin(set(images["adv_id"]))].copy()
    log("ads with >=1 front image", len(df))
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df[df["price"].notna()].copy()
    log("... with valid price", len(df))
    lo, hi = df["price"].quantile([0.005, 0.995])
    df = df[(df["price"] >= lo) & (df["price"] <= hi)].copy()
    log(f"... price within 0.5-99.5 pct (GBP {lo:,.0f} - {hi:,.0f})", len(df))
    df["log_price"] = np.log(df["price"])

    for c in ["runned_miles", "engin_size", "average_mpg", "top_speed", "annual_tax"]:
        df[c] = _num(df[c])
    for c in ["engine_power", "reg_year", "adv_year", "adv_month", "seat_num", "door_num",
              "wheelbase", "height", "width", "length"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["age"] = df["adv_year"] + (df["adv_month"] - 1) / 12 - df["reg_year"]

    impossible = {"runned_miles": (df["runned_miles"] > 1_000_000) | (df["runned_miles"] < 0),
                  "age": df["age"] < -1,
                  "engin_size": df["engin_size"] > 10}
    for c, m in impossible.items():
        if verbose:
            print(f"  impossible {c} -> NaN: {int(m.sum()):,}")
        df.loc[m, c] = np.nan

    df["fuel_type"] = df["fuel_type"].map(normalize_fuel)
    for c in ["bodytype", "gearbox", "color"]:
        df[c] = df[c].map(lambda v: " ".join(v.split()) if isinstance(v, str) else np.nan)

    cols = (["adv_id", "maker", "genmodel", "genmodel_id", "price", "log_price"]
            + NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    return df[cols].reset_index(drop=True)


def _split_groups(groups, idx, fracs, names, rng):
    """Assign whole groups (photo groups) of the rows `idx` to splits, filling each split up to its
    fraction of rows in a random group order. Returns {row index: split name}."""
    g = groups[idx]
    uniq = rng.permutation(np.unique(g))
    sizes = pd.Series(g).value_counts()
    targets = np.cumsum(fracs) * len(idx)
    out_group, filled, k = {}, 0, 0
    for grp in uniq:
        while k < len(names) - 1 and filled >= targets[k]:
            k += 1
        out_group[grp] = names[k]
        filled += sizes[grp]
    return {i: out_group[gr] for i, gr in zip(idx, g)}


def make_splits(ads, images, seed=42):
    """split_by_ad: 70/15/15 over photo groups (an ad, plus any ads sharing an identical photo).
    split_by_model: 12% of genmodels -> test; remaining ads 85/15 train/val, again by photo group."""
    n = len(ads)
    groups = photo_groups(ads["adv_id"].tolist(), images)

    rng = np.random.RandomState(seed)
    a = _split_groups(groups, np.arange(n), [0.70, 0.15, 0.15], ["train", "val", "test"], rng)
    by_ad = np.array([a[i] for i in range(n)], dtype=object)

    rng = np.random.RandomState(seed)
    models = np.array(sorted(ads["genmodel_id"].unique()))
    test_models = set(rng.permutation(models)[:int(round(0.12 * len(models)))])
    in_test = ads["genmodel_id"].isin(test_models).to_numpy()
    by_model = np.empty(n, dtype=object)
    by_model[in_test] = "test"
    b = _split_groups(groups, np.where(~in_test)[0], [0.85, 0.15], ["train", "val"], rng)
    for i, s in b.items():
        by_model[i] = s
    return pd.DataFrame({"adv_id": ads["adv_id"].to_numpy(), "split_by_ad": by_ad,
                         "split_by_model": by_model})


def build_all(limit_ads=None, verbose=True):
    """Returns (ads_clean, images, splits)."""
    raw = load_ad_table()
    images = list_images()
    if verbose:
        print(f"  front images found {len(images):,}")
    images = drop_placeholder_images(images, verbose)
    ads = clean_ads(raw, images, verbose)
    if limit_ads:
        ads = ads.sample(n=min(limit_ads, len(ads)), random_state=42).reset_index(drop=True)
        if verbose:
            print(f"  --limit-ads: kept {len(ads):,}")
    images = images[images["adv_id"].isin(set(ads["adv_id"]))].reset_index(drop=True)
    return ads, images, make_splits(ads, images)
