"""Clean table, features, images table and splits for the Airbnb (London) transfer experiment.

Outputs (in AIRBNB_DIR):  ads_clean.parquet, images.parquet, splits.parquet  (+ airbnb/SPLITS_FINGERPRINT.txt)

Columns of ads_clean: adv_id (= listing id as str), host_id, neighbourhood (identity, NOT a default feature),
price, log_price, NUMERIC_FEATURES, CATEGORICAL_FEATURES.
(Columns that are empty in the 2026-09-17 London snapshot are not used: host_since, instant_bookable, host response
rate/time, host acceptance rate, host_total_listings_count.)
Features never come from price, revenue, occupancy, availability or reviews (see README: leakage/ethics notes).
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from airbnb.prepare_data import AIRBNB_DIR, DL_LOG, LISTINGS, ROOT, valid_listings  # noqa: E402

SEED = 42
CENTRE = (51.5074, -0.1278)  # Charing Cross
NUMERIC_FEATURES = ["accommodates", "bedrooms", "beds", "bathrooms", "bath_shared", "latitude", "longitude",
                    "dist_centre_km", "minimum_nights", "maximum_nights", "amenities_count",
                    "host_is_superhost", "host_identity_verified", "host_has_profile_pic", "host_tenure_years",
                    "host_listings_count", "calculated_host_listings_count", "calc_host_entire_homes", "calc_host_private_rooms",
                    "calc_host_shared_rooms"]
CATEGORICAL_FEATURES = ["room_type", "property_type"]


def haversine_km(lat, lon, lat0, lon0):
    p = np.pi / 180
    a = np.sin((lat - lat0) * p / 2) ** 2 + np.cos(lat * p) * np.cos(lat0 * p) * np.sin((lon - lon0) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


def pct(s):
    return pd.to_numeric(s.astype(str).str.replace("%", "", regex=False), errors="coerce")


def tf(s):
    return s.map({"t": 1.0, "f": 0.0})


def make_features(d):
    out = pd.DataFrame(index=d.index)
    out["accommodates"] = d["accommodates"]
    out["bedrooms"], out["beds"] = d["bedrooms"], d["beds"]
    txt = d["bathrooms_text"].astype(str).str.lower()
    nb = pd.to_numeric(txt.str.extract(r"([0-9.]+)")[0], errors="coerce")
    nb = nb.fillna(pd.Series(np.where(txt.str.contains("half"), 0.5, np.nan), index=d.index))  # "Half-bath"
    out["bathrooms"] = d["bathrooms"].fillna(nb)
    out["bath_shared"] = txt.str.contains("shared").astype(float)
    out["latitude"], out["longitude"] = d["latitude"], d["longitude"]
    out["dist_centre_km"] = haversine_km(d["latitude"].to_numpy(), d["longitude"].to_numpy(), *CENTRE)
    out["minimum_nights"], out["maximum_nights"] = d["minimum_nights"], d["maximum_nights"].clip(upper=1125)
    out["amenities_count"] = d["amenities"].map(lambda s: len(json.loads(s)) if isinstance(s, str) and s.startswith("[") else np.nan)
    for c in ["host_is_superhost", "host_identity_verified", "host_has_profile_pic"]:
        out[c] = tf(d[c])
    # this snapshot has no host_since / response rates / instant_bookable (empty at the source); tenure from the new column
    out["host_tenure_years"] = d["hosts_time_as_host_years"]
    out["host_listings_count"] = d["host_listings_count"]
    out["calculated_host_listings_count"] = d["calculated_host_listings_count"]
    out["calc_host_entire_homes"] = d["calculated_host_listings_count_entire_homes"]
    out["calc_host_private_rooms"] = d["calculated_host_listings_count_private_rooms"]
    out["calc_host_shared_rooms"] = d["calculated_host_listings_count_shared_rooms"]
    for c in CATEGORICAL_FEATURES:
        out[c] = d[c]
    return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def build():
    d = valid_listings()
    log = pd.read_csv(DL_LOG)
    n_sampled, status = len(log), log["status"].value_counts().to_dict()
    ok = log[log["status"] == "ok"][["id", "md5"]]
    d = d.merge(ok, on="id", how="inner")
    n_img = len(d)
    lo, hi = np.percentile(d["price_num"], [0.5, 99.5])  # label-only filter, before splitting
    d = d[(d["price_num"] >= lo) & (d["price_num"] <= hi)].reset_index(drop=True)
    feats = make_features(d)
    ads = pd.concat([pd.DataFrame({"adv_id": d["id"].astype(str), "host_id": d["host_id"].astype(str),
                                   "neighbourhood": d["neighbourhood_cleansed"], "price": d["price_num"],
                                   "log_price": np.log(d["price_num"])}), feats], axis=1)
    imgs = pd.DataFrame({"adv_id": ads["adv_id"], "image_path": "data/airbnb/images/" + d["id"].astype(str) + ".jpg",
                         "md5": d["md5"]})
    ads.to_parquet(os.path.join(AIRBNB_DIR, "ads_clean.parquet"))
    imgs.to_parquet(os.path.join(AIRBNB_DIR, "images.parquet"))
    stats = {"listings_in_csv": int(len(pd.read_csv(LISTINGS, usecols=["id"]))), "with_price_and_photo_url": int(len(valid_listings())),
             "sampled_for_download": int(n_sampled), "download_status": status, "with_image": int(n_img),
             "price_cutoffs_0.5_99.5_pct_as_listed": [float(lo), float(hi)], "final_listings": int(len(ads)),
             "hosts": int(ads["host_id"].nunique()), "neighbourhoods": int(ads["neighbourhood"].nunique())}
    with open(os.path.join(AIRBNB_DIR, "data_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))
    from airbnb.build_splits import build_splits
    build_splits(ads, imgs)


if __name__ == "__main__":
    build()
