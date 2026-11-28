"""Airbnb (Inside Airbnb, London) data preparation: listings -> clean table + main photos.

    uv run python airbnb/prepare_data.py download     # login node only (needs internet): listings.csv.gz + photos
    uv run python airbnb/prepare_data.py build        # clean table, outlier filter, features, images.parquet

Data lives in AIRBNB_DIR (default data/airbnb, a symlink to /scratch in our setup; gitignored).
Source: https://insideairbnb.com/get-the-data/ (CC BY 4.0), London, snapshot 2026-09-17.
Photos: `picture_url` only (the main listing photo), at most N_LISTINGS listings, polite throttled download.
"""
import argparse
import concurrent.futures as cf
import hashlib
import io
import os
import sys
import time
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
AIRBNB_DIR = os.environ.get("AIRBNB_DIR", os.path.join(ROOT, "data", "airbnb"))
LISTINGS_URL = "https://data.insideairbnb.com/united-kingdom/england/london/2026-09-17/data/listings.csv.gz"
LISTINGS = os.path.join(AIRBNB_DIR, "listings_london.csv.gz")
IMG_DIR = os.path.join(AIRBNB_DIR, "images")
DL_LOG = os.path.join(AIRBNB_DIR, "download_status.csv")
UA = "dl-research-client/1.0 (academic coursework; throttled)"
SEED, N_LISTINGS, WORKERS, MAX_SIDE = 42, 30000, 6, 320

# Columns that are derived from price / revenue / demand are NEVER used (see airbnb/README.md):
EXCLUDED_PRICE_DERIVED = ["price", "price_quote_checkin_date", "price_quote_checkout_date", "price_quote_total_price",
                          "price_quote_price_per_night", "price_quote_raw", "estimated_revenue_l365d",
                          "estimated_occupancy_l365d"]


def parse_money(s):
    return pd.to_numeric(s.astype(str).str.replace(r"[$,£]", "", regex=True), errors="coerce")


def valid_listings():
    d = pd.read_csv(LISTINGS, low_memory=False)
    d["price_num"] = parse_money(d["price"])
    d = d[d["price_num"].notna() & (d["price_num"] > 0) & d["picture_url"].notna()]
    return d.reset_index(drop=True)


def fetch(url, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=25) as r:
                return r.read()
        except Exception:
            time.sleep(1.5 * (k + 1))
    return None


def download_one(row):
    from PIL import Image
    lid, url = int(row[0]), row[1]
    path = os.path.join(IMG_DIR, f"{lid}.jpg")
    raw = fetch(url)
    if raw is None:
        return lid, "fail_http", None
    try:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        im.thumbnail((MAX_SIDE, MAX_SIDE))
        im.save(path, quality=90)
    except Exception:
        return lid, "fail_decode", None
    return lid, "ok", hashlib.md5(raw).hexdigest()


def download():
    os.makedirs(IMG_DIR, exist_ok=True)
    if not os.path.exists(LISTINGS):
        req = urllib.request.Request(LISTINGS_URL, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=120) as r, open(LISTINGS, "wb") as f:
            f.write(r.read())
    d = valid_listings()
    print(f"listings with a valid price and a photo url: {len(d)}", flush=True)
    d = d.sample(min(N_LISTINGS, len(d)), random_state=SEED).reset_index(drop=True)
    old = pd.read_csv(DL_LOG) if os.path.exists(DL_LOG) else pd.DataFrame(columns=["id", "status", "md5"])
    done = {int(i): (s, m) for i, s, m in zip(old["id"], old["status"], old["md5"])}
    todo = [(r.id, r.picture_url) for r in d.itertuples() if int(r.id) not in done]
    print(f"sampled {len(d)}; already attempted {len(done)}; to do {len(todo)}", flush=True)
    rows, t0 = [], time.time()
    with cf.ThreadPoolExecutor(WORKERS) as ex:
        for i, (lid, st, md5) in enumerate(ex.map(download_one, todo), 1):
            rows.append((lid, st, md5))
            if i % 1000 == 0:
                print(f"  {i}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
                pd.DataFrame(list(done_rows(done)) + rows, columns=["id", "status", "md5"]).to_csv(DL_LOG, index=False)
    pd.DataFrame(list(done_rows(done)) + rows, columns=["id", "status", "md5"]).to_csv(DL_LOG, index=False)
    s = pd.read_csv(DL_LOG)["status"].value_counts().to_dict()
    print("download status:", s, flush=True)


def done_rows(done):
    return [(i, s, m) for i, (s, m) in done.items()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["download", "build"])
    a = ap.parse_args()
    if a.step == "download":
        download()
    else:
        from airbnb.build_data import build
        build()
