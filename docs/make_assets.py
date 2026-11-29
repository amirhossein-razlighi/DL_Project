"""Build the website/README image assets from the repo's own data (matplotlib + PIL only).

Run from the repo root:  uv run python docs/make_assets.py
Needs data/ads_clean.parquet, data/images.parquet, data/raw/ (see README) and the Grad-CAM figure in results/figures/.
Writes: docs/assets/img/cars/*.jpg, docs/assets/img/cars.json, docs/assets/img/gradcam.jpg, docs/assets/img/banner.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "img"
CARS = OUT / "cars"
CARS.mkdir(parents=True, exist_ok=True)

ads = pd.read_parquet(ROOT / "data" / "ads_clean.parquet")
imgs = pd.read_parquet(ROOT / "data" / "images.parquet")
df = ads.merge(imgs.sort_values("image_idx").drop_duplicates("adv_id"), on="adv_id")

# 12 diverse cars: one per price band, distinct makers, preferring a spread of body types, fixed seed.
bands = [(995, 3000), (3000, 5000), (5000, 7500), (7500, 10000), (10000, 14000), (14000, 19000),
         (19000, 26000), (26000, 35000), (35000, 50000), (50000, 70000), (70000, 100000), (100000, 140000)]
want_body = ["Hatchback", "Saloon", "SUV", "Estate", "Hatchback", "SUV", "Saloon", "Coupe", "SUV", "Saloon", "Coupe", "SUV"]
chosen, used = [], set()
for (lo, hi), body in zip(bands, want_body):
    pool = df[(df.price >= lo) & (df.price < hi) & (~df.maker.isin(used))]
    sub = pool[pool.bodytype == body]
    pool = sub if len(sub) >= 3 else pool
    row = pool.sample(1, random_state=7).iloc[0]
    used.add(row.maker)
    chosen.append(row)

meta = []
for k, r in enumerate(chosen):
    im = Image.open(ROOT / r.image_path).convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
    bg.alpha_composite(im)
    im = bg.convert("RGB")
    im.thumbnail((320, 320))
    name = f"car{k:02d}.jpg"
    im.save(CARS / name, quality=80, optimize=True)
    meta.append({"file": f"assets/img/cars/{name}", "maker": r.maker, "model": r.genmodel,
                 "price": int(r.price), "year": int(r.reg_year),
                 "miles": int(r.runned_miles) if pd.notna(r.runned_miles) else None})
(OUT / "cars.json").write_text(json.dumps(meta, indent=1))

# Grad-CAM figure (copied and optimised)
g = Image.open(ROOT / "results" / "figures" / "gradcam_clip_b32_finetune_by_ad.png").convert("RGB")
g.thumbnail((1400, 1400))
g.save(OUT / "gradcam.jpg", quality=82, optimize=True)

# Banner: real photos + headline numbers
fig = plt.figure(figsize=(12, 4), dpi=130, facecolor="#0e1116")
for row_i, ids in enumerate([[1, 3, 5, 7, 9, 11], [4, 6, 8, 10, 0, 2]]):
    for k, cid in enumerate(ids):
        ax = fig.add_axes([0.02 + k * 0.085, 0.52 - row_i * 0.44, 0.08, 0.4])
        ax.imshow(Image.open(CARS / f"car{cid:02d}.jpg"))
        ax.axis("off")
fig.text(0.56, 0.9, "How much of a used car's price\ncan a deep model read from its photo?",
         color="white", fontsize=15, fontweight="bold", va="top")
fig.text(0.56, 0.66, "Test MAPE, %  (lower is better)", color="#9aa4b2", fontsize=10.5, va="top")
rows = [("Seen car models", "XGBoost 8.94", "deep ensemble 8.06"),
        ("Unseen car models", "XGBoost 16.50", "deep ensemble 12.50")]
y = 0.58
for lab, a, b in rows:
    fig.text(0.56, y, lab, color="#9aa4b2", fontsize=10, va="top")
    fig.text(0.56, y - 0.06, a, color="#c9d1d9", fontsize=13, va="top")
    fig.text(0.56, y - 0.125, b, color="#4ade80", fontsize=13, fontweight="bold", va="top")
    y -= 0.23
fig.text(0.56, 0.05, "DVM-CAR, 55,147 ads  |  frozen CLIP + tabular deep fusion", color="#6b7686", fontsize=8.5)
fig.savefig(OUT / "banner.png", facecolor=fig.get_facecolor())
print("done", len(meta), "cars")
