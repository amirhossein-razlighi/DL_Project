"""Pick real photos / ads / predictions for the video and cache them in video/build/assets.
Run from the repo root:  uv run python video/prep_assets.py"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "video" / "build" / "assets"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.RandomState(7)


def save(path, name):
    im = Image.open(ROOT / path).convert("RGB").resize((300, 300), Image.LANCZOS)
    im.save(OUT / name, quality=92)


def fills_frame(path):
    """reject photos where the car is tiny / off-centre (fraction of non-white pixels)"""
    a = np.asarray(Image.open(ROOT / path).convert("L").resize((100, 100)))
    ys, xs = np.nonzero(a < 245)
    return len(xs) > 0 and (xs.max() - xs.min()) > 70 and (ys.max() - ys.min()) > 40


def main():
    a = pd.read_parquet(ROOT / "data/ads_clean.parquet")
    i = pd.read_parquet(ROOT / "data/images.parquet").drop_duplicates("adv_id")
    s = pd.read_parquet(ROOT / "data/splits.parquet")
    d = i.merge(a, on="adv_id").merge(s, on="adv_id")
    meta = {}

    # hook mosaic: one car per popular maker, mid-range price, real asking price
    pool = d[(d.split_by_ad == "test") & d.price.between(2500, 60000)]
    top = pool.maker.value_counts().index[:45]
    mosaic = []
    for k, mk in enumerate(top):
        cand = pool[pool.maker == mk].sample(frac=1, random_state=int(rng.randint(1e6)))
        r = next(c for c in cand.itertuples() if fills_frame(c.image_path))
        save(r.image_path, f"mosaic_{k}.jpg")
        mosaic.append({"file": f"mosaic_{k}.jpg", "price": float(r.price), "name": f"{r.maker} {r.genmodel}"})
    meta["mosaic"] = mosaic

    # leakage example: same photo, three adverts
    g = d[d.md5 == "906e1f95f81b700869556d4568775fcb"].sort_values("price")
    save(g.image_path.iloc[0], "leak.jpg")
    meta["leak"] = [{"price": float(r.price), "year": int(r.reg_year), "miles": int(r.runned_miles),
                     "name": f"{r.maker} {r.genmodel}"} for r in g.itertuples()]

    # one ad for the data scene
    r = d[(d.split_by_ad == "test") & (d.maker == "Volkswagen") & d.price.between(9000, 14000)
          & d.runned_miles.notna() & d.engin_size.notna()].sample(1, random_state=3).iloc[0]
    save(r.image_path, "ad.jpg")
    meta["ad"] = {"name": f"{r.maker} {r.genmodel}", "price": float(r.price), "year": int(r.reg_year),
                  "miles": int(r.runned_miles), "engine": float(r.engin_size), "fuel": r.fuel_type,
                  "gearbox": r.gearbox, "body": r.bodytype, "color": r.color}

    # held-out (unseen) test models and real predictions of the headline model
    p = pd.read_csv(ROOT / "results/deep_ensemble_by_model.csv").merge(d, on="adv_id")
    p["ape"] = (np.exp(p.y_pred) / np.exp(p.y_true) - 1).abs() * 100
    q = p[p.ape.between(3, 8) & p.price.between(8000, 40000)]
    picks = []
    for k, mk in enumerate(["Audi", "Mercedes-Benz", "Kia"]):
        r = q[q.maker == mk].sample(1, random_state=11 + k).iloc[0]
        save(r.image_path, f"unseen_{k}.jpg")
        picks.append({"file": f"unseen_{k}.jpg", "name": f"{r.maker} {r.genmodel}", "true": float(r.price),
                      "pred": float(np.exp(r.y_pred)), "year": int(r.reg_year), "miles": int(r.runned_miles)})
    meta["unseen"] = picks

    # real Grad-CAM tiles cropped from the project figure
    fig = Image.open(ROOT / "results/figures/gradcam_clip_b32_finetune_by_ad.png").convert("RGB")
    boxes = {"VW CC": (28, 172, 498, 638), "Ford Focus": (1542, 172, 2012, 638),
             "Mercedes CLA": (28, 690, 498, 1152), "Opel Insignia": (1542, 690, 2012, 1152)}
    cams = []
    for k, (nm, b) in enumerate(boxes.items()):
        fig.crop(b).resize((420, 420), Image.LANCZOS).save(OUT / f"cam_{k}.jpg", quality=92)
        cams.append({"file": f"cam_{k}.jpg", "name": nm})
    meta["cams"] = cams

    # real validation curve of the fine-tuned CLIP photo-only model
    c = pd.read_csv(ROOT / "results/curves/clip_b32_finetune_by_ad.csv")
    meta["curve"] = {"epoch": c.epoch.tolist(), "val_mape": c.val_mape.tolist()}

    # held-out model count / total
    meta["n_models"] = int(a.genmodel_id.nunique())
    meta["n_ads"] = int(len(a))
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k not in ("curve",)}, indent=1)[:2500])


if __name__ == "__main__":
    main()
