"""Parity of the ONNX exports vs the torch demo pipeline, on the SAME preprocessed tensor.

Compares (fp32, fp16 = fp16 weights, w8 = weight-only int8, int8 = dynamic int8): embedding cosine similarity and price relative difference for both heads,
on the 6 example images and N random by_ad test images. Also writes demo_web/build/reference.json (torch prices for
the examples, photo-only and photo+mileage+year) for checking the browser implementation.

Run: uv run --with onnx --with onnxruntime python demo_web/check_parity.py [--n 200]
"""
import argparse
import importlib.util
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
BUILD = os.path.join(HERE, "build")
from export_onnx import load_heads  # noqa: E402

spec = importlib.util.spec_from_file_location("demo_app", os.path.join(ROOT, "demo", "app.py"))
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)  # reuse to_square_rgb exactly as the Gradio demo does


def main():
    import onnxruntime as ort
    import open_clip

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    torch.set_num_threads(2)
    clip, _, tf = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    clip.eval()
    heads, metas = load_heads()
    meta = json.load(open(os.path.join(BUILD, "meta.json")))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    sess = {t: ort.InferenceSession(os.path.join(BUILD, f"clip_b32_visual_{t}.onnx"), so, providers=["CPUExecutionProvider"])
            for t in ("fp32", "fp16", "w8", "int8")}
    h_po = ort.InferenceSession(os.path.join(BUILD, "head_photo_only.onnx"), providers=["CPUExecutionProvider"])
    h_my = ort.InferenceSession(os.path.join(BUILD, "head_photo_mileage_year.onnx"), providers=["CPUExecutionProvider"])

    def run_case(pil, mileage, year):
        x = tf(app.to_square_rgb(pil)).unsqueeze(0)
        with torch.no_grad():
            z = torch.nn.functional.normalize(clip.encode_image(x).float(), dim=-1)
            ref = {"emb": z[0].numpy(), "po": float(np.exp(heads["photo_only"](z).item()))}
        my = np.array([[np.log1p(mileage), year]], dtype=np.float32) if mileage is not None else None
        if my is not None:
            with torch.no_grad():
                ref["my"] = float(np.exp(heads["photo_mileage_year"](z, torch.as_tensor(my)).item()))
        out = {}
        for t, s in sess.items():
            e = s.run(None, {"image": x.numpy()})[0]
            cos = float((e[0] * ref["emb"]).sum() / (np.linalg.norm(e[0]) * np.linalg.norm(ref["emb"])))
            po = float(np.exp(h_po.run(None, {"emb": e})[0][0]))
            r = {"cos": cos, "po": abs(po - ref["po"]) / ref["po"]}
            if my is not None:
                v = float(np.exp(h_my.run(None, {"emb": e, "my": my})[0][0]))
                r["my"] = abs(v - ref["my"]) / ref["my"]
            out[t] = r
        return ref, out

    # --- examples + reference.json
    exdir = os.path.join(ROOT, "demo", "examples")
    manifest = json.load(open(os.path.join(exdir, "examples.json")))
    reference, rows = [], []
    for m in manifest:
        ref, out = run_case(Image.open(os.path.join(exdir, m["file"])), m["mileage"], m["year"])
        reference.append({"file": m["file"], "title": m["title"], "true_price": m["price"], "mileage": m["mileage"],
                          "year": m["year"], "photo_only": round(ref["po"], 2), "photo_mileage_year": round(ref["my"], 2)})
        rows.append(out)
        t = tf(app.to_square_rgb(Image.open(os.path.join(exdir, m["file"])))).numpy().astype(np.float32)
        np.asarray(Image.open(os.path.join(exdir, m["file"])).convert("RGB")).tofile(
            os.path.join(BUILD, "ref_rgb_" + os.path.splitext(m["file"])[0] + ".bin"))  # PIL-decoded pixels
        t.tofile(os.path.join(BUILD, "ref_tensor_" + os.path.splitext(m["file"])[0] + ".bin"))  # for demo_web/node_check
        print(m["file"], f"po={ref['po']:.0f} my={ref['my']:.0f}", {t: f"cos={o['cos']:.5f}" for t, o in out.items()})
    json.dump(reference, open(os.path.join(BUILD, "reference.json"), "w"), indent=1)

    # --- random by_ad test images
    ads = pd.read_parquet(os.path.join(ROOT, "data/ads_clean.parquet")).set_index("adv_id")
    sp = pd.read_parquet(os.path.join(ROOT, "data/splits.parquet"))
    im = pd.read_parquet(os.path.join(ROOT, "data/images.parquet")).drop_duplicates("adv_id").set_index("adv_id")
    ids = sp[sp.split_by_ad == "test"]["adv_id"].sample(a.n, random_state=0).tolist()
    for aid in ids:
        r = ads.loc[aid]
        mil, yr = r["runned_miles"], r["reg_year"]
        ok = np.isfinite(mil) and np.isfinite(yr)
        _, out = run_case(Image.open(os.path.join(ROOT, im.loc[aid, "image_path"])),
                          float(np.clip(mil, 0, 300000)) if ok else None, float(np.clip(yr, 2000, 2018)) if ok else None)
        rows.append(out)

    print(f"\n{len(rows)} images ({len(manifest)} examples + {a.n} random test ads)")
    print(f"{'variant':8s} {'cos min':>9s} {'cos med':>9s} | photo-only price diff % (median / p95 / max) | photo+my price diff % (median / p95 / max)")
    for t in sess:
        cos = np.array([r[t]["cos"] for r in rows])
        po = np.array([r[t]["po"] for r in rows]) * 100
        my = np.array([r[t]["my"] for r in rows if "my" in r[t]]) * 100
        print(f"{t:8s} {cos.min():9.5f} {np.median(cos):9.5f} | {np.median(po):.3f} / {np.percentile(po, 95):.3f} / {po.max():.3f}"
              f" | {np.median(my):.3f} / {np.percentile(my, 95):.3f} / {my.max():.3f}")


if __name__ == "__main__":
    main()
