"""Precompute the Grad-CAM overlays for the demo examples and write the small web assets in docs/assets/demo/.

Uses the exact Grad-CAM code of demo/app.py (fine-tuned CLIP B/32 checkpoint). Outputs per example:
ex_<name>.jpg (the photo, copied unchanged: the models are sensitive to resampling), cam_<name>.jpg (overlay, 400 px) and examples.json.

Run: uv run python demo_web/make_example_assets.py
"""
import importlib.util
import json
import os
import shutil
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "docs", "assets", "demo")
SIZE = 400


def main():
    spec = importlib.util.spec_from_file_location("demo_app", os.path.join(ROOT, "demo", "app.py"))
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    demo = app.Demo(app.DEFAULT_PROBE_DIR, app.DEFAULT_CAM_CKPT, cam_fallback=False)
    assert demo.cam_model is not None and demo.cam_is_real, "fine-tuned Grad-CAM checkpoint not found"
    exdir = os.path.join(ROOT, "demo", "examples")
    manifest = json.load(open(os.path.join(exdir, "examples.json")))
    os.makedirs(OUT, exist_ok=True)
    out = []
    for m in manifest:
        name = os.path.splitext(m["file"])[0]
        pil = Image.open(os.path.join(exdir, m["file"]))
        sq = app.to_square_rgb(pil)
        cam_img, ft_price = demo.cam(sq)
        Image.fromarray(cam_img).resize((SIZE, SIZE), Image.BICUBIC).save(os.path.join(OUT, f"cam_{name}.jpg"), quality=82)
        shutil.copyfile(os.path.join(exdir, m["file"]), os.path.join(OUT, f"ex_{name}.jpg"))  # verbatim: no resampling
        out.append({"title": m["title"], "price": m["price"], "mileage": m["mileage"], "year": m["year"],
                    "image": f"ex_{name}.jpg", "cam": f"cam_{name}.jpg"})
        print(name, f"fine-tuned model price {ft_price:.0f}")
    json.dump(out, open(os.path.join(OUT, "examples.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
