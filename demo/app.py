"""Gradio demo: predict a UK used-car price from a photo (+ optional mileage and registration year).

Price: small MLP heads on a frozen CLIP ViT-B/32 embedding (CPU, ~0.1-0.3 s per image).
Overlay: Grad-CAM from an image model checkpoint (the fine-tuned CLIP ViT-B/32 once it exists).

Usage: uv run python demo/app.py [--cam-ckpt PATH] [--port 7860] [--share]
Train the price heads first (once): uv run python scripts/train_demo_probes.py
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
# Repo checkout: demo/app.py with src/ one level up. Deploy bundle (scripts/build_space.py): app.py next to src/.
REPO_ROOT = HERE if os.path.isdir(os.path.join(HERE, "src")) else os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)
from src.explain.gradcam import eval_transform, gradcam_maps, overlay  # noqa: E402
from src.models.probes import MLP  # noqa: E402
from src.train import load_checkpoint  # noqa: E402

torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
DEVICE = torch.device("cpu")  # CPU only: the GPU is used for training
DEFAULT_CAM_CKPT = os.environ.get("CAM_CKPT") or os.path.join(REPO_ROOT, "checkpoints/clip_b32_finetune_by_ad/best.pt")
DEFAULT_PROBE_DIR = os.environ.get("PROBE_DIR") or os.path.join(REPO_ROOT, "checkpoints/demo")
MILEAGE_MAX, YEAR_MIN, YEAR_MAX = 300_000, 2000, 2018  # range the heads were trained on (a few outliers clipped)
PHOTO_ONLY, PHOTO_MY = "photo_only", "photo_mileage_year"
MODEL_LABEL = {PHOTO_ONLY: "photo only (frozen CLIP ViT-B/32 + MLP)",
               PHOTO_MY: "photo + mileage + registration year (frozen CLIP ViT-B/32 + MLP)"}


def to_square_rgb(img):
    """Any input (ndarray / PIL; RGBA, grayscale, palette, any size) -> RGB PIL padded to a white square.
    The training photos are square on a white background, so padding keeps the car undistorted."""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img.astype(np.uint8) if img.dtype != np.uint8 else img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba)
    img = img.convert("RGB")
    w, h = img.size
    if w < 2 or h < 2:
        raise ValueError("image is too small")
    s = max(w, h)
    if s > 1600:  # keep huge uploads fast; the models see 224 px anyway
        img = img.resize((max(1, round(w * 1600 / s)), max(1, round(h * 1600 / s))), Image.BICUBIC)
        w, h = img.size
        s = max(w, h)
    canvas = Image.new("RGB", (s, s), (255, 255, 255))
    canvas.paste(img, ((s - w) // 2, (s - h) // 2))
    return canvas


def clean_number(v, lo, hi):
    """Optional numeric input -> (value or None, note). Blank / NaN / non-numeric -> None; out of range -> clipped."""
    if v is None or v == "":
        return None, ""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None, "ignored a non-numeric value"
    if not np.isfinite(v):
        return None, "ignored a non-finite value"
    if v < lo:
        return lo, f"clipped to {lo:g}"
    if v > hi:
        return hi, f"clipped to {hi:g}"
    return v, ""


def fmt_gbp(x):
    step = 50 if x < 5000 else 100
    return f"£{int(round(x / step) * step):,}"


class Demo:
    def __init__(self, probe_dir, cam_ckpt, cam_fallback=True):
        t0 = time.time()
        import open_clip  # imported here so `--help` is instant
        self.clip, _, self.clip_tf = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        self.clip.eval().to(DEVICE)
        self.heads, self.meta = {}, {}
        for name in (PHOTO_ONLY, PHOTO_MY):
            meta_path = os.path.join(probe_dir, f"{name}.json")
            if not os.path.exists(meta_path):
                raise FileNotFoundError(f"{meta_path} not found. Run: uv run python scripts/train_demo_probes.py")
            meta = json.load(open(meta_path))
            ck = torch.load(os.path.join(probe_dir, f"{name}.pt"), map_location="cpu")
            head = MLP(meta["d_in"], meta["hidden"], meta["dropout"])
            head.load_state_dict(ck["state_dict"])
            head.y_mean = ck["y_mean"]
            self.heads[name], self.meta[name] = head.eval(), meta
        self.emb_mean = np.array(self.meta[PHOTO_ONLY]["emb_mean"], dtype=np.float32)
        self.emb_std = np.array(self.meta[PHOTO_ONLY]["emb_std"], dtype=np.float32)
        self.cam_model = self.cam_tf = None
        self.cam_note = ""
        self.cam_is_real = False
        self._load_cam(cam_ckpt, cam_fallback)
        self.startup_s = time.time() - t0

    # -- Grad-CAM model ------------------------------------------------------------------------------------------
    def _try_cam(self, path):
        model, cfg, _ = load_checkpoint(path, DEVICE)
        if getattr(model, "kind", None) != "image" or not hasattr(model, "backbone"):
            raise ValueError("not an image-only model")
        return model, eval_transform(cfg)

    def _load_cam(self, cam_ckpt, fallback):
        candidates = [cam_ckpt]
        if fallback:  # any other image checkpoint in checkpoints/
            candidates += [p for p in sorted(glob.glob(os.path.join(REPO_ROOT, "checkpoints/*/best.pt")))
                           if os.path.abspath(p) != os.path.abspath(cam_ckpt) and "fusion" not in p]
        for i, path in enumerate(candidates):
            if not os.path.exists(path):
                continue
            try:
                self.cam_model, self.cam_tf = self._try_cam(path)
            except Exception as e:  # noqa: BLE001 - any broken / non-image checkpoint: try the next one
                print(f"[demo] cannot use {path} for Grad-CAM: {e}")
                continue
            self.cam_path = path
            self.cam_is_real = "smoke" not in path
            self.cam_note = "" if i == 0 else f"Fine-tuned checkpoint not found; Grad-CAM uses `{os.path.relpath(path, REPO_ROOT)}`."
            return
        self.cam_note = f"No Grad-CAM checkpoint found (looked for `{cam_ckpt}`). Prices are still available; pass `--cam-ckpt PATH`."

    # -- inference -----------------------------------------------------------------------------------------------
    @torch.no_grad()
    def embed(self, pil):
        z = self.clip.encode_image(self.clip_tf(pil).unsqueeze(0).to(DEVICE)).float()
        z = torch.nn.functional.normalize(z, dim=-1)[0].cpu().numpy()
        return (z - self.emb_mean) / self.emb_std

    @torch.no_grad()
    def price(self, z, mileage, year):
        """Returns (head name, price in GBP, test MAPE %)."""
        name = PHOTO_MY if (mileage is not None and year is not None) else PHOTO_ONLY
        meta = self.meta[name]
        x = z
        if name == PHOTO_MY:
            my = (np.array([np.log1p(mileage), year]) - np.array(meta["my_mean"])) / np.array(meta["my_std"])
            x = np.concatenate([z, my])
        out = self.heads[name](torch.as_tensor(x, dtype=torch.float32).unsqueeze(0)).item() + self.heads[name].y_mean
        return name, float(np.exp(out)), meta["test_mape_by_ad"]

    def cam(self, pil):
        """Returns (overlay uint8 image, cam model's own price in GBP)."""
        x = self.cam_tf(pil).unsqueeze(0)
        with torch.enable_grad():
            pred, cams = gradcam_maps(self.cam_model, x)
        base = np.array(pil.resize((224, 224), Image.BICUBIC))
        cam = np.array(Image.fromarray((cams[0] * 255).astype(np.uint8)).resize((224, 224), Image.BILINEAR)) / 255.0
        return overlay(base, cam.astype(np.float32)), float(np.exp(pred[0]))

    def predict(self, image, mileage=None, year=None):
        """Gradio callback. Returns (price markdown, notes markdown, overlay image or None). Never raises."""
        if image is None:
            return "### Please upload a car photo first.", "", None
        try:
            pil = to_square_rgb(image)
        except Exception as e:  # noqa: BLE001
            return f"### Could not read that image ({e}). Try a JPG or PNG.", "", None
        notes = []
        mileage, n1 = clean_number(mileage, 0, MILEAGE_MAX)
        year, n2 = clean_number(year, YEAR_MIN, YEAR_MAX)
        year = None if year is None else round(year)
        if n1:
            notes.append(f"Mileage {n1} (heads trained on 0-{MILEAGE_MAX:,} miles).")
        if n2:
            notes.append(f"Registration year {n2} (heads trained on {YEAR_MIN}-{YEAR_MAX}).")
        if (mileage is None) != (year is None):
            notes.append("Only one of mileage / registration year was given, so the **photo-only** model was used. "
                         "Enter both to use the more accurate photo + mileage + year model.")
        try:
            name, p, mape = self.price(self.embed(pil), mileage, year)
            lo, hi = p * (1 - mape / 100), p * (1 + mape / 100)
            head = (f"## ≈ {fmt_gbp(p)}\n(typical error ±{mape:.0f}%, i.e. roughly {fmt_gbp(lo)} to {fmt_gbp(hi)})")
            notes.insert(0, f"**Model used:** {MODEL_LABEL[name]}.")
        except Exception as e:  # noqa: BLE001
            return f"### Prediction failed: {e}", "", None
        overlay_img = None
        if self.cam_model is not None:
            try:
                overlay_img, ft_price = self.cam(pil)
                if self.cam_is_real:
                    notes.append(f"Fine-tuned image-only model's own price for comparison: ≈ {fmt_gbp(ft_price)} (photo only).")
                notes.append("Heatmap: Grad-CAM of the fine-tuned CLIP image model; red = regions that push its predicted price up.")
            except Exception as e:  # noqa: BLE001
                notes.append(f"Grad-CAM failed for this image ({e}).")
        if self.cam_note:
            notes.append(self.cam_note)
        if self.cam_model is not None and not self.cam_is_real:
            notes.append("Note: the Grad-CAM checkpoint is a smoke-test model, so the heatmap is not meaningful.")
        return head, "\n\n".join(notes), overlay_img


FOOTER = """---
**About.** Trained on the [DVM-CAR](https://deepvisualmarketing.github.io/) dataset (UK used-car adverts, mostly 2018;
registration years 2000-2018; prices are 2018 £; CC BY-NC 4.0, non-commercial use only). The models were trained on **background-removed front-view** photos (a car on a white background), so a normal
phone photo with a street or driveway behind it is out of distribution and the estimate will be less reliable.
Typical error is the test MAPE on held-out adverts of cars seen in training (photo only 20.5%, photo + mileage + year
13.2%); for car models never seen in training it is much worse (35% / 25%). This is a course project, not a valuation.
Code: [github.com/amirhossein-razlighi/DL_Project](https://github.com/amirhossein-razlighi/DL_Project)."""

CSS = """
.price h2 { font-size: 3rem; line-height: 1.1; margin: 0.2em 0; }
.price p { font-size: 1.05rem; opacity: 0.8; }
"""


def examples_dir():
    for d in (os.path.join(HERE, "examples"), os.path.join(HERE, "demo", "examples")):
        if os.path.exists(os.path.join(d, "examples.json")):
            return d
    return os.path.join(HERE, "examples")


def build_ui(demo):
    import gradio as gr
    ex_dir = examples_dir()
    manifest = json.load(open(os.path.join(ex_dir, "examples.json"))) if os.path.exists(os.path.join(ex_dir, "examples.json")) else []
    with gr.Blocks(title="Used-car price from a photo") as ui:
        gr.Markdown("# Used-car price from a photo\nUpload a car photo (best: a front view on a white background) and get "
                    "an estimated UK used-car price. Add mileage **and** registration year for a more accurate estimate. "
                    "Or just click an example below.")
        with gr.Row():
            with gr.Column():
                img = gr.Image(label="Car photo", type="pil", sources=["upload", "webcam"], image_mode=None)
                mileage = gr.Number(label="Mileage (optional)", value=None, precision=0, minimum=0)
                year = gr.Number(label="Registration year (optional)", value=None, precision=0)
                btn = gr.Button("Predict price", variant="primary")
            with gr.Column():
                price = gr.Markdown("### Predicted price will appear here", elem_classes=["price"])
                notes = gr.Markdown()
                cam = gr.Image(label="Grad-CAM: what the model looked at", interactive=False)
        if manifest:
            gr.Markdown("**Examples** (test-set adverts; click one, then press *Predict price*)")
            gr.Examples(examples=[[os.path.join(ex_dir, m["file"]), m["mileage"], m["year"]] for m in manifest],
                        example_labels=[f'{m["title"]} (true £{m["price"]:,})' for m in manifest],
                        inputs=[img, mileage, year], cache_examples=False)
        gr.Markdown(FOOTER)
        inputs, outputs = [img, mileage, year], [price, notes, cam]
        btn.click(demo.predict, inputs, outputs)
    return ui


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam-ckpt", default=DEFAULT_CAM_CKPT, help="image checkpoint for Grad-CAM (default: fine-tuned CLIP)")
    ap.add_argument("--probe-dir", default=DEFAULT_PROBE_DIR)
    ap.add_argument("--port", type=int, default=None, help="default: $GRADIO_SERVER_PORT or 7860")
    ap.add_argument("--share", action="store_true")
    a = ap.parse_args()
    demo = Demo(a.probe_dir, a.cam_ckpt)
    print(f"[demo] models loaded in {demo.startup_s:.1f}s; Grad-CAM: {'none' if demo.cam_model is None else demo.cam_path}", flush=True)
    on_space = bool(os.environ.get("SPACE_ID"))  # Hugging Face Spaces: bind all interfaces
    ui = build_ui(demo).queue(max_size=16, default_concurrency_limit=1)  # Grad-CAM hooks are not re-entrant
    ui.launch(server_name="0.0.0.0" if on_space else None, server_port=a.port, share=a.share,
              css=CSS, show_error=True)


if __name__ == "__main__":
    main()
