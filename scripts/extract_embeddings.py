"""Extract frozen image embeddings for every row of data/images.parquet.

Usage: uv run python scripts/extract_embeddings.py --backbone dinov2_s|clip_b32|all [--limit N] [--force]
Writes <emb-dir>/<backbone>.npy (float16 [n, d]) and <emb-dir>/<backbone>_index.parquet (row, adv_id, image_path).
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils import REPO_ROOT, get_device, set_seed  # noqa: E402

DEFAULT_EMB_DIR = os.path.join(REPO_ROOT, "data", "emb")


def build_backbone(name):
    """Returns (model, eval_transform, encode_fn). CLIP features are L2-normalized; DINOv2 uses the CLS/pooled output."""
    if name == "dinov2_s":
        import timm
        # img_size=224 (default is 518): position embeddings are interpolated by timm.
        model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
        cfg = timm.data.resolve_data_config({}, model=model)
        cfg["input_size"] = (3, 224, 224)
        cfg["crop_pct"] = 1.0  # images are square: plain resize to 224, no centre crop
        tf = timm.data.create_transform(**cfg, is_training=False)
        return model.eval(), tf, lambda x: model(x)
    if name == "clip_b32":
        import open_clip
        model, _, tf = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        return model.eval(), tf, lambda x: torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1)
    if name == "clip_l14":
        import open_clip
        model, _, tf = open_clip.create_model_and_transforms("ViT-L-14", pretrained="laion2b_s32b_b82k")
        return model.eval(), tf, lambda x: torch.nn.functional.normalize(model.encode_image(x).float(), dim=-1)
    raise ValueError(name)


class Imgs(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = paths, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        p = self.paths[i]
        p = p if os.path.isabs(p) else os.path.join(REPO_ROOT, p)
        return self.tf(Image.open(p).convert("RGB"))


@torch.no_grad()
def embed(name, images, device, batch_size, workers, fp16):
    model, tf, encode = build_backbone(name)
    model.to(device)
    dl = DataLoader(Imgs(images["image_path"].tolist(), tf), batch_size=batch_size, num_workers=workers)
    out, t0, n = [], time.time(), 0
    for x in dl:
        x = x.to(device)
        if fp16:
            with torch.autocast(device.type, dtype=torch.float16):
                f = encode(x)
        else:
            f = encode(x)
        f = f.float().cpu()
        if not torch.isfinite(f).all():
            raise FloatingPointError("non-finite features (try --no-fp16)")
        out.append(f)
        n += len(x)
        if (n // batch_size) % 20 == 0:
            print(f"  {name}: {n}/{len(images)}  {n / (time.time() - t0):.1f} img/s", flush=True)
    dt = time.time() - t0
    print(f"{name}: {n} images in {dt:.0f}s = {n / dt:.1f} img/s")
    return torch.cat(out).numpy().astype(np.float16), n / dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="all", choices=["dinov2_s", "clip_b32", "clip_l14", "all"])
    ap.add_argument("--emb-dir", default=DEFAULT_EMB_DIR)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: embed first N images (use another --emb-dir)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--no-fp16", action="store_true")
    a = ap.parse_args()
    set_seed()
    device = get_device()
    images = pd.read_parquet(os.path.join(REPO_ROOT, "data/images.parquet"))
    total = len(images)
    if a.limit:
        images = images.iloc[:a.limit]
    images = images.reset_index(drop=True)
    os.makedirs(a.emb_dir, exist_ok=True)
    for name in (["dinov2_s", "clip_b32"] if a.backbone == "all" else [a.backbone]):
        npy = os.path.join(a.emb_dir, f"{name}.npy")
        if os.path.exists(npy) and not a.force:
            print(f"{npy} exists, skipping (use --force)")
            continue
        emb, ips = embed(name, images, device, a.batch_size, a.workers, not a.no_fp16 and device.type != "cpu")
        print(f"{name}: shape {emb.shape}; projected full run ({total} images): {total / ips / 60:.1f} min")
        idx = images[["adv_id", "image_path"]].copy()
        idx.insert(0, "row", np.arange(len(idx)))
        idx.to_parquet(os.path.join(a.emb_dir, f"{name}_index.parquet"), index=False)
        np.save(npy, emb)  # index first, npy last: npy existing means the pair is complete


if __name__ == "__main__":
    main()
