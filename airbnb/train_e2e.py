"""End-to-end fine-tuning on Airbnb: CLIP image tower (+ tabular MLP, late fusion) -> log nightly price.

    uv run python airbnb/train_e2e.py --backbone b16|l14 --kind fusion|image --split random|by_hood [--seed 42]

Same recipe as the car project's src/train.py (AdamW, head lr 1e-3 / backbone lr 1e-5, warmup + cosine, Huber(0.1),
bf16, grad-clip 1, early stopping on val MAE log). Models come from src/models (LateFusion, ImageRegressor).
Selection on val only; test predicted once with the best-val checkpoint. Checkpoints go to AIRBNB_CKPT (default checkpoints/airbnb, gitignored).
"""
import argparse
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from airbnb.build_data import CATEGORICAL_FEATURES, NUMERIC_FEATURES  # noqa: E402
from airbnb.common import ClippedPreprocessor, ROOT, load_split, metrics, write_pred  # noqa: E402
from src.data.features import TabularPreprocessor  # noqa: E402
from src.models.fusion import LateFusion  # noqa: E402
from src.models.image_models import ImageRegressor  # noqa: E402
from src.utils import set_seed  # noqa: E402

BACKBONES = {"b16": "vit_base_patch16_clip_224.laion2b", "l14": "vit_large_patch14_clip_224.laion2b"}
BATCH = {"b16": 128, "l14": 64}


class Listings(Dataset):
    def __init__(self, df, tab, tf):
        self.paths = [os.path.join(ROOT, p) for p in df["image_path"]]
        self.x = torch.as_tensor(tab, dtype=torch.float32)
        self.y = torch.as_tensor(df["log_price"].to_numpy(), dtype=torch.float32)
        self.ids = df["adv_id"].tolist()
        self.tf = tf

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), self.x[i], self.y[i], self.ids[i]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ids, ys, ps = [], [], []
    for img, tab, y, adv in loader:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(img.to(device), tab.to(device)).float()
        ids += list(adv)
        ys.append(y)
        ps.append(p.cpu())
    return ids, torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=list(BACKBONES), required=True)
    ap.add_argument("--kind", choices=["fusion", "image"], required=True)
    ap.add_argument("--split", choices=["random", "by_hood"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    set_seed(a.seed)
    device = torch.device("cuda")
    name = f"{'late_fusion' if a.kind == 'fusion' else 'clip_finetune'}_{a.backbone}{a.tag}"
    parts = load_split(a.split)
    if a.smoke:
        parts = {p: d.head(300) for p, d in parts.items()}
        a.epochs = 1
    prep = ClippedPreprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit(parts["train"])
    pc = timm.models.get_pretrained_cfg(BACKBONES[a.backbone])
    norm = T.Normalize(tuple(pc.mean), tuple(pc.std))
    tf_train = T.Compose([T.RandomResizedCrop(224, scale=(0.8, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    tf_eval = T.Compose([T.Resize((224, 224)), T.ToTensor(), norm])
    ds = {p: Listings(parts[p], prep.transform(parts[p]), tf_train if p == "train" else tf_eval) for p in parts}
    bs = BATCH[a.backbone]
    g = torch.Generator().manual_seed(a.seed)
    loaders = {"train": DataLoader(ds["train"], bs, shuffle=True, drop_last=True, num_workers=8, generator=g,
                                   persistent_workers=True)}
    for p in ["val", "test"]:
        loaders[p] = DataLoader(ds[p], bs, num_workers=8)
    if a.kind == "fusion":
        model = LateFusion(BACKBONES[a.backbone], True, 224, prep.dim, 256, 0.1, image_dropout=0.1)
    else:
        model = ImageRegressor(BACKBONES[a.backbone], True, 224, 256, 0.1)
    last = model.head[-1]
    nn.init.constant_(last.bias, float(parts["train"]["log_price"].mean()))
    model.to(device)
    bb_ids = {id(p) for p in model.backbone.parameters()}
    head = [p for p in model.parameters() if id(p) not in bb_ids]
    opt = torch.optim.AdamW([{"params": head, "lr": 1e-3}, {"params": list(model.backbone.parameters()), "lr": 1e-5}],
                            weight_decay=0.05)
    total, warm = a.epochs * len(loaders["train"]), min(200, a.epochs * len(loaders["train"]) // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    lossf = nn.SmoothL1Loss(beta=0.1)
    ckpt_dir = os.path.join(os.environ.get("AIRBNB_CKPT", os.path.join(ROOT, "checkpoints", "airbnb")), f"{name}_{a.split}")
    os.makedirs(ckpt_dir, exist_ok=True)
    best, best_ep, bad, t_start = float("inf"), 0, 0, time.time()
    print(f"model={name} split={a.split} train={len(ds['train'])} val={len(ds['val'])} test={len(ds['test'])}", flush=True)
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for img, tab, y, _ in loaders["train"]:
            img, tab, y = img.to(device), tab.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(img, tab)
            loss = lossf(pred.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        ids, yt, yp = predict(model, loaders["val"], device)
        v = float(np.abs(yt - yp).mean())
        print(f"epoch {ep}: train_loss={tot / n:.4f} val_mae_log={v:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if v < best:
            best, best_ep, bad = v, ep, 0
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stopping (best epoch {best_ep})")
                break
    model.load_state_dict(torch.load(os.path.join(ckpt_dir, "best.pt"), map_location=device))
    print(f"loaded best checkpoint (epoch {best_ep}, val_mae_log={best:.4f})")
    for part, is_val in [("val", True), ("test", False)]:
        ids, yt, yp = predict(model, loaders[part], device)
        path = write_pred(ids, yt, yp, name, a.split, val=is_val)
        m = metrics(path)
        print(f"{part}: n={m['n']} mae_log={m['mae_log']:.4f} mape={m['mape']:.1f}% mae_gbp={m['mae_gbp']:.0f} r2={m['r2_log']:.3f} "
              f"-> {os.path.relpath(path, ROOT)}", flush=True)
    print(f"WALL_SECONDS={time.time() - t_start:.0f} epochs_run={ep} best_epoch={best_ep}")


if __name__ == "__main__":
    main()
