"""Shared training loop for all deep models (ResNet-18, DINOv2, late fusion, FiLM, tabular MLP).

    uv run python -m src.train --config configs/X.yaml [--split by_ad|by_model] [--device cpu|mps|cuda]
                               [--smoke] [--results-dir DIR] [--override optim.lr_head=1e-3 ...]

Early stopping uses the validation MAE (log price) computed per AD (per-image predictions averaged).
Outputs: checkpoints/<model_name>_<split>/{best.pt,last.pt,preprocessor.json,config.yaml},
results/curves/<model_name>_<split>.csv, results/<model_name>_<split>.csv (test), results/val/... (val).
"""
import argparse
import contextlib
import copy
import math
import os
import tempfile
import time

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data.datasets import (ImageDataset, ImageTabularDataset, TabularDataset, get_default_transforms,
                               load_tables)
from src.data.features import TabularPreprocessor
from src.data.plr_features import PLRTabPreprocessor
from src.evaluate import compute_metrics
from src.models import build_model
from src.utils import REPO_ROOT, SPLIT_COLS, get_device, set_seed, write_predictions

DEFAULTS = {
    "model_name": "model",
    "seed": 42,
    "model": {"type": "resnet18", "backbone": "resnet18", "pretrained": False, "head_hidden": 256,
              "dropout": 0.1, "image_dropout": 0.0, "freeze_backbone_epochs": 0},
    "data": {"split": "by_ad", "image_size": 224, "batch_size": 64, "num_workers": 4, "norm": "imagenet"},
    "optim": {"lr_head": 1e-3, "lr_backbone": 1e-3, "weight_decay": 0.05},
    "train": {"epochs": 15, "patience": 4, "amp": True, "amp_dtype": "float16", "grad_clip": 1.0,
              "warmup_steps": 200, "loss": "huber", "huber_beta": 0.1, "max_train_ads": None,
              "max_steps": None},
    "eval": {"tta_flip": False},
}
SMOKE = {"train": {"epochs": 1, "max_train_ads": 500, "warmup_steps": 5},
         "data": {"image_size": 112, "batch_size": 32, "num_workers": 0}}
SMOKE_EVAL_ADS = 200


# ----------------------------------------------------------------------------- config
def rel(path):
    """Repo-relative path for log lines (absolute paths only if outside the repo)."""
    p = os.path.relpath(path, REPO_ROOT)
    return path if p.startswith("..") else p


def deep_update(base, new):
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path, overrides=(), smoke=False, split=None):
    cfg = copy.deepcopy(DEFAULTS)
    with open(path) as f:
        deep_update(cfg, yaml.safe_load(f) or {})
    if smoke:
        deep_update(cfg, SMOKE)
    for item in overrides:  # key.sub=value, value parsed as YAML (1e-3, true, null, ...)
        key, value = item.split("=", 1)
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(value)
    if split:
        cfg["data"]["split"] = split
    return cfg


# ----------------------------------------------------------------------------- data
def subset_dataset(ds, n_ads, seed):
    """Keep only `n_ads` randomly chosen ads (and their images). Used for smoke tests / small subsets."""
    if isinstance(ds, TabularDataset):
        ads = np.array(sorted(ds.ads["adv_id"]))
    else:
        ads = np.array(sorted(set(ds.images["adv_id"])))
    keep = set(np.random.RandomState(seed).permutation(ads)[:n_ads])
    if isinstance(ds, TabularDataset):
        mask = ds.ads["adv_id"].isin(keep).to_numpy()
        m = torch.from_numpy(mask)
        ds.ads = ds.ads[mask].reset_index(drop=True)
        ds.x, ds.y = ds.x[m], ds.y[m]
        ds.adv_ids = ds.ads["adv_id"].tolist()
        return ds
    mask = ds.images["adv_id"].isin(keep).to_numpy()
    ds.images = ds.images[mask].reset_index(drop=True)
    if hasattr(ds, "ad_row"):  # ImageTabularDataset: rows of ds.x stay as they are
        ds.ad_row = ds.ad_row[mask]
    return ds


def heldout_models(train_ads, frac, seed=42):
    """genmodel_ids held out of training (and used as a model-disjoint selection val). Same rule as
    scripts/run_deep_fusion.py: `frac` of the sorted unique train genmodels, rng = default_rng(42)."""
    gms = np.array(sorted(train_ads["genmodel_id"].unique()))
    rng = np.random.default_rng(seed)
    return set(rng.choice(gms, max(1, int(round(frac * len(gms)))), replace=False))


def make_dataset(kind, split_col, part, cfg, preprocessor, train, subset=None):
    size = cfg["data"]["image_size"]
    if kind == "tab":
        return TabularDataset(split_col, part, preprocessor, subset=subset)
    tf = get_default_transforms(train, size)
    norm_mode = cfg["data"].get("norm", "imagenet")
    if norm_mode in ("clip", "auto"):  # swap the Normalize step
        import torchvision.transforms as T
        if norm_mode == "clip":
            mean, std = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
        else:  # "auto": mean/std of the backbone's timm pretrained cfg (CLIP B/16 != CLIP L/14 laion2b)
            import timm
            pc = timm.models.get_pretrained_cfg(cfg["model"]["backbone"])
            mean, std = tuple(pc.mean), tuple(pc.std)
        norm = T.Normalize(mean, std)
        tf = T.Compose([x for x in tf.transforms if not isinstance(x, T.Normalize)] + [norm])
    if kind == "image":
        return ImageDataset(split_col, part, tf, subset=subset)
    return ImageTabularDataset(split_col, part, tf, preprocessor, subset=subset)


def make_loader(ds, cfg, shuffle, seed):
    nw = cfg["data"]["num_workers"]
    g = torch.Generator().manual_seed(seed)  # deterministic shuffling
    return DataLoader(ds, batch_size=cfg["data"]["batch_size"], shuffle=shuffle, drop_last=shuffle,
                      num_workers=nw, persistent_workers=nw > 0, generator=g)


def unpack(batch, kind, device):
    """Batch -> (img, tab, y, adv_ids). Datasets yield (img,y,adv), (tab,y,adv) or (img,tab,y,adv)."""
    if len(batch) == 4:
        img, tab, y, adv = batch
    elif kind == "tab":
        (tab, y, adv), img = batch, None
    else:
        (img, y, adv), tab = batch, None
    to = lambda t: None if t is None else t.to(device)
    return to(img), to(tab), y.to(device), list(adv)


# ----------------------------------------------------------------------------- AMP
def amp_context(device, enabled, dtype="float16"):
    """fp16/bf16 autocast on cuda and mps; disabled on cpu."""
    if not enabled or device.type == "cpu":
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=getattr(torch, dtype))


# ----------------------------------------------------------------------------- predict
@torch.no_grad()
def predict(model, loader, device, tta_flip=False, amp=False, amp_dtype="float16"):
    """Returns (adv_ids, y_true, y_pred) as per-row (per-image) arrays; y values are log prices.
    Reusable for Grad-CAM / demo. Average per ad with `ad_level` or src.utils.write_predictions."""
    model.eval()
    ids, ys, ps = [], [], []
    for batch in loader:
        img, tab, y, adv = unpack(batch, model.kind, device)
        with amp_context(device, amp, amp_dtype):
            p = model(img, tab).float()
            if tta_flip and img is not None:
                p = (p + model(torch.flip(img, dims=[-1]), tab).float()) / 2
        ids += adv
        ys.append(y.float().cpu())
        ps.append(p.cpu())
    return ids, torch.cat(ys).numpy(), torch.cat(ps).numpy()


def ad_level(ids, y_true, y_pred):
    """Average per-image predictions per ad. Returns (y_true, y_pred) arrays, one entry per ad."""
    df = pd.DataFrame({"adv_id": ids, "y": y_true, "p": y_pred})
    df = df.groupby("adv_id").agg(y=("y", "first"), p=("p", "mean"))
    return df["y"].to_numpy(), df["p"].to_numpy()


# ----------------------------------------------------------------------------- checkpoints
def load_checkpoint(path, device="cpu"):
    """Returns (model, cfg, preprocessor) in eval mode. No pretrained weights are downloaded.
    preprocessor is read from preprocessor.json next to the checkpoint."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    model = build_model(cfg, ck["tab_dim"], pretrained=False)
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    pre_path = os.path.join(os.path.dirname(path), "preprocessor.json")
    pre_cls = PLRTabPreprocessor if cfg["model"]["type"] == "late_fusion_plr" else TabularPreprocessor
    pre = pre_cls.load(pre_path) if os.path.exists(pre_path) else None
    return model, cfg, pre


def save_checkpoint(path, model, cfg, tab_dim, epoch, val_mae):
    torch.save({"model": model.state_dict(), "cfg": cfg, "tab_dim": tab_dim, "epoch": epoch,
                "val_mae_log": val_mae}, path)


# ----------------------------------------------------------------------------- training
def make_scheduler(optimizer, total_steps, warmup_steps):
    """Linear warmup then cosine decay to 0, stepped once per batch."""
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def layerwise_groups(backbone, lr_top, decay):
    """Layer-wise lr decay for a timm ViT: embeddings get lr_top * decay**(L+1), transformer block i (0-based)
    gets lr_top * decay**(L - i), the final norm(s) get lr_top. L = number of blocks."""
    n = len(backbone.blocks)
    by_layer = {}
    for name, p in backbone.named_parameters():
        if name.startswith("blocks."):
            layer = int(name.split(".")[1]) + 1
        elif name.startswith(("cls_token", "pos_embed", "patch_embed", "reg_token", "norm_pre", "patch_drop")):
            layer = 0
        else:
            layer = n + 1
        by_layer.setdefault(layer, []).append(p)
    return [{"params": ps, "lr": lr_top * decay ** (n + 1 - layer)} for layer, ps in sorted(by_layer.items())]


def set_backbone_frozen(model, frozen):
    if hasattr(model, "backbone"):
        for p in model.backbone.parameters():
            p.requires_grad = not frozen


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", choices=list(SPLIT_COLS))
    ap.add_argument("--device", help="cpu | mps | cuda (default: best available)")
    ap.add_argument("--smoke", action="store_true", help="tiny run: ~500 train ads, 1 epoch, temp results dir")
    ap.add_argument("--results-dir", help="where results go (default: repo results/, temp dir for --smoke)")
    ap.add_argument("--override", nargs="*", default=[], help="key=value, e.g. optim.lr_head=1e-3")
    args = ap.parse_args(argv)

    cfg = load_config(args.config, args.override, args.smoke, args.split)
    name, split = cfg["model_name"], cfg["data"]["split"]
    split_col, seed = SPLIT_COLS[split], cfg["seed"]
    set_seed(seed)
    device = get_device(args.device)

    custom = args.smoke or args.results_dir
    results_dir = args.results_dir or (tempfile.mkdtemp(prefix="smoke_") if args.smoke else os.path.join(REPO_ROOT, "results"))
    ckpt_dir = os.path.join(results_dir if custom else REPO_ROOT, "checkpoints", f"{name}_{split}")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, "curves"), exist_ok=True)
    print(f"model={name} split={split} device={device} results_dir={rel(results_dir)}")

    # tabular preprocessor: fit on the train split only, saved next to the checkpoint
    ads, _, splits = load_tables()
    train_ads = ads.merge(splits[["adv_id", split_col]], on="adv_id")
    train_ads = train_ads[train_ads[split_col] == "train"]
    # optional model-disjoint selection val (data.holdout_models, by_model only): a fraction of the train genmodels
    # is held out of training; early stopping uses it. The official val/test are still predicted at the end.
    hold_frac = cfg["data"].get("holdout_models") if split == "by_model" else None
    fit_sub = ival_sub = None
    if hold_frac:
        held = heldout_models(train_ads, hold_frac)
        fit_sub, ival_sub = (lambda d: ~d["genmodel_id"].isin(held)), (lambda d: d["genmodel_id"].isin(held))
        train_ads = train_ads[~train_ads["genmodel_id"].isin(held)]
        print(f"holdout_models: {len(held)} train genmodels held out as model-disjoint selection val")
    pre = (PLRTabPreprocessor if cfg["model"]["type"] == "late_fusion_plr" else TabularPreprocessor)().fit(train_ads)
    pre.save(os.path.join(ckpt_dir, "preprocessor.json"))
    tab_dim = pre.dim
    if cfg["model"]["type"] == "late_fusion_plr":
        cfg["model"]["tab_meta"] = pre.meta()

    model = build_model(cfg, tab_dim)
    kind = model.kind
    # start predicting the mean train log price (otherwise the first epoch is spent learning the bias)
    last = model.head[-1] if isinstance(model.head, nn.Sequential) else model.head
    nn.init.constant_(last.bias, float(train_ads["log_price"].mean()))
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model type={cfg['model']['type']} kind={kind} params={n_params:.1f}M tab_dim={tab_dim}")

    # data
    max_ads = cfg["train"]["max_train_ads"]
    datasets = {}
    parts = [("train", True, "train", fit_sub), ("val", False, "val", None), ("test", False, "test", None)]
    if hold_frac:
        parts.append(("ival", False, "train", ival_sub))  # held-out train genmodels
    for part, train, src_part, sub in parts:
        ds = make_dataset(kind, split_col, src_part, cfg, pre, train, sub)
        n = max_ads if part == "train" else (SMOKE_EVAL_ADS if args.smoke else None)
        if n:
            ds = subset_dataset(ds, n, seed)
        datasets[part] = ds
    train_loader = make_loader(datasets["train"], cfg, True, seed)
    val_loader = make_loader(datasets["val"], cfg, False, seed)
    sel_loader = make_loader(datasets["ival"], cfg, False, seed) if hold_frac else val_loader  # early stopping
    test_loader = make_loader(datasets["test"], cfg, False, seed)
    n_train_rows = len(datasets["train"])
    print(f"train rows={n_train_rows} val rows={len(datasets['val'])} test rows={len(datasets['test'])}")

    # optimizer: backbone and head get different learning rates
    o, t = cfg["optim"], cfg["train"]
    backbone_params = list(model.backbone.parameters()) if hasattr(model, "backbone") else []
    backbone_ids = {id(p) for p in backbone_params}
    head_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    groups = [{"params": head_params, "lr": o["lr_head"]}]
    if backbone_params and o.get("layer_decay"):
        groups += layerwise_groups(model.backbone, o["lr_backbone"], o["layer_decay"])
    elif backbone_params:
        groups.append({"params": backbone_params, "lr": o["lr_backbone"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=o["weight_decay"])
    total_steps = t["epochs"] * len(train_loader)
    scheduler = make_scheduler(optimizer, total_steps, min(t["warmup_steps"], total_steps // 2))
    loss_fn = nn.MSELoss() if t["loss"] == "mse" else nn.SmoothL1Loss(beta=t["huber_beta"])
    use_amp = bool(t["amp"]) and device.type != "cpu"
    scaler = torch.amp.GradScaler("cuda") if (use_amp and device.type == "cuda" and t["amp_dtype"] == "float16") else None
    freeze_epochs = cfg["model"].get("freeze_backbone_epochs", 0)

    curve_path = os.path.join(results_dir, "curves", f"{name}_{split}.csv")
    curve = []
    best_mae, best_epoch, bad = float("inf"), -1, 0
    for epoch in range(t["epochs"]):
        set_backbone_frozen(model, epoch < freeze_epochs)
        model.train()
        t0, run_loss, n_seen = time.time(), 0.0, 0
        bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{t['epochs']}", leave=False)
        for i, batch in enumerate(bar):
            if i == 3:  # time images/s after a few warmup batches
                t_speed, seen_speed = time.time(), 0
            img, tab, y, _ = unpack(batch, kind, device)
            with amp_context(device, use_amp, t["amp_dtype"]):
                pred = model(img, tab)
            loss = loss_fn(pred.float(), y)
            optimizer.zero_grad(set_to_none=True)
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            if t["grad_clip"]:
                nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            if scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            scheduler.step()
            bs = y.shape[0]
            run_loss += loss.item() * bs  # .item() syncs, so the timings are honest on MPS/CUDA
            n_seen += bs
            if i >= 3:
                seen_speed += bs
            if epoch == 0 and i + 1 == min(20, len(train_loader)) and i >= 3:
                ips = seen_speed / (time.time() - t_speed)
                print(f"speed: {ips:.1f} images/s -> est. epoch time {n_train_rows / ips / 60:.1f} min "
                      f"({len(train_loader)} batches)", flush=True)
            bar.set_postfix(loss=f"{run_loss / n_seen:.4f}")
            if t["max_steps"] and i + 1 >= t["max_steps"]:  # quick benchmarking only
                break
        train_loss = run_loss / max(1, n_seen)

        ids, yt, yp = predict(model, sel_loader, device, amp=use_amp, amp_dtype=t["amp_dtype"])
        m = compute_metrics(*ad_level(ids, yt, yp))
        secs = time.time() - t0
        lr = optimizer.param_groups[0]["lr"]
        curve.append({"epoch": epoch + 1, "train_loss": train_loss, "val_mae_log": m["mae_log"],
                      "val_mape": m["mape"], "lr": lr, "seconds": secs})
        pd.DataFrame(curve).to_csv(curve_path, index=False)
        print(f"epoch {epoch + 1}: train_loss={train_loss:.4f} val_mae_log={m['mae_log']:.4f} "
              f"val_mape={m['mape']:.1f}% lr={lr:.2e} ({secs:.0f}s)", flush=True)
        save_checkpoint(os.path.join(ckpt_dir, "last.pt"), model, cfg, tab_dim, epoch + 1, m["mae_log"])
        if m["mae_log"] < best_mae:
            best_mae, best_epoch, bad = m["mae_log"], epoch + 1, 0
            save_checkpoint(os.path.join(ckpt_dir, "best.pt"), model, cfg, tab_dim, epoch + 1, m["mae_log"])
        else:
            bad += 1
            if bad >= t["patience"]:
                print(f"early stopping (best epoch {best_epoch})")
                break
    with open(os.path.join(ckpt_dir, "config.yaml"), "w") as f:
        yaml.safe_dump(cfg, f)

    # final: best checkpoint -> val and test predictions
    model, _, _ = load_checkpoint(os.path.join(ckpt_dir, "best.pt"), device)
    print(f"loaded best checkpoint (epoch {best_epoch}, val_mae_log={best_mae:.4f})")
    for part, loader, is_val in [("val", val_loader, True), ("test", test_loader, False)]:
        ids, yt, yp = predict(model, loader, device, tta_flip=cfg["eval"]["tta_flip"], amp=use_amp,
                              amp_dtype=t["amp_dtype"])
        path = write_predictions(ids, yt, yp, name, split, val=is_val, results_dir=results_dir)
        m = compute_metrics(*ad_level(ids, yt, yp))
        print(f"{part}: n={m['n']} mae_log={m['mae_log']:.4f} rmse_log={m['rmse_log']:.4f} r2={m['r2_log']:.3f} "
              f"mae_gbp={m['mae_gbp']:.0f} mape={m['mape']:.1f}% medape={m['medape']:.1f}%  -> {rel(path)}")


if __name__ == "__main__":
    main()
