"""End-to-end late_fusion_plr on Airbnb: fine-tuned CLIP image tower + the deep tabular branch (PLR/PLE numeric embeddings,
categorical embeddings, neighbourhood [+ host] identity tokens with UNKNOWN dropout -> 3x512 MLP), concat -> MLP head.

    uv run python airbnb/train_e2e_plr.py --backbone b16 --split random|by_hood

The tabular settings (numeric embedding, id_drop, host identity) are those of the config that is best on VAL in
airbnb/results/logs/deep_tabular_best_<split>.json. Same recipe as airbnb/train_e2e.py (lr_head 1e-3, lr_backbone 1e-5,
bf16, up to 10 epochs, patience 3); early stopping on val (random: official val; by_hood: neighbourhood-disjoint val).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from airbnb.build_data import NUMERIC_FEATURES  # noqa: E402
from airbnb.common import RESULTS, ROOT, metrics, write_pred  # noqa: E402
from airbnb.run_deep_tabular import AirbnbDeepFusion, Data  # noqa: E402
from airbnb.train_e2e import BACKBONES, BATCH, Listings, predict  # noqa: E402
from src.models.image_models import make_backbone, make_mlp  # noqa: E402
import yaml  # noqa: E402


class LateFusionPLRAirbnb(nn.Module):
    kind = "both"

    def __init__(self, backbone_name, n_num, cat_sizes, id_sizes, edges, cfg, head_hidden=256, dropout=0.1, image_dropout=0.1):
        super().__init__()
        self.backbone = make_backbone(backbone_name, True, 224)
        self.tab = AirbnbDeepFusion(n_num=n_num, cat_sizes=cat_sizes, id_sizes=id_sizes, img_dim=None, edges=edges,
                                    num_emb=cfg["num_emb"], d=cfg["d"], backbone="mlp", mlp_width=cfg["mlp_width"],
                                    mlp_layers=cfg["mlp_layers"], mlp_drop=cfg["mlp_drop"], id_drop=cfg["id_drop"],
                                    plr_sigma=cfg["plr_sigma"])
        self.tab.mlp[-1] = nn.Identity()  # return the 512-d hidden features instead of a scalar
        self.n_num, self.n_cat, self.n_id = n_num, len(cat_sizes), len(id_sizes)
        self.head = make_mlp(self.backbone.num_features + cfg["mlp_width"], head_hidden, 1, dropout)
        self.image_dropout = image_dropout

    def forward(self, img, tab):
        n, c = self.n_num, self.n_cat
        f_img = self.backbone(img)
        if self.training and self.image_dropout > 0:
            f_img = f_img * (torch.rand(f_img.shape[0], 1, device=f_img.device) >= self.image_dropout).to(f_img.dtype)
        f_tab = self.tab(tab[:, :n].float(), tab[:, n:2 * n] > 0.5, tab[:, 2 * n:2 * n + c].long(),
                         tab[:, 2 * n + c:2 * n + c + self.n_id].long()).to(f_img.dtype)
        return self.head(torch.cat([f_img, f_tab], 1)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=list(BACKBONES), default="b16")
    ap.add_argument("--split", choices=["random", "by_hood"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda")
    name = f"late_fusion_plr_{a.backbone}"
    cfgs = yaml.safe_load(open(os.path.join(ROOT, "airbnb", "deep_tabular.yaml")))
    best = json.load(open(os.path.join(RESULTS, "logs", f"deep_tabular_best_{a.split}.json")))["cfg"]
    cfg = dict(cfgs["base"], num_emb=best["num_emb"], id_drop=best.get("id_drop", cfgs["base"]["id_drop"]))
    use_host = bool(best.get("host", False))
    print(f"tabular branch from val-best deep config: {best}", flush=True)
    data = Data(a.split)
    parts = data.P
    if a.smoke:
        a.epochs = 1
        parts = {p: d.head(300) for p, d in parts.items()}
    packed = {}
    for p in ("train", "val", "test"):
        A = data.A[p]
        n = len(parts[p])
        ids = A["xid"][:n, : (2 if use_host else 1)]
        packed[p] = torch.cat([A["xnum"][:n], A["xmiss"][:n].float(), A["xcat"][:n].float(), ids.float()], 1).numpy()
    pc = timm.models.get_pretrained_cfg(BACKBONES[a.backbone])
    norm = T.Normalize(tuple(pc.mean), tuple(pc.std))
    tf_train = T.Compose([T.RandomResizedCrop(224, scale=(0.8, 1.0)), T.RandomHorizontalFlip(), T.ToTensor(), norm])
    tf_eval = T.Compose([T.Resize((224, 224)), T.ToTensor(), norm])
    ds = {p: Listings(parts[p], packed[p], tf_train if p == "train" else tf_eval) for p in parts}
    bs = BATCH[a.backbone]
    g = torch.Generator().manual_seed(a.seed)
    loaders = {"train": DataLoader(ds["train"], bs, shuffle=True, drop_last=True, num_workers=8, generator=g, persistent_workers=True)}
    for p in ("val", "test"):
        loaders[p] = DataLoader(ds[p], bs, num_workers=8)
    id_sizes = [len(data.id_vocab[0]) + 1] + ([len(data.id_vocab[1]) + 1] if use_host else [])
    model = LateFusionPLRAirbnb(BACKBONES[a.backbone], len(NUMERIC_FEATURES), [len(v) + 1 for v in data.cat_vocab],
                                id_sizes, data.edges, cfg)
    nn.init.constant_(model.head[-1].bias, float(parts["train"]["log_price"].mean()))
    model.to(device)
    bb = {id(p) for p in model.backbone.parameters()}
    opt = torch.optim.AdamW([{"params": [p for p in model.parameters() if id(p) not in bb], "lr": 1e-3},
                             {"params": list(model.backbone.parameters()), "lr": 1e-5}], weight_decay=0.05)
    total = a.epochs * len(loaders["train"])
    warm = min(200, total // 2)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm)))))
    lossf = nn.SmoothL1Loss(beta=0.1)
    ckpt_dir = os.path.join(os.environ.get("AIRBNB_CKPT", os.path.join(ROOT, "checkpoints", "airbnb")), f"{name}_{a.split}")
    os.makedirs(ckpt_dir, exist_ok=True)
    best_v, best_ep, bad, t_start = float("inf"), 0, 0, time.time()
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
        if v < best_v:
            best_v, best_ep, bad = v, ep, 0
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stopping (best epoch {best_ep})")
                break
    model.load_state_dict(torch.load(os.path.join(ckpt_dir, "best.pt"), map_location=device))
    print(f"loaded best checkpoint (epoch {best_ep}, val_mae_log={best_v:.4f})")
    for part, is_val in [("val", True), ("test", False)]:
        ids, yt, yp = predict(model, loaders[part], device)
        path = write_pred(ids, yt, yp, name, a.split, val=is_val)
        m = metrics(path)
        if not is_val and (m["mape"] < 1.0 or m["r2_log"] > 0.995):
            raise SystemExit(f"STOP: possible leakage in {name} {a.split}")
        print(f"{part}: n={m['n']} mae_log={m['mae_log']:.4f} mape={m['mape']:.1f}% mae={m['mae_gbp']:.0f} r2={m['r2_log']:.3f} "
              f"-> {os.path.relpath(path, ROOT)}", flush=True)
    print(f"WALL_SECONDS={time.time() - t_start:.0f} epochs_run={ep} best_epoch={best_ep}")


if __name__ == "__main__":
    main()
