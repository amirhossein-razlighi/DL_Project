"""Deep tabular + frozen CLIP on Airbnb (adaptation of scripts/run_deep_fusion.py; the car scripts are not edited).

    uv run python airbnb/run_deep_tabular.py --split random|by_hood [--device cuda] [--stage all|tune|ensemble]

Inputs: PLR / PLE embeddings of the 20 numeric features (quantile-normalised, clipped to [-5, 5], NaN -> learned
'missing' vector), embeddings of room_type and property_type, and optionally a frozen CLIP image token (B/32 or L/14).
Identity tokens: neighbourhood (the analogue of genmodel) and optionally host_id; vocabularies come from TRAIN only, so
held-out neighbourhoods and unseen hosts map to UNKNOWN (index 0) at val/test, and in training each identity is replaced
by UNKNOWN independently with probability id_drop.

Models: mlp_plr (specs only), mlp_plr_clip_id (CLIP B/32 + identity), mlp_plr_clipl14_id (CLIP L/14 + identity); the grid in
airbnb/deep_tabular.yaml (num_emb x id_drop x host-identity) is chosen on VAL only (random: official val; by_hood: val is
already neighbourhood-disjoint). The val-best config per model is evaluated once on test. deep_ensemble_plr = 5 seeds of the
config that is best on val across all three models, per split.
"""
import argparse
import copy
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.preprocessing import QuantileTransformer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from airbnb.build_data import CATEGORICAL_FEATURES, NUMERIC_FEATURES  # noqa: E402
from airbnb.common import RESULTS, ROOT, SEED, load_emb, load_split, metrics, write_pred  # noqa: E402
from src.models.tabular_deep import DeepFusion  # noqa: E402

MODELS = {"mlp_plr": None, "mlp_plr_clip_id": "clip_b32", "mlp_plr_clipl14_id": "clip_l14"}  # name -> embedding
ENSEMBLE = "deep_ensemble_plr"
DEVICE = torch.device("cpu")


def rel(p):
    return os.path.relpath(p, ROOT)


class AirbnbDeepFusion(DeepFusion):
    """DeepFusion with independent identity dropout per identity column (the car version assumes maker + genmodel)."""

    def forward(self, xnum, xmiss, xcat, xid=None, img=None):
        B = xnum.shape[0]
        t = torch.where(xmiss.unsqueeze(-1), self.miss.expand(B, -1, -1), self.num(xnum))
        toks = [t] + [e(xcat[:, i]).unsqueeze(1) for i, e in enumerate(self.cat_emb)]
        if len(self.id_emb):
            if self.training and self.id_drop > 0:
                xid = xid.masked_fill(torch.rand(xid.shape, device=xid.device) < self.id_drop, 0)
            toks += [e(xid[:, i]).unsqueeze(1) for i, e in enumerate(self.id_emb)]
        if self.use_img:
            z = self.img_proj(img).view(B, self.n_img_tokens, self.d)
            if self.training and self.p_img > 0:
                z = torch.where((torch.rand(B, device=xnum.device) < self.p_img).view(B, 1, 1), self.no_img.expand(B, -1, -1), z)
            toks.append(z)
        x = torch.cat(toks, 1)
        if self.backbone == "ft":
            x = torch.cat([self.cls.expand(B, -1, -1), x], 1)
            for b in self.blocks:
                x = b(x)
            return self.head(x[:, 0]).squeeze(-1)
        return self.mlp(x.flatten(1)).squeeze(-1)


class Data:
    def __init__(self, split):
        self.split = split
        self.P = load_split(split)
        fit = self.P["train"]
        self.qt = QuantileTransformer(n_quantiles=min(1000, len(fit)), output_distribution="normal", subsample=10 ** 9,
                                      random_state=SEED).fit(fit[NUMERIC_FEATURES].astype(float))
        zfit = self.qt.transform(fit[NUMERIC_FEATURES].astype(float))
        qs = np.linspace(0, 1, 17)
        self.edges = torch.tensor(np.stack([np.nanquantile(zfit[:, j], qs) for j in range(zfit.shape[1])]), dtype=torch.float32)
        self.cat_vocab = []
        for c in CATEGORICAL_FEATURES:
            vc = fit[c].fillna("Unknown").value_counts()
            self.cat_vocab.append({k: i + 1 for i, k in enumerate(sorted(k for k, n in vc.items() if n >= 20))})
        # identity vocabularies from TRAIN only: column 0 = neighbourhood, column 1 = host_id
        self.id_vocab = [{k: i + 1 for i, k in enumerate(sorted(fit[c].unique()))} for c in ("neighbourhood", "host_id")]
        self.A = {}
        for p, d in self.P.items():
            z = self.qt.transform(d[NUMERIC_FEATURES].astype(float))
            self.A[p] = dict(
                xnum=torch.tensor(np.nan_to_num(z, nan=0.0).clip(-5, 5), dtype=torch.float32), xmiss=torch.tensor(np.isnan(z)),
                xcat=torch.tensor(np.stack([d[c].fillna("Unknown").map(v).fillna(0).astype(int).to_numpy()
                                            for c, v in zip(CATEGORICAL_FEATURES, self.cat_vocab)], 1)),
                xid=torch.tensor(np.stack([d[c].map(v).fillna(0).astype(int).to_numpy()
                                           for c, v in zip(("neighbourhood", "host_id"), self.id_vocab)], 1)),
                y=d["log_price"].to_numpy(), ids=d["adv_id"].to_numpy())
        self.y_mu, self.y_sd = float(fit["log_price"].mean()), float(fit["log_price"].std())
        self.emb_cache = {}
        n_unk = {p: float((self.A[p]["xid"][:, 0] == 0).float().mean()) for p in ("val", "test")}
        print(f"== {split}: " + ", ".join(f"{p}={len(d)}" for p, d in self.P.items()) +
              f"; neighbourhood UNKNOWN share val/test = {n_unk['val']:.2f}/{n_unk['test']:.2f}", flush=True)

    def emb(self, name):
        """Standardised frozen CLIP embedding per partition (train mean/std)."""
        if name not in self.emb_cache:
            e = load_emb(name)
            arr = {p: e.loc[self.P[p]["adv_id"].astype(str)].to_numpy() for p in self.P}
            mu, sd = arr["train"].mean(0), arr["train"].std(0) + 1e-6
            self.emb_cache[name] = {p: torch.tensor((a - mu) / sd, dtype=torch.float32) for p, a in arr.items()}
        return self.emb_cache[name]


def build_model(data, cfg, emb_dim, use_id, use_host):
    id_sizes = ([len(data.id_vocab[0]) + 1] + ([len(data.id_vocab[1]) + 1] if use_host else [])) if use_id else None
    return AirbnbDeepFusion(
        n_num=len(NUMERIC_FEATURES), cat_sizes=[len(v) + 1 for v in data.cat_vocab], id_sizes=id_sizes, img_dim=emb_dim,
        edges=data.edges, num_emb=cfg["num_emb"], d=cfg["d"], n_layers=cfg["n_layers"], heads=cfg["heads"],
        ffn_mult=cfg["ffn_mult"], attn_drop=cfg["attn_drop"], ffn_drop=cfg["ffn_drop"], resid_drop=cfg["resid_drop"],
        backbone=cfg["backbone"], mlp_width=cfg["mlp_width"], mlp_layers=cfg["mlp_layers"], mlp_drop=cfg["mlp_drop"],
        id_drop=cfg["id_drop"], p_img=cfg["p_img"], plr_sigma=cfg["plr_sigma"], n_img_tokens=cfg["n_img_tokens"]).to(DEVICE)


def batch(data, p, idx, emb, use_id, use_host):
    a = data.A[p]
    xid = a["xid"][idx] if use_id else None
    if xid is not None and not use_host:
        xid = xid[:, :1]
    return tuple(None if t is None else t.to(DEVICE) for t in
                 (a["xnum"][idx], a["xmiss"][idx], a["xcat"][idx], xid, emb[p][idx] if emb is not None else None))


@torch.no_grad()
def predict(model, data, p, emb, use_id, use_host, bs=4096):
    model.eval()
    n = len(data.A[p]["y"])
    out = [model(*batch(data, p, torch.arange(i, min(i + bs, n)), emb, use_id, use_host)).cpu() for i in range(0, n, bs)]
    return torch.cat(out).numpy() * data.y_sd + data.y_mu


def train_one(data, cfg, emb_name, use_id, use_host, seed, verbose=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    emb = data.emb(emb_name) if emb_name else None
    model = build_model(data, cfg, emb["train"].shape[1] if emb else None, use_id, use_host)
    ytr = torch.tensor((data.A["train"]["y"] - data.y_mu) / data.y_sd, dtype=torch.float32)
    n, bs, E = len(ytr), cfg["batch_size"], cfg["epochs"]
    opt = torch.optim.AdamW(model.param_groups(cfg["wd"]), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=E * ((n + bs - 1) // bs), pct_start=0.05,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=100)
    g = torch.Generator().manual_seed(seed)
    best, state, bad, curve = 1e9, None, 0, []
    for ep in range(E):
        model.train()
        perm = torch.randperm(n, generator=g)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            loss = torch.nn.functional.mse_loss(model(*batch(data, "train", idx, emb, use_id, use_host)), ytr[idx].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        v = float(np.abs(predict(model, data, "val", emb, use_id, use_host) - data.A["val"]["y"]).mean())
        curve.append(dict(epoch=ep + 1, train_loss=tot / n, val_mae_log=v))
        if verbose:
            print(f"    ep{ep + 1:3d} loss={tot / n:.4f} val_mae_log={v:.4f}", flush=True)
        if v < best - 1e-5:
            best, state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(state)
    return model, curve, best, emb


def grid_configs(cfgs, name):
    spec = cfgs["grid_id"] if MODELS[name] else cfgs["grid_noid"]
    keys = list(spec)
    out = []
    for combo in itertools.product(*[spec[k] for k in keys]):
        o = dict(zip(keys, combo))
        label = f"{o['num_emb']}" + (f"_id{int(round(o['id_drop'] * 100))}" + ("_host" if o["host"] else "") if MODELS[name] else "")
        out.append(dict(o, label=label))
    return out


def write_all(data, model, emb, use_id, use_host, name, split, curve=None):
    paths = []
    for p, is_val in [("val", True), ("test", False)]:
        pred = predict(model, data, p, emb, use_id, use_host)
        paths.append(write_pred(data.A[p]["ids"], data.A[p]["y"], pred, name, split, val=is_val))
    m = metrics(paths[1])
    if m["mape"] < 1.0 or m["r2_log"] > 0.995:  # leakage guard
        raise SystemExit(f"STOP: possible leakage in {name} {split}: MAPE {m['mape']:.2f}% R2 {m['r2_log']:.3f}")
    if curve is not None:
        os.makedirs(os.path.join(RESULTS, "curves"), exist_ok=True)
        pd.DataFrame(curve).to_csv(os.path.join(RESULTS, "curves", f"{name}_{split}.csv"), index=False)
    return m


def main():
    global DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["random", "by_hood"], required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--config", default=os.path.join(ROOT, "airbnb", "deep_tabular.yaml"))
    ap.add_argument("--stage", choices=["all", "tune", "ensemble"], default="all")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    DEVICE = torch.device(a.device)
    torch.set_num_threads(4)
    cfgs = yaml.safe_load(open(a.config))
    base = cfgs["base"]
    data = Data(a.split)
    os.makedirs(os.path.join(RESULTS, "logs"), exist_ok=True)
    tune_path = os.path.join(RESULTS, "logs", "deep_tabular_tuning.csv")
    best_path = os.path.join(RESULTS, "logs", f"deep_tabular_best_{a.split}.json")
    if a.stage in ("all", "tune"):
        rows, best_overall = [], None
        for name, emb_name in MODELS.items():
            use_id = emb_name is not None  # mlp_plr = specs only (no image, no identity)
            res = []
            for over in grid_configs(cfgs, name)[: 1 if a.smoke else None]:
                cfg = dict(base, **{k: v for k, v in over.items() if k not in ("host", "label")})
                if a.smoke:
                    cfg["epochs"] = 2
                use_host = bool(over.get("host", False)) and use_id
                t0 = time.time()
                model, curve, val, emb = train_one(data, cfg, emb_name, use_id, use_host, SEED)
                rows.append(dict(model=name, split=a.split, config=over["label"], val_mae_log=val, epochs_run=len(curve),
                                 best_epoch=int(np.argmin([c["val_mae_log"] for c in curve])) + 1, minutes=(time.time() - t0) / 60))
                print(f"  {name} {a.split} {over['label']}: val_mae_log={val:.4f} epochs={len(curve)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
                res.append((val, model, curve, over, cfg, emb, use_host))
            val, model, curve, over, cfg, emb, use_host = min(res, key=lambda r: r[0])
            m = write_all(data, model, emb, use_id, use_host, name, a.split, curve)  # test predicted once, val-best config
            print(f"{name} {a.split}: chose {over['label']} val={val:.4f} | test mae_log={m['mae_log']:.4f} mape={m['mape']:.1f}%", flush=True)
            if best_overall is None or val < best_overall["val"]:
                best_overall = dict(model=name, label=over["label"], val=val, cfg={k: v for k, v in over.items()})
        old = pd.read_csv(tune_path) if os.path.exists(tune_path) else pd.DataFrame()
        if len(old):
            old = old[old["split"] != a.split]
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(tune_path, index=False)
        json.dump(best_overall, open(best_path, "w"), indent=1)
        print(f"best on val across models ({a.split}): {best_overall}", flush=True)
    if a.stage in ("all", "ensemble"):
        best = json.load(open(best_path))
        name, over = best["model"], best["cfg"]
        emb_name, use_id = MODELS[name], MODELS[name] is not None
        cfg = dict(base, **{k: v for k, v in over.items() if k not in ("host", "label")})
        use_host = bool(over.get("host", False)) and use_id
        n_seeds = 2 if a.smoke else cfgs["ensemble_seeds"]
        preds = {"val": [], "test": []}
        for k in range(n_seeds):
            model, curve, val, emb = train_one(data, cfg, emb_name, use_id, use_host, SEED + k)
            for p in preds:
                preds[p].append(predict(model, data, p, emb, use_id, use_host))
            print(f"  seed {SEED + k}: val_mae_log={val:.4f}", flush=True)
        paths = [write_pred(data.A[p]["ids"], data.A[p]["y"], np.mean(preds[p], 0), ENSEMBLE, a.split, val=(p == "val")) for p in ("val", "test")]
        m = metrics(paths[1])
        if m["mape"] < 1.0 or m["r2_log"] > 0.995:
            raise SystemExit(f"STOP: possible leakage in {ENSEMBLE} {a.split}")
        print(f"{ENSEMBLE} {a.split} ({name}:{over['label']}): test mae_log={m['mae_log']:.4f} mape={m['mape']:.1f}% r2={m['r2_log']:.3f}", flush=True)


if __name__ == "__main__":
    main()
