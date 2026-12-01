"""Deep tabular + CLIP fusion models (PLR/PLE embeddings, FT-Transformer, identity dropout, deep ensemble).

Models (lowercase names = predictions CSV names):
  tabular_mlp_plr, ft_transformer_tabular, ft_transformer_clip, ft_transformer_clip_id, mlp_plr_clip_id, deep_ensemble

Protocol: configs are chosen on val only. For by_ad the selection set is the official val. For by_model the official
val shares genmodels with train, so a model-disjoint INTERNAL val is used for selection AND early stopping: 12% of the
by_model train genmodels (seed 42) are held out of training (and used as internal val). Test is predicted once per
final model, after selection. CPU only.

Usage: uv run python scripts/run_deep_fusion.py [--smoke] [--results-dir D] [--split by_ad|by_model] [--only NAME]
"""
import argparse
import copy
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
from src.data.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES  # noqa: E402
from src.models.tabular_deep import DeepFusion  # noqa: E402
from src.utils import REPO_ROOT, SEED, SPLIT_COLS, set_seed, write_predictions  # noqa: E402

PARTS = ["train", "val", "test"]
EMB_DIR = os.path.join(REPO_ROOT, "data/emb")
DEVICE = torch.device("cpu")  # set by --device
HOLDOUT_FRAC = 0.12


# ----------------------------------------------------------------------------------------------- data
class Data:
    """All tensors for one split. `fit` = rows used for training, `sel` = selection val (+ official val, test)."""

    def __init__(self, split, smoke=False, train_frac=None):
        ads = pd.read_parquet(os.path.join(REPO_ROOT, "data/ads_clean.parquet"))
        splits = pd.read_parquet(os.path.join(REPO_ROOT, "data/splits.parquet"))
        col = SPLIT_COLS[split]
        df = ads.merge(splits[["adv_id", col]], on="adv_id", validate="one_to_one")
        P = {p: df[df[col] == p].reset_index(drop=True) for p in PARTS}
        if smoke:
            P["train"] = P["train"].sample(500, random_state=SEED).reset_index(drop=True)
        if train_frac:  # data-efficiency experiments only (scripts/data_efficiency.py); default None = all train ads
            P["train"] = P["train"].sample(frac=train_frac, random_state=SEED).reset_index(drop=True)
        if split == "by_model":  # internal model-disjoint validation inside train
            gms = np.array(sorted(P["train"]["genmodel_id"].unique()))
            rng = np.random.default_rng(SEED)
            held = set(rng.choice(gms, max(1, int(round(HOLDOUT_FRAC * len(gms)))), replace=False))
            m = P["train"]["genmodel_id"].isin(held)
            P["ival"] = P["train"][m].reset_index(drop=True)
            P["fit"] = P["train"][~m].reset_index(drop=True)
            self.sel_name = "ival"
        else:
            P["fit"] = P["train"]
            self.sel_name = "val"
        self.P, self.split = P, split
        fit = P["fit"]
        # numeric: quantile transform to normal (fit rows), NaN kept as mask
        self.qt = QuantileTransformer(n_quantiles=min(1000, len(fit)), output_distribution="normal",
                                      subsample=10 ** 9, random_state=SEED).fit(fit[NUMERIC_FEATURES].astype(float))
        zfit = self.qt.transform(fit[NUMERIC_FEATURES].astype(float))
        qs = np.linspace(0, 1, 17)  # 16 quantile bins
        self.edges = torch.tensor(np.stack([np.nanquantile(zfit[:, j], qs) for j in range(zfit.shape[1])]),
                                  dtype=torch.float32)
        # categoricals: NaN -> "Unknown"; index 0 = unseen/rare
        self.cat_vocab = []
        for c in CATEGORICAL_FEATURES:
            vc = fit[c].fillna("Unknown").value_counts()
            self.cat_vocab.append({k: i + 1 for i, k in enumerate(sorted(k for k, n in vc.items() if n >= 20))})
        self.id_vocab = [{k: i + 1 for i, k in enumerate(sorted(fit[c].unique()))} for c in ("maker", "genmodel_id")]
        self.y_mu, self.y_sd = float(fit["log_price"].mean()), float(fit["log_price"].std())
        # CLIP rows (per image); a model may switch the embedding with set_emb (EMB_FOR)
        self.set_emb("clip_b32")

    def set_emb(self, name):
        """Load the frozen image embedding `name` (data/emb/<name>.npy) and align it with the ads."""
        P = self.P
        emb = np.load(os.path.join(EMB_DIR, f"{name}.npy")).astype(np.float32)
        eidx = pd.read_parquet(os.path.join(EMB_DIR, f"{name}_index.parquet"))["adv_id"].to_numpy()
        self.emb_name = name
        self.A, self.I = {}, {}
        for p in ["fit"] + [q for q in ["val", "test", "ival"] if q in P]:
            d = P[p]
            z = self.qt.transform(d[NUMERIC_FEATURES].astype(float))
            miss = np.isnan(z)
            xnum = np.nan_to_num(z, nan=0.0).clip(-5, 5)
            xcat = np.stack([d[c].fillna("Unknown").map(v).fillna(0).astype(int).to_numpy()
                             for c, v in zip(CATEGORICAL_FEATURES, self.cat_vocab)], 1)
            xid = np.stack([d[c].map(v).fillna(0).astype(int).to_numpy()
                            for c, v in zip(("maker", "genmodel_id"), self.id_vocab)], 1)
            self.A[p] = dict(xnum=torch.tensor(xnum, dtype=torch.float32), xmiss=torch.tensor(miss),
                             xcat=torch.tensor(xcat), xid=torch.tensor(xid),
                             y=d["log_price"].to_numpy(), ids=d["adv_id"].to_numpy())
            pos = pd.DataFrame({"adv_id": eidx, "row": np.arange(len(eidx))})
            ad_pos = d[["adv_id"]].reset_index().rename(columns={"index": "ad_row"})
            self.I[p] = pos.merge(ad_pos, on="adv_id")
        self.emb = emb
        fr = emb[self.I["fit"]["row"].to_numpy()]
        self.emb_mu, self.emb_sd = fr.mean(0), fr.std(0) + 1e-6

    def rows(self, p, per_image):
        """Row-level tensors for partition p: dict of tensors + ad_row index + img."""
        a = self.A[p]
        if per_image:
            ar = torch.tensor(self.I[p]["ad_row"].to_numpy())
            img = torch.tensor((self.emb[self.I[p]["row"].to_numpy()] - self.emb_mu) / self.emb_sd)
        else:
            ar, img = torch.arange(len(a["y"])), None
        return dict(xnum=a["xnum"][ar], xmiss=a["xmiss"][ar], xcat=a["xcat"][ar], xid=a["xid"][ar], img=img,
                    ad_row=ar.numpy(), y=torch.tensor((a["y"][ar.numpy()] - self.y_mu) / self.y_sd, dtype=torch.float32))


def batch_args(R, idx, use_img, use_id):
    args = (R["xnum"][idx], R["xmiss"][idx], R["xcat"][idx], R["xid"][idx] if use_id else None,
            R["img"][idx] if use_img else None)
    return tuple(None if t is None else t.to(DEVICE) for t in args)


@torch.no_grad()
def predict_rows(model, R, use_img, use_id, bs=4096):
    model.eval()
    out = [model(*batch_args(R, torch.arange(i, min(i + bs, len(R["y"]))), use_img, use_id))
           for i in range(0, len(R["y"]), bs)]
    return torch.cat(out).cpu().numpy()


def ad_pred(data, p, R, z):
    """Row predictions (standardized) -> ad-level log-price predictions (mean over an ad's images)."""
    n = len(data.A[p]["y"])
    s = np.bincount(R["ad_row"], weights=z, minlength=n)
    c = np.bincount(R["ad_row"], minlength=n)
    return s / np.maximum(c, 1) * data.y_sd + data.y_mu, c


def mae_log(data, p, R, z):
    pred, c = ad_pred(data, p, R, z)
    ok = c > 0
    return float(np.abs(pred[ok] - data.A[p]["y"][ok]).mean())


# ----------------------------------------------------------------------------------------------- training
def build_model(data, cfg, use_img, use_id):
    return DeepFusion(
        n_num=len(NUMERIC_FEATURES), cat_sizes=[len(v) + 1 for v in data.cat_vocab],
        id_sizes=[len(v) + 1 for v in data.id_vocab] if use_id else None,
        img_dim=data.emb.shape[1] if use_img else None, edges=data.edges, num_emb=cfg["num_emb"], d=cfg["d"],
        n_layers=cfg["n_layers"], heads=cfg["heads"], ffn_mult=cfg["ffn_mult"], attn_drop=cfg["attn_drop"],
        ffn_drop=cfg["ffn_drop"], resid_drop=cfg["resid_drop"], backbone=cfg["backbone"],
        mlp_width=cfg["mlp_width"], mlp_layers=cfg["mlp_layers"], mlp_drop=cfg["mlp_drop"],
        id_drop=cfg["id_drop"], p_img=cfg["p_img"], plr_sigma=cfg["plr_sigma"], n_img_tokens=cfg["n_img_tokens"]).to(DEVICE)


def train_one(data, cfg, use_img, use_id, seed, epochs=None, verbose=True):
    """Train with AdamW + cosine; early stopping on selection-val ad-level MAE log. Returns model(best), curve."""
    set_seed(seed)
    per_image = use_img
    Rtr, Rsel = data.rows("fit", per_image), data.rows(data.sel_name, per_image)
    model = build_model(data, cfg, use_img, use_id)
    E = epochs or cfg["epochs"]
    opt = torch.optim.AdamW(model.param_groups(cfg["wd"]), lr=cfg["lr"])
    bs, n = cfg["batch_size"], len(Rtr["y"])
    steps = E * ((n + bs - 1) // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=steps, pct_start=0.05,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=100)
    lossf = torch.nn.HuberLoss(delta=cfg["huber"]) if cfg["huber"] else torch.nn.MSELoss()
    best, best_state, bad, curve = 1e9, None, 0, []
    g = torch.Generator().manual_seed(seed)
    for ep in range(E):
        model.train()
        t0, tot = time.time(), 0.0
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            loss = lossf(model(*batch_args(Rtr, idx, use_img, use_id)), Rtr["y"][idx].to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        v = mae_log(data, data.sel_name, Rsel, predict_rows(model, Rsel, use_img, use_id))
        curve.append(dict(epoch=ep + 1, train_loss=tot / n, val_mae_log=v, lr=sched.get_last_lr()[0], sec=time.time() - t0))
        if verbose:
            print(f"    ep{ep + 1:3d} loss={tot / n:.4f} sel_val_mae={v:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if v < best - 1e-5:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, curve, best


def evaluate(data, model, use_img, use_id, parts):
    out = {}
    for p in parts:
        R = data.rows(p, use_img)
        pred, c = ad_pred(data, p, R, predict_rows(model, R, use_img, use_id))
        out[p] = pred
    return out


EMB_FOR = {"mlp_plr_clipl14_id": "clip_l14",
           "mlp_plr_clip_vlm_id": "clip_b32_vlm", "mlp_plr_vlm_id": "vlm_only"}  # VLM features: scripts/build_vlm_features.py  # frozen embedding per model (default clip_b32)
MODELS = {  # name -> (use_img, use_id)
    "tabular_mlp_plr": (False, False), "ft_transformer_tabular": (False, False),
    "ft_transformer_clip": (True, False), "ft_transformer_clip_id": (True, True), "mlp_plr_clip_id": (True, True),
    "mlp_plr_clipl14_id": (True, True),
    "mlp_plr_clip_vlm_id": (True, True), "mlp_plr_vlm_id": (True, True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=None, help="default: results/ (a temp dir with --smoke)")
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/deep_fusion.yaml"))
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--split", default="all")
    ap.add_argument("--only", default=None, help="model name, or deep_ensemble")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="cpu | cuda")
    ap.add_argument("--ens-name", default="deep_ensemble", help="deep_ensemble: output model name")
    ap.add_argument("--ens-config", default=None, help="deep_ensemble: '<model>:<config name>' (default from yaml)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    global DEVICE
    DEVICE = torch.device(a.device)
    cfgs = yaml.safe_load(open(a.config))
    base = cfgs["base"]
    import tempfile
    R_ = a.results_dir or (tempfile.mkdtemp(prefix="deep_fusion_smoke_") if a.smoke else os.path.join(REPO_ROOT, "results"))
    print("results dir:", os.path.relpath(R_, REPO_ROOT) if R_.startswith(REPO_ROOT) else R_, flush=True)
    for d in ["curves", "logs", "val"]:
        os.makedirs(os.path.join(R_, d), exist_ok=True)
    log_path = os.path.join(R_, "logs", "deep_fusion_tuning.csv")

    def log_rows(rows):
        new = pd.DataFrame(rows)
        if os.path.exists(log_path):
            old = pd.read_csv(log_path)
            new = pd.concat([old, new], ignore_index=True)
        new.to_csv(log_path, index=False)

    splits = list(SPLIT_COLS) if a.split == "all" else [a.split]
    for split in splits:
        data = Data(split, a.smoke)
        print(f"== {split}: ads { {p: len(v) for p, v in data.P.items()} } selection set = {data.sel_name}", flush=True)
        names = [n for n in MODELS if n not in EMB_FOR] if a.only in (None,) else ([a.only] if a.only != "deep_ensemble" else [])
        for name in names:
            use_img, use_id = MODELS[name]
            if use_img and data.emb_name != EMB_FOR.get(name, "clip_b32"):
                data.set_emb(EMB_FOR.get(name, "clip_b32"))
            grid = cfgs["experiments"][name]
            if a.smoke:
                grid = grid[:1]
            results, rows = [], []
            for ci, over in enumerate(grid):
                cfg = dict(base, **over)
                if a.smoke:
                    cfg["epochs"] = 2
                label = over.get("label", f"c{ci}")
                t0 = time.time()
                model, curve, best = train_one(data, cfg, use_img, use_id, SEED)
                pv = evaluate(data, model, use_img, use_id, ["val"])["val"]
                off_val = float(np.abs(pv - data.A["val"]["y"]).mean())
                rows.append(dict(model=name, split=split, config=label, cfg=json.dumps(over), sel_set=data.sel_name,
                                 sel_val_mae_log=best, official_val_mae_log=off_val, epochs_run=len(curve),
                                 best_epoch=int(np.argmin([c["val_mae_log"] for c in curve])) + 1,
                                 minutes=(time.time() - t0) / 60))
                print(f"  {name} {split} {label}: sel_val={best:.4f} official_val={off_val:.4f} "
                      f"epochs={len(curve)} ({(time.time() - t0) / 60:.1f} min)", flush=True)
                results.append((best, model, curve, label))
            log_rows(rows)
            best, model, curve, label = min(results, key=lambda r: r[0])
            pd.DataFrame(curve).to_csv(os.path.join(R_, "curves", f"{name}_{split}.csv"), index=False)
            pr = evaluate(data, model, use_img, use_id, ["val", "test"])
            for p, is_val in [("val", True), ("test", False)]:
                write_predictions(data.A[p]["ids"], data.A[p]["y"], pr[p], name, split, val=is_val, results_dir=R_)
            print(f"{name} {split}: chose {label}, sel_val={best:.4f}", flush=True)

        if a.only == "deep_ensemble":
            mname, label = (a.ens_config or cfgs["ensemble"][split]).split(":")
            use_img, use_id = MODELS[mname]
            if use_img and data.emb_name != EMB_FOR.get(mname, "clip_b32"):
                data.set_emb(EMB_FOR.get(mname, "clip_b32"))
            over = next(o for o in cfgs["experiments"][mname] if o.get("label") == label)
            cfg = dict(base, **over)
            if a.smoke:
                cfg["epochs"] = 2
            n_seeds = 2 if a.smoke else cfgs["ensemble_seeds"]
            preds = {"val": [], "test": []}
            rows = []
            for k in range(n_seeds):
                t0 = time.time()
                model, curve, best = train_one(data, cfg, use_img, use_id, SEED + k)
                pr = evaluate(data, model, use_img, use_id, ["val", "test"])
                for p in preds:
                    preds[p].append(pr[p])
                tm = float(np.abs(pr["test"] - data.A["test"]["y"]).mean())
                rows.append(dict(split=split, member=f"{mname}:{label}", seed=SEED + k, sel_set=data.sel_name,
                                 sel_val_mae_log=best,
                                 official_val_mae_log=float(np.abs(pr["val"] - data.A["val"]["y"]).mean()),
                                 test_mae_log=tm, minutes=(time.time() - t0) / 60))
                print(f"  seed {SEED + k}: sel_val={best:.4f} test={tm:.4f}", flush=True)
            ens = {p: np.mean(preds[p], 0) for p in preds}
            for p, is_val in [("val", True), ("test", False)]:
                write_predictions(data.A[p]["ids"], data.A[p]["y"], ens[p], a.ens_name, split, val=is_val,
                                  results_dir=R_)
            rows.append(dict(split=split, member=f"ensemble_mean:{mname}:{label}", seed=-1,
                             official_val_mae_log=float(np.abs(ens["val"] - data.A["val"]["y"]).mean()),
                             test_mae_log=float(np.abs(ens["test"] - data.A["test"]["y"]).mean())))
            ep = os.path.join(R_, "logs", f"{a.ens_name}_seeds.csv")
            new = pd.DataFrame(rows)
            if os.path.exists(ep):
                old = pd.read_csv(ep)
                new = pd.concat([old[old["split"] != split], new], ignore_index=True)
            new.to_csv(ep, index=False)
            print(f"{a.ens_name} {split}: test mae log {rows[-1]['test_mae_log']:.4f}", flush=True)


if __name__ == "__main__":
    main()
