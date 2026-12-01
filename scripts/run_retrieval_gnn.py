"""Retrieval-augmented graph attention (multimodal TabR-style GNN) for used-car prices. See src/models/retrieval_gnn.py.

    uv run python scripts/run_retrieval_gnn.py --split by_ad|by_model [--device cuda] [--stage all|tune|ensemble] [--smoke]

Nodes = ads (one node per ad; the frozen CLIP B/32 image embedding is averaged over the ad's photos). Each query attends over
its top-k nearest neighbours from the CANDIDATE POOL = the ads used for training (by_ad: train; by_model: the 'fit' part, i.e.
train minus the 12% held-out genmodels that form the model-disjoint selection set, exactly as in run_deep_fusion.py).
Leakage rules: val/test ads are never candidates, so their labels are never read; a training query never sees itself or
any ad of its identical-photo group (relisted cars); with probability p_gm a training query also may not see ads of its own
genmodel (neighbour dropout: at by_model test time the genmodel is always unseen).
Selection on the selection set only (by_ad: official val; by_model: internal model-disjoint val); test predicted once per
final model. Outputs: results/retrieval_gnn_<split>.csv, results/retrieval_gnn_ensemble_<split>.csv (+ val/), tuning log,
and results/logs/retrieval_gnn_neighbours_<split>.csv (top neighbours and attention weights for the test ads).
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_deep_fusion as rdf  # noqa: E402
from src.data.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES  # noqa: E402
from src.evaluate import compute_metrics  # noqa: E402
from src.models.retrieval_gnn import RetrievalGNN  # noqa: E402
from src.utils import SEED, set_seed, write_predictions  # noqa: E402

DEVICE = torch.device("cpu")
R = os.path.join(ROOT, "results")


def photo_groups(ad_ids):
    """Union-find over identical photos (md5) -> group id per ad (same rule as the official splits)."""
    im = pd.read_parquet(os.path.join(ROOT, "data", "images.parquet"))
    im = im[im["adv_id"].isin(set(ad_ids))]
    pos = {a: i for i, a in enumerate(ad_ids)}
    parent = list(range(len(ad_ids)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    first = {}
    for a, m in zip(im["adv_id"], im["md5"]):
        i = pos[a]
        if m in first:
            ra, rb = find(i), find(first[m])
            if ra != rb:
                parent[ra] = rb
        else:
            first[m] = i
    return np.array([find(i) for i in range(len(ad_ids))])


class Graph:
    """Ad-level tensors for every partition + the candidate pool (fit part)."""

    def __init__(self, split, smoke=False, emb="clip_b32"):
        self.d = rdf.Data(split, smoke)
        d = self.d
        if emb != "clip_b32":
            d.set_emb(emb)  # frozen embedding of the image token (clip_b32 default, or clip_l14)
        self.emb_name = emb
        self.parts = ["fit"] + [p for p in ("val", "test", "ival") if p in d.A]
        self.T = {}
        for p in self.parts:
            a = d.A[p]
            rows = d.I[p]
            n = len(a["y"])
            e = np.zeros((n, d.emb.shape[1]), np.float32)
            np.add.at(e, rows["ad_row"].to_numpy(), d.emb[rows["row"].to_numpy()])
            cnt = np.bincount(rows["ad_row"].to_numpy(), minlength=n)[:, None]
            e = e / np.maximum(cnt, 1)
            self.T[p] = dict(xnum=a["xnum"], xmiss=a["xmiss"], xcat=a["xcat"], xid=a["xid"], img_raw=e,
                             y=torch.tensor((a["y"] - d.y_mu) / d.y_sd, dtype=torch.float32), y_log=a["y"], ids=a["ids"])
        mu, sd = self.T["fit"]["img_raw"].mean(0), self.T["fit"]["img_raw"].std(0) + 1e-6  # fit-ad statistics
        for p in self.parts:
            self.T[p]["img"] = torch.tensor((self.T[p]["img_raw"] - mu) / sd, dtype=torch.float32)
        fit = d.P["fit"]
        self.gm = torch.tensor(pd.factorize(fit["genmodel_id"])[0], dtype=torch.long)
        self.grp = torch.tensor(photo_groups(fit["adv_id"].tolist()), dtype=torch.long)
        self.sel = d.sel_name
        print(f"== {split} [{emb}]: candidate pool (fit) = {len(fit)} ads; selection set = {self.sel}; "
              + ", ".join(f"{p}={len(self.T[p]['y'])}" for p in self.parts), flush=True)

    def inputs(self, p, idx, use_id):
        t = self.T[p]
        return tuple(None if x is None else x.to(DEVICE) for x in
                     (t["xnum"][idx], t["xmiss"][idx], t["xcat"][idx], t["xid"][idx] if use_id else None, t["img"][idx]))


def make_model(g, cfg):
    d = g.d
    enc = dict(n_num=len(NUMERIC_FEATURES), cat_sizes=[len(v) + 1 for v in d.cat_vocab],
               id_sizes=[len(v) + 1 for v in d.id_vocab], img_dim=g.T["fit"]["img"].shape[1], edges=d.edges,
               num_emb=cfg["num_emb"], d=cfg["d_tok"], backbone="mlp", mlp_width=cfg["mlp_width"], mlp_layers=cfg["mlp_layers"],
               mlp_drop=cfg["mlp_drop"], id_drop=cfg["id_drop"], p_img=cfg["p_img"], plr_sigma=cfg["plr_sigma"])
    return RetrievalGNN(enc, d=cfg["d"], k=cfg["k"], pred_hidden=cfg["pred_hidden"], dropout=cfg["dropout"]).to(DEVICE)


@torch.no_grad()
def pool_keys(model, g, bs=8192):
    """Keys and encodings of the whole candidate pool, encoder in eval mode (deterministic search)."""
    was = model.training
    model.eval()
    n = len(g.T["fit"]["y"])
    ks = [model.key(model.encode(*g.inputs("fit", torch.arange(i, min(i + bs, n)), True))) for i in range(0, n, bs)]
    model.train(was)
    return torch.cat(ks)


@torch.no_grad()
def predict(model, g, p, bs=2048, attention=False):
    model.eval()
    keys = pool_keys(model, g)
    cand_y = g.T["fit"]["y"].to(DEVICE)
    fn = lambda idx: model.encode(*g.inputs("fit", idx.cpu(), True))
    n = len(g.T[p]["y"])
    out, nb, att = [], [], []
    for i in range(0, n, bs):
        idx = torch.arange(i, min(i + bs, n))
        r = model(g.inputs(p, idx, True), keys, fn, cand_y, return_attention=attention)
        if attention:
            out.append(r[0].cpu()), nb.append(r[1].cpu()), att.append(r[2].cpu())
        else:
            out.append(r.cpu())
    pred = torch.cat(out).numpy() * g.d.y_sd + g.d.y_mu
    if attention:
        return pred, torch.cat(nb).numpy(), torch.cat(att).numpy()
    return pred


def train(g, cfg, seed, verbose=False, on_epoch=None):
    """on_epoch(epoch, model): optional callback after each epoch (visualisation only; does not affect training)."""
    set_seed(seed)
    model = make_model(g, cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    n, bs, E = len(g.T["fit"]["y"]), cfg["batch_size"], cfg["epochs"]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg["lr"], total_steps=E * ((n + bs - 1) // bs), pct_start=0.05,
                                                anneal_strategy="cos", div_factor=10, final_div_factor=100)
    cand_y = g.T["fit"]["y"].to(DEVICE)
    gm, grp = g.gm.to(DEVICE), g.grp.to(DEVICE)
    gen = torch.Generator().manual_seed(seed)
    fn = lambda idx: model.encode(*g.inputs("fit", idx.cpu(), True))
    best, state, bad, curve = 1e9, None, 0, []
    for ep in range(E):
        model.train()
        t0, tot = time.time(), 0.0
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            keys = pool_keys(model, g)  # refreshed every step (the pool is small enough on a GPU)
            bd = b.to(DEVICE)
            mask = grp[None, :] == grp[bd][:, None]  # the query itself and its identical-photo group
            if cfg["p_gm"] > 0:
                drop = torch.rand(len(b), device=DEVICE) < cfg["p_gm"]
                mask |= drop[:, None] & (gm[None, :] == gm[bd][:, None])
            pred = model(g.inputs("fit", b, True), keys, fn, cand_y, mask)
            loss = torch.nn.functional.mse_loss(pred, cand_y[bd])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        v = float(np.abs(predict(model, g, g.sel) - g.T[g.sel]["y_log"]).mean())
        curve.append(dict(epoch=ep + 1, train_loss=tot / n, sel_val_mae_log=v, sec=time.time() - t0))
        if on_epoch is not None:
            on_epoch(ep + 1, model)
        if verbose:
            print(f"    ep{ep + 1:3d} loss={tot / n:.4f} sel_val={v:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if v < best - 1e-5:
            best, state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(state)
    return model, curve, best


def save_neighbours(g, p, pred, nb, att, path, top=8):
    """Top neighbours (adv_id, log price, attention weight) of every ad of partition p."""
    fit = g.d.P["fit"]
    pd.DataFrame({"adv_id": g.T[p]["ids"], "y_true": g.T[p]["y_log"], "y_pred": pred,
                  **{f"nb{j}_adv_id": fit["adv_id"].to_numpy()[nb[:, j]] for j in range(top)},
                  **{f"nb{j}_log_price": fit["log_price"].to_numpy()[nb[:, j]] for j in range(top)},
                  **{f"nb{j}_weight": att[:, j] for j in range(top)}}).to_csv(path, index=False)


def guard(m, name, split):
    if m["mape"] < 1.0 or m["r2_log"] > 0.995:
        raise SystemExit(f"STOP: possible leakage in {name} {split}: MAPE {m['mape']:.2f}% R2 {m['r2_log']:.3f}")


def write(g, split, name, pv, pt):
    write_predictions(g.T["val"]["ids"], g.T["val"]["y_log"], pv, name, split, val=True, results_dir=R)
    write_predictions(g.T["test"]["ids"], g.T["test"]["y_log"], pt, name, split, val=False, results_dir=R)
    m = compute_metrics(g.T["test"]["y_log"], pt)
    guard(m, name, split)
    return m


def main():
    global DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["by_ad", "by_model"], required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "retrieval_gnn.yaml"))
    ap.add_argument("--stage", choices=["all", "tune", "ensemble"], default="all")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    DEVICE = torch.device(a.device)
    torch.set_num_threads(4)
    cfgs = yaml.safe_load(open(a.config))
    graphs = {}

    def graph(emb):
        if emb not in graphs:
            graphs[emb] = Graph(a.split, a.smoke, emb)
        return graphs[emb]
    os.makedirs(os.path.join(R, "logs"), exist_ok=True)
    os.makedirs(os.path.join(R, "curves"), exist_ok=True)
    best_path = os.path.join(R, "logs", f"retrieval_gnn_best_{a.split}.json")
    tune_path = os.path.join(R, "logs", "retrieval_gnn_tuning.csv")
    if a.stage in ("all", "tune"):
        rows, res = [], []
        grid = cfgs["grid"][a.split][: 1 if a.smoke else None]
        for over in grid:
            cfg = dict(cfgs["base"], **{k: v for k, v in over.items() if k != "label"})
            if a.smoke:
                cfg["epochs"] = 2
            g = graph(cfg.get("emb", "clip_b32"))
            t0 = time.time()
            model, curve, best = train(g, cfg, SEED)
            rows.append(dict(split=a.split, config=over["label"], sel_set=g.sel, sel_val_mae_log=best, epochs_run=len(curve),
                             best_epoch=int(np.argmin([c["sel_val_mae_log"] for c in curve])) + 1, minutes=(time.time() - t0) / 60))
            print(f"  retrieval_gnn {a.split} {over['label']}: sel_val={best:.4f} epochs={len(curve)} "
                  f"({(time.time() - t0) / 60:.1f} min)", flush=True)
            res.append((best, model, curve, over, g))
        best, model, curve, over, g = min(res, key=lambda r: r[0])
        pd.DataFrame(curve).to_csv(os.path.join(R, "curves", f"retrieval_gnn_{a.split}.csv"), index=False)
        pv = predict(model, g, "val")
        pt, nb, att = predict(model, g, "test", attention=True)
        m = write(g, a.split, "retrieval_gnn", pv, pt)
        save_neighbours(g, "test", pt, nb, att, os.path.join(R, "logs", f"retrieval_gnn_neighbours_{a.split}.csv"))
        ps, nbs, atts = predict(model, g, g.sel, attention=True)  # selection set: calibration for uncertainty
        save_neighbours(g, g.sel, ps, nbs, atts, os.path.join(R, "logs", f"retrieval_gnn_neighbours_{a.split}_sel.csv"))
        old = pd.read_csv(tune_path) if os.path.exists(tune_path) else pd.DataFrame()
        if len(old):
            old = old[old["split"] != a.split]
        pd.concat([old, pd.DataFrame(rows)], ignore_index=True).to_csv(tune_path, index=False)
        json.dump(dict(label=over["label"], sel_val=best, cfg=over), open(best_path, "w"), indent=1)
        print(f"retrieval_gnn {a.split}: chose {over['label']} sel_val={best:.4f} | test mae_log={m['mae_log']:.4f} "
              f"mape={m['mape']:.2f}% r2={m['r2_log']:.3f}", flush=True)
    if a.stage in ("all", "ensemble"):
        over = json.load(open(best_path))["cfg"]
        cfg = dict(cfgs["base"], **{k: v for k, v in over.items() if k != "label"})
        if a.smoke:
            cfg["epochs"] = 2
        g = graph(cfg.get("emb", "clip_b32"))
        pv, pt, rows = [], [], []
        for k in range(2 if a.smoke else cfgs["ensemble_seeds"]):
            model, curve, best = train(g, cfg, SEED + k)
            pv.append(predict(model, g, "val"))
            pt.append(predict(model, g, "test"))
            rows.append(dict(split=a.split, seed=SEED + k, sel_val_mae_log=best,
                             test_mae_log=float(np.abs(pt[-1] - g.T["test"]["y_log"]).mean())))
            print(f"  seed {SEED + k}: sel_val={best:.4f}", flush=True)
        np.save(os.path.join(R, "logs", f"retrieval_gnn_members_test_{a.split}.npy"), np.stack(pt))  # for uncertainty
        np.save(os.path.join(R, "logs", f"retrieval_gnn_members_val_{a.split}.npy"), np.stack(pv))
        m = write(g, a.split, "retrieval_gnn_ensemble", np.mean(pv, 0), np.mean(pt, 0))
        pd.DataFrame(rows).to_csv(os.path.join(R, "logs", f"retrieval_gnn_ensemble_seeds_{a.split}.csv"), index=False)
        print(f"retrieval_gnn_ensemble {a.split} ({over['label']}): test mae_log={m['mae_log']:.4f} mape={m['mape']:.2f}% "
              f"r2={m['r2_log']:.3f}", flush=True)


if __name__ == "__main__":
    main()
