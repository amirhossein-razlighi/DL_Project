"""Does the retrieval GNN actually use its neighbours? Test-time interventions on the val-selected model (no re-tuning).

    uv run python scripts/retrieval_gnn_ablation.py --split by_ad|by_model [--device cuda]

Re-trains the val-selected config of scripts/run_retrieval_gnn.py (logs/retrieval_gnn_best_<split>.json, seed 42), then
predicts the test set with the trained weights fixed and the retrieval step altered:
  as trained               the real neighbours and their real prices,
  neighbour prices shuffled  the same neighbours, but the candidate prices permuted at random across the pool,
  neighbour prices removed   every candidate price set to the training mean,
  random neighbours        k candidates drawn at random per query instead of the nearest ones (all others masked),
  k = 1 ... 128            number of retrieved neighbours changed at test time (trained with the selected k).
These are diagnostics of the trained model, not new models. Output: results/tables/retrieval_gnn_ablation_<split>.csv
(figure: scripts/make_extras_figures.py -> results/figures/extras_retrieval_ablation.png).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_retrieval_gnn as rg  # noqa: E402
from src.evaluate import compute_metrics  # noqa: E402
from src.utils import SEED  # noqa: E402


@torch.no_grad()
def predict_with(model, g, p, cand_y, random_nb=False, bs=2048):
    model.eval()
    keys = rg.pool_keys(model, g)
    fn = lambda idx: model.encode(*g.inputs("fit", idx.cpu(), True))
    n, gen = len(g.T[p]["y"]), torch.Generator(device=keys.device).manual_seed(1)
    out = []
    for i in range(0, n, bs):
        idx = torch.arange(i, min(i + bs, n))
        mask = None
        if random_nb:  # keep k random candidates per query, mask out all others
            r = torch.rand(len(idx), len(cand_y), generator=gen, device=keys.device)
            keep = r.topk(model.k, dim=1).indices
            mask = torch.ones_like(r, dtype=torch.bool).scatter_(1, keep, False)
        out.append(model(g.inputs(p, idx, True), keys, fn, cand_y, mask).cpu())
    return torch.cat(out).numpy() * g.d.y_sd + g.d.y_mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["by_ad", "by_model"], required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    rg.DEVICE = torch.device(a.device)
    cfgs = yaml.safe_load(open(os.path.join(ROOT, "configs", "retrieval_gnn.yaml")))
    over = json.load(open(os.path.join(ROOT, "results", "logs", f"retrieval_gnn_best_{a.split}.json")))["cfg"]
    cfg = dict(cfgs["base"], **{k: v for k, v in over.items() if k != "label"})
    g = rg.Graph(a.split, emb=cfg.get("emb", "clip_b32"))
    model, _, best = rg.train(g, cfg, SEED)
    y = g.T["test"]["y_log"]
    cand_y = g.T["fit"]["y"].to(rg.DEVICE)
    gen = torch.Generator(device="cpu").manual_seed(0)
    rows = []

    def add(name, group, pred, k=cfg["k"]):
        m = compute_metrics(y, pred)
        rows.append(dict(split=a.split, intervention=name, group=group, k=k, mae_log=m["mae_log"], mape=m["mape"]))
        print(f"  {a.split} {name:28s} k={k:3d}: mae_log={m['mae_log']:.4f} mape={m['mape']:.2f}%", flush=True)

    add("as trained", "labels", predict_with(model, g, "test", cand_y))
    perm = torch.randperm(len(cand_y), generator=gen).to(rg.DEVICE)
    add("neighbour prices shuffled", "labels", predict_with(model, g, "test", cand_y[perm]))
    add("neighbour prices removed", "labels", predict_with(model, g, "test", torch.zeros_like(cand_y)))
    add("random neighbours", "labels", predict_with(model, g, "test", cand_y, random_nb=True))
    k0 = model.k
    for k in (1, 2, 4, 8, 16, 32, 64, 128):
        model.k = k
        add("k at test time", "k", predict_with(model, g, "test", cand_y), k=k)
    model.k = k0
    out = os.path.join(ROOT, "results", "tables", f"retrieval_gnn_ablation_{a.split}.csv")
    pd.DataFrame(rows).assign(config=over.get("label", ""), sel_val_mae_log=best).to_csv(out, index=False)
    print("wrote", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
