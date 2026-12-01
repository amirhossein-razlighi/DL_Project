"""Export what the retrieval GNN does, for the presentation figures and animations (scripts/make_presentation_assets.py).

    uv run python scripts/gnn_viz_export.py --split by_model --device cuda     # and by_ad

Re-trains the val-selected config (logs/retrieval_gnn_best_<split>.json, seed 42; the same recipe as the tuning run) and saves:
  - the learned key space of the whole graph (training pool + test cars) laid out in 2-D with t-SNE on the keys
    (the same space in which neighbours are retrieved), with the top-3 retrieval edges of every plotted test car,
  - for a set of showcase test cars picked by a fixed rule (one per price sextile among the cars with |error| <= median, plus the
    largest error): their k neighbours, attention weights and predictions,
  - the key space of a fixed subset of ads after every training epoch (PCA, Procrustes-aligned to the last epoch), to animate how
    the graph organises itself during training.
Output: results/presentation/data/gnn_viz_<split>.npz (small, plotting only). These are visualisations of one retrained member,
not a new model; the reported numbers are those of scripts/run_retrieval_gnn.py.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import yaml
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_retrieval_gnn as rg  # noqa: E402
from src.utils import SEED  # noqa: E402


@torch.no_grad()
def keys_of(model, g, p, idx, bs=8192):
    was = model.training
    model.eval()
    out = [model.key(model.encode(*g.inputs(p, idx[i:i + bs], True))).float().cpu() for i in range(0, len(idx), bs)]
    model.train(was)
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["by_ad", "by_model"], default="by_model")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_pool", type=int, default=7000)
    ap.add_argument("--n_test", type=int, default=1500)
    ap.add_argument("--n_show", type=int, default=6)
    a = ap.parse_args()
    rg.DEVICE = torch.device(a.device)
    cfgs = yaml.safe_load(open(os.path.join(ROOT, "configs", "retrieval_gnn.yaml")))
    over = json.load(open(os.path.join(ROOT, "results", "logs", f"retrieval_gnn_best_{a.split}.json")))["cfg"]
    cfg = dict(cfgs["base"], **{k: v for k, v in over.items() if k != "label"})
    g = rg.Graph(a.split, emb=cfg.get("emb", "clip_b32"))
    n_fit, n_te = len(g.T["fit"]["y"]), len(g.T["test"]["y"])
    rng = np.random.default_rng(0)
    sub_pool = np.sort(rng.choice(n_fit, 2500, replace=False))
    sub_test = np.sort(rng.choice(n_te, 600, replace=False))
    snaps = []

    def on_epoch(ep, model):
        snaps.append(np.concatenate([keys_of(model, g, "fit", torch.tensor(sub_pool)),
                                     keys_of(model, g, "test", torch.tensor(sub_test))]))
        print(f"  epoch {ep} snapshot", flush=True)

    model, curve, best = rg.train(g, cfg, SEED, on_epoch=on_epoch)
    pred, nb, att = rg.predict(model, g, "test", attention=True)
    y = g.T["test"]["y_log"]
    err = np.abs(pred - y)
    # showcase cars: fixed rule
    good = np.where(err <= np.median(err))[0]
    bins = np.quantile(y[good], np.linspace(0, 1, a.n_show + 1))
    show = []
    for b in range(a.n_show):
        m = good[(y[good] >= bins[b]) & (y[good] <= bins[b + 1])]
        med = np.median(y[m])
        show.append(int(m[np.argmin(np.abs(y[m] - med))]))
    show.append(int(np.argmax(err)))
    show = np.array(show)
    # t-SNE layout of the graph in key space
    test_pts = np.union1d(rng.choice(n_te, a.n_test, replace=False), show)
    nb_show = np.unique(np.r_[nb[show].ravel(), nb[test_pts, :3].ravel()])  # all showcase neighbours + top-3 of every plotted test car
    pool_pts = np.union1d(rng.choice(n_fit, a.n_pool, replace=False), nb_show)
    K = np.concatenate([keys_of(model, g, "fit", torch.tensor(pool_pts)), keys_of(model, g, "test", torch.tensor(test_pts))])
    print("t-SNE on", K.shape, flush=True)
    xy = TSNE(2, perplexity=40, init="pca", random_state=0).fit_transform(K)
    # per-epoch layouts: PCA per epoch, Procrustes-aligned to the last epoch
    last = PCA(2, random_state=0).fit_transform(snaps[-1])
    ep_xy = []
    for s in snaps:
        z = PCA(2, random_state=0).fit_transform(s)
        R, _ = orthogonal_procrustes(z, last)
        ep_xy.append(z @ R)
    fit_ids, te_ids = g.d.P["fit"]["adv_id"].to_numpy(), np.asarray(g.T["test"]["ids"])
    fit_y = g.d.P["fit"]["log_price"].to_numpy()
    pos_pool = {int(i): j for j, i in enumerate(pool_pts)}
    out = os.path.join(ROOT, "results", "presentation", "data")
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(
        os.path.join(out, f"gnn_viz_{a.split}.npz"),
        split=a.split, config=over.get("label", ""), k=cfg["k"],
        xy=xy.astype(np.float32), n_pool_pts=len(pool_pts),
        pts_ids=np.concatenate([fit_ids[pool_pts], te_ids[test_pts]]).astype(str),
        pts_y=np.concatenate([fit_y[pool_pts], y[test_pts]]).astype(np.float32),
        pts_is_test=np.r_[np.zeros(len(pool_pts), bool), np.ones(len(test_pts), bool)],
        test_pts_pred=pred[test_pts].astype(np.float32),
        test_nb_pt=np.array([[pos_pool[int(j)] for j in nb[t, :3]] for t in test_pts]), test_att=att[test_pts, :3].astype(np.float32),
        show_ids=te_ids[show].astype(str), show_y=y[show], show_pred=pred[show],
        show_pt=np.array([len(pool_pts) + int(np.where(test_pts == s)[0][0]) for s in show]),
        show_nb_pt=np.array([[pos_pool[int(j)] for j in nb[s]] for s in show]),
        show_nb_ids=fit_ids[nb[show]].astype(str), show_nb_y=fit_y[nb[show]], show_att=att[show].astype(np.float32),
        ep_xy=np.stack(ep_xy).astype(np.float32),
        ep_y=np.concatenate([fit_y[sub_pool], y[sub_test]]).astype(np.float32),
        ep_is_test=np.r_[np.zeros(len(sub_pool), bool), np.ones(len(sub_test), bool)],
        curve_sel=np.array([c["sel_val_mae_log"] for c in curve]), curve_loss=np.array([c["train_loss"] for c in curve]),
        test_mae_log=float(err.mean()))
    print(f"{a.split}: test mae_log of this retrained member {err.mean():.4f}; wrote results/presentation/data/gnn_viz_{a.split}.npz")


if __name__ == "__main__":
    main()
