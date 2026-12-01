"""Latent-space map: raw frozen CLIP photo embedding vs the representation the deep fusion model learns.

    uv run python scripts/latent_map.py [--split by_model] [--device cuda]

Trains one member of the headline deep_ensemble config (seed 42, configs/deep_fusion.yaml 'ensemble' entry), takes the
hidden layer before the output (the 512-d input of the last Linear), and runs t-SNE (sklearn, seed 42) on test ads + a
random sample of training ads, side by side with t-SNE of the ad-mean CLIP B/32 embedding of the same ads. Colour = log
price; on by_model, test ads (unseen car models) are drawn with black edges. Also reports a kNN (k=10) price-smoothness
score of each 2-D map: the MAE log of predicting an ad's log price from its 10 nearest neighbours in the map (lower =
price varies more smoothly across the map).
Output: results/figures/extras_latent_map_<split>.png, results/tables/latent_map_<split>.csv
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_deep_fusion as rdf  # noqa: E402
from src.utils import SEED  # noqa: E402


@torch.no_grad()
def hidden(model, data, p, use_img, use_id):
    """Ad-level hidden features (mean over the ad's images) = input of the final Linear of the MLP."""
    model.eval()
    R = data.rows(p, use_img)
    feats = []
    last = model.mlp[-1]
    store = []
    h = last.register_forward_hook(lambda m, i, o: store.append(i[0].detach().cpu()))
    for i in range(0, len(R["y"]), 4096):
        model(*rdf.batch_args(R, torch.arange(i, min(i + 4096, len(R["y"]))), use_img, use_id))
    h.remove()
    f = torch.cat(store).numpy()
    n = len(data.A[p]["y"])
    out = np.zeros((n, f.shape[1]), np.float32)
    np.add.at(out, R["ad_row"], f)
    return out / np.maximum(np.bincount(R["ad_row"], minlength=n), 1)[:, None]


def ad_clip(data, p):
    rows = data.I[p]
    n = len(data.A[p]["y"])
    e = np.zeros((n, data.emb.shape[1]), np.float32)
    np.add.at(e, rows["ad_row"].to_numpy(), data.emb[rows["row"].to_numpy()])
    return e / np.maximum(np.bincount(rows["ad_row"].to_numpy(), minlength=n), 1)[:, None]


def smooth(xy, y, k=10):
    nn_ = NearestNeighbors(n_neighbors=k + 1).fit(xy)
    _, idx = nn_.kneighbors(xy)
    return float(np.abs(y[idx[:, 1:]].mean(1) - y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="by_model")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--n_train", type=int, default=6000)
    a = ap.parse_args()
    rdf.DEVICE = torch.device(a.device)
    cfgs = yaml.safe_load(open(os.path.join(ROOT, "configs", "deep_fusion.yaml")))
    mname, label = cfgs["ensemble"][a.split].split(":")
    use_img, use_id = rdf.MODELS[mname]
    cfg = dict(cfgs["base"], **next(o for o in cfgs["experiments"][mname] if o.get("label") == label))
    data = rdf.Data(a.split)
    model, _, _ = rdf.train_one(data, cfg, use_img, use_id, SEED, verbose=False)
    rng = np.random.default_rng(SEED)
    tr = rng.choice(len(data.A["fit"]["y"]), min(a.n_train, len(data.A["fit"]["y"])), replace=False)
    H = np.concatenate([hidden(model, data, "fit", use_img, use_id)[tr], hidden(model, data, "test", use_img, use_id)])
    C = np.concatenate([ad_clip(data, "fit")[tr], ad_clip(data, "test")])
    y = np.concatenate([data.A["fit"]["y"][tr], data.A["test"]["y"]])
    is_test = np.r_[np.zeros(len(tr), bool), np.ones(len(data.A["test"]["y"]), bool)]
    maps, rows = {}, []
    for name, X in [("frozen CLIP B/32 photo embedding", C), ("learned deep-fusion representation", H)]:
        Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
        xy = TSNE(2, perplexity=40, init="pca", random_state=SEED).fit_transform(Xs)
        maps[name] = xy
        rows.append(dict(split=a.split, space=name, knn10_mae_log_all=smooth(xy, y), knn10_mae_log_test=smooth(xy[is_test], y[is_test])))
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "tables", f"latent_map_{a.split}.csv"), index=False)
    fig, ax = plt.subplots(1, 2, figsize=(13, 6))
    vmin, vmax = np.percentile(y, [2, 98])
    for a_, (name, xy), r in zip(ax, maps.items(), rows):
        a_.scatter(xy[~is_test, 0], xy[~is_test, 1], c=y[~is_test], s=3, cmap="viridis", vmin=vmin, vmax=vmax, alpha=0.6, lw=0)
        sc = a_.scatter(xy[is_test, 0], xy[is_test, 1], c=y[is_test], s=7, cmap="viridis", vmin=vmin, vmax=vmax,
                        edgecolors="k" if a.split == "by_model" else "none", linewidths=0.15)
        a_.set(title=f"{name}\nkNN-10 price error in the map: {r['knn10_mae_log_test']:.3f} (test ads)", xticks=[], yticks=[])
    cb = fig.colorbar(sc, ax=ax, shrink=0.7)
    ticks = np.log([2000, 5000, 10000, 20000, 50000])
    cb.set_ticks(ticks, labels=["£2k", "£5k", "£10k", "£20k", "£50k"])
    who = "test ads = UNSEEN car models (black edge)" if a.split == "by_model" else "test ads"
    fig.suptitle(f"t-SNE of {len(tr)} training ads + {is_test.sum()} {who}; colour = price", fontsize=11, y=1.04)
    fig.savefig(os.path.join(ROOT, "results", "figures", f"extras_latent_map_{a.split}.png"), dpi=150, bbox_inches="tight")
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
