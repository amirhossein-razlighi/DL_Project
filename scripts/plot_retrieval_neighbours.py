"""'Comparable cars' figure for the retrieval GNN: a test car (by default from an UNSEEN car model, split by_model), the
training cars it attended to most, their prices and attention weights.

    uv run python scripts/plot_retrieval_neighbours.py [--split by_model] [--n 4] [--top 5]

Examples are chosen by a fixed rule, not by hand: test ads with |error| below the median error, one per price quartile
(the ad closest to the quartile's median price), plus the ad with the largest error (a failure case). Reads
results/logs/retrieval_gnn_neighbours_<split>.csv written by scripts/run_retrieval_gnn.py.
Output: results/figures/extras_retrieval_neighbours_<split>.png
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from plate_blur import blur_plates  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="by_model")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    nb = pd.read_csv(os.path.join(ROOT, "results", "logs", f"retrieval_gnn_neighbours_{a.split}.csv"), dtype={"adv_id": str})
    ads = pd.read_parquet(os.path.join(ROOT, "data", "ads_clean.parquet")).set_index("adv_id")
    im = pd.read_parquet(os.path.join(ROOT, "data", "images.parquet")).sort_values(["adv_id", "image_idx"])
    first = im.groupby("adv_id")["image_path"].first()
    nb["err"] = (nb["y_pred"] - nb["y_true"]).abs()
    good = nb[nb["err"] <= nb["err"].median()].copy()
    good["q"] = pd.qcut(good["y_true"], a.n, labels=False)
    picks = []
    for q, g in good.groupby("q"):
        picks.append(g.iloc[(g["y_true"] - g["y_true"].median()).abs().argsort().iloc[0]])
    picks.append(nb.loc[nb["err"].idxmax()])
    rows = len(picks)
    fig, axes = plt.subplots(rows, a.top + 1, figsize=(2.6 * (a.top + 1), 2.55 * rows))

    def show(ax, adv, title, color="black"):
        ax.imshow(blur_plates(np.asarray(Image.open(os.path.join(ROOT, first[adv])).convert("RGB"))))  # display only
        ax.set_title(title, fontsize=7.5, color=color)
        ax.axis("off")

    for r, p in enumerate(picks):
        q = ads.loc[p["adv_id"]]
        tag = "failure case (largest error)" if r == rows - 1 else "test car"
        show(axes[r, 0], p["adv_id"], f"{tag}: {q['maker']} {q['genmodel']} ({int(q['reg_year'])})\n"
                                      f"true £{np.exp(p['y_true']):,.0f}  pred £{np.exp(p['y_pred']):,.0f}",
             "#C44E52" if r == rows - 1 else "black")
        for j in range(a.top):
            nid = str(p[f"nb{j}_adv_id"])
            n = ads.loc[nid]
            show(axes[r, j + 1], nid, f"{n['maker']} {n['genmodel']} ({int(n['reg_year'])})\n"
                                      f"£{np.exp(p[f'nb{j}_log_price']):,.0f}   attention {p[f'nb{j}_weight']:.2f}")
    unseen = " (its car model never appears in training)" if a.split == "by_model" else ""
    fig.suptitle(f"Retrieval GNN: each test car{unseen} attends over comparable TRAINING cars and their prices", fontsize=11)
    fig.tight_layout()
    out = os.path.join(ROOT, "results", "figures", f"extras_retrieval_neighbours_{a.split}.png")
    fig.savefig(out, dpi=140)
    print(out)


if __name__ == "__main__":
    main()
