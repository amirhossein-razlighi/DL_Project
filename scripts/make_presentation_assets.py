"""Presentation assets: figures, sample outputs, GIFs and videos (CPU, no model is run; reads saved outputs only).

    uv run python scripts/make_presentation_assets.py [--only arch,map,ego,retrieval,training,cards,overview,swap] [--split by_model]

Inputs: results/presentation/data/gnn_viz_<split>.npz (scripts/gnn_viz_export.py), the prediction files results/<model>_<split>.csv,
results/vlm/photo_specs_<split>.csv, the photos under data/raw/. Writes results/presentation/{figures,video}/ (see the README there).
Every sample car is picked by a fixed rule (price-stratified, seed 0, or the rule of gnn_viz_export.py), never by hand.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.animation import FFMpegWriter, PillowWriter  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from plate_blur import blur_plates  # noqa: E402
from src.evaluate import compute_metrics  # noqa: E402

P = os.path.join(ROOT, "results", "presentation")
FIG, VID = os.path.join(P, "figures"), os.path.join(P, "video")
NORM = Normalize(np.log(1500), np.log(60000))
CMAP = plt.get_cmap("viridis")
GREEN, RED, BLUE, PURPLE, GREY = "#2E7D32", "#C62828", "#1565C0", "#6A1B9A", "#9E9E9E"
MP4_ARGS = ["-pix_fmt", "yuv420p", "-crf", "27", "-preset", "slow"]  # H.264, quality-based (small files)
SPLIT_TXT = {"by_ad": "seen car models (by_ad)", "by_model": "UNSEEN car models (by_model)"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})

ADS = pd.read_parquet(os.path.join(ROOT, "data", "ads_clean.parquet")).set_index("adv_id")
_im = pd.read_parquet(os.path.join(ROOT, "data", "images.parquet")).sort_values(["adv_id", "image_idx"])
FIRST = _im.groupby("adv_id")["image_path"].first()
_thumbs = {}


def thumb(adv, size=220):
    key = (adv, size)
    if key not in _thumbs:
        im = Image.open(os.path.join(ROOT, FIRST[adv])).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
        w0 = im.width
        if w0 > 600:  # detect on a moderate resolution, then thumbnail
            im = im.resize((600, round(im.height * 600 / w0)))
        im = Image.fromarray(blur_plates(np.asarray(im)))
        im.thumbnail((size, size))
        _thumbs[key] = np.asarray(im)
    return _thumbs[key]


def gbp(logp):
    v = float(np.exp(logp))
    return f"£{v / 1000:.1f}k" if v >= 10000 else f"£{v:,.0f}"


def name(adv, year=True):
    a = ADS.loc[adv]
    return f"{a['maker']} {a['genmodel']}" + (f" ({int(a['reg_year'])})" if year else "")


def specs(adv):
    a = ADS.loc[adv]
    bits = [f"{int(a['runned_miles']):,} miles" if pd.notna(a["runned_miles"]) else None,
            f"{a['engin_size']:.1f} L" if pd.notna(a["engin_size"]) else None,
            a["fuel_type"] if pd.notna(a["fuel_type"]) else None, a["gearbox"] if pd.notna(a["gearbox"]) else None,
            a["bodytype"] if pd.notna(a["bodytype"]) else None]
    return " · ".join(b for b in bits if b)


def load_viz(split):
    z = np.load(os.path.join(P, "data", f"gnn_viz_{split}.npz"), allow_pickle=False)
    return {k: z[k] for k in z.files}


def preds(model, split):
    f = os.path.join(ROOT, "results", f"{model}_{split}.csv")
    return pd.read_csv(f, dtype={"adv_id": str}).set_index("adv_id") if os.path.exists(f) else None


def box(ax, x, y, w, h, text, fc, ec="#424242", fs=10, weight="normal", ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=fc, ec=ec, lw=1.2))
    tx = x + w / 2 if ha == "center" else x + 0.15
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, weight=weight, linespacing=1.4)


def arrow(ax, p, q, color="#424242", rad=0.0, lw=1.6, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, color=color, lw=lw, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def img_at(ax, arr, xy, zoom, frame=None):
    ab = AnnotationBbox(OffsetImage(arr, zoom=zoom), xy, frameon=frame is not None, pad=0.1,
                        bboxprops=dict(ec=frame or "white", lw=2))
    ax.add_artist(ab)
    return ab


# ----------------------------------------------------------------------------------------------------------------- figures
def architecture(split):
    v = load_viz(split)
    i = 3 if len(v["show_ids"]) > 3 else 0
    q = str(v["show_ids"][i])
    fig = plt.figure(figsize=(16, 7.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 16), ylim=(0, 7.2))
    ax.axis("off")
    ax.text(8, 6.85, "Retrieval-augmented graph attention: price a car by attending over comparable training cars",
            ha="center", fontsize=14, weight="bold")
    # inputs
    qi = thumb(q, 300)
    hw = 0.8 * qi.shape[1] / qi.shape[0]  # keep the aspect ratio (1 axis unit = 1 inch both ways)
    ax.imshow(qi, extent=(1.45 - hw, 1.45 + hw, 4.5, 6.1), zorder=2)
    ax.text(1.45, 4.5, f"query: {name(q)}\n(car model never seen in training)" if split == "by_model" else f"query: {name(q)}",
            ha="center", va="top", fontsize=8.5)
    box(ax, 0.2, 2.55, 2.5, 1.3, "specs\n" + specs(q).replace(" · ", "\n", 2), "#ECEFF1", fs=8)
    box(ax, 0.2, 1.3, 2.5, 0.95, "maker / model tokens\n(identity dropout → UNKNOWN)", "#ECEFF1", fs=8)
    # encoder
    box(ax, 3.3, 0.45, 2.5, 5.65, "", "#E8F5E9")
    ax.text(4.55, 5.75, "deep-fusion encoder", ha="center", fontsize=11, weight="bold")
    for j, t in enumerate(["frozen CLIP photo\nembedding", "PLR periodic\nnumeric embeddings", "categorical\nembeddings",
                           "identity tokens", "MLP  →  h"]):
        box(ax, 3.55, 4.6 - j * 0.95, 2.0, 0.75, t, "white", fs=8.5)
    for p_, q_ in [((2.75, 4.98), (3.5, 4.98)), ((2.75, 3.45), (3.5, 4.0)), ((2.75, 2.95), (3.5, 3.05)),
                   ((2.75, 1.85), (3.5, 2.1))]:
        arrow(ax, p_, q_)
    # node state and key
    box(ax, 6.3, 2.95, 1.1, 0.8, "$h_q$", "#C8E6C9", fs=13)
    arrow(ax, (5.8, 3.35), (6.3, 3.35))
    box(ax, 6.0, 4.6, 1.75, 0.85, "key\n$k_q = W_k h_q$", "#BBDEFB", fs=9)
    arrow(ax, (6.85, 3.75), (6.85, 4.6))
    # retrieval inset
    ins = fig.add_axes([8.15 / 16, 3.55 / 7.2, 3.3 / 16, 2.55 / 7.2])
    pool = ~v["pts_is_test"]
    ins.scatter(*v["xy"][pool].T, c=v["pts_y"][pool], cmap=CMAP, norm=NORM, s=1.2, lw=0, alpha=0.6)
    qxy = v["xy"][v["show_pt"][i]]
    nxy = v["xy"][v["show_nb_pt"][i]]
    att = v["show_att"][i]
    for (x, y), w in zip(nxy, att):
        ins.plot([qxy[0], x], [qxy[1], y], color="k", lw=0.4 + 25 * w, alpha=0.7)
    ins.scatter(*nxy.T, s=14, c=v["show_nb_y"][i], cmap=CMAP, norm=NORM, edgecolors="k", lw=0.4, zorder=3)
    ins.scatter(*qxy, marker="*", s=220, c=RED, edgecolors="k", zorder=4)
    pad = max(np.ptp(nxy[:, 0]), np.ptp(nxy[:, 1])) * 0.45 + 1
    ins.set(xlim=(qxy[0] - pad * 2.2, qxy[0] + pad * 2.2), ylim=(qxy[1] - pad * 1.8, qxy[1] + pad * 1.8), xticks=[], yticks=[])
    for s_ in ins.spines.values():
        s_.set_visible(True)
        s_.set_color("#1565C0")
    ins.set_title(f"kNN in the learned key space: the {int(v['k'])} nearest TRAINING cars", fontsize=8.5)
    arrow(ax, (7.75, 5.0), (8.1, 5.0), color=BLUE)
    # neighbours
    ax.text(10.0, 3.3, "retrieved neighbours  $j \\in N(q)$  with their PRICES", ha="center", fontsize=9.5, color=BLUE)
    for j in range(4):
        adv = str(v["show_nb_ids"][i][j])
        cx = 8.6 + j * 1.05
        ni = thumb(adv, 160)
        nw = 0.46 * ni.shape[1] / ni.shape[0]
        ax.imshow(ni, extent=(cx - nw, cx + nw, 1.8, 2.72), zorder=2)
        ax.text(cx, 1.74, f"{name(adv, False)}\n{gbp(v['show_nb_y'][i][j])}  a={att[j]:.2f}", ha="center", va="top", fontsize=6.8)
    arrow(ax, (10.0, 3.55), (10.0, 3.3), color=BLUE)
    box(ax, 8.1, 0.15, 4.0, 1.05, "message  $m_j = W_v h_j + E_y(\\mathrm{price}_j) + T(k_q - k_j)$\n"
                                  "attention  $a_j = \\mathrm{softmax}_j(-\\Vert k_q - k_j \\Vert^2)$", "#E3F2FD", fs=9)
    # aggregation and output
    box(ax, 12.6, 2.2, 1.55, 1.1, "$h_q + \\sum_j a_j m_j$", "#C8E6C9", fs=11)
    arrow(ax, (12.1, 0.7), (13.1, 2.2), rad=0.2)
    arrow(ax, (7.4, 3.0), (12.6, 2.88), ls="--", color=GREEN)
    ax.text(7.5, 3.06, "skip: own encoding $h_q$", fontsize=8, color=GREEN)
    box(ax, 12.75, 4.1, 1.25, 0.8, "MLP", "#E8F5E9", fs=11)
    arrow(ax, (13.38, 3.3), (13.38, 4.1))
    arrow(ax, (14.0, 4.5), (14.45, 4.5))
    ax.text(15.25, 4.85, "predicted price", ha="center", fontsize=9)
    ax.text(15.25, 4.45, gbp(v["show_pred"][i]), ha="center", fontsize=17, weight="bold", color=GREEN)
    ax.text(15.25, 3.95, f"true {gbp(v['show_y'][i])}", ha="center", fontsize=10)
    ax.text(8, 6.5, "the graph is built on the fly: nodes = cars, edges = learned nearest neighbours; "
            "message passing reads the neighbours' prices and how they differ from the query",
            ha="center", fontsize=9.5, color="#424242")
    cb = fig.add_axes([14.6 / 16, 1.0 / 7.2, 1.0 / 16, 0.15 / 7.2])
    plt.colorbar(plt.cm.ScalarMappable(NORM, CMAP), cax=cb, orientation="horizontal")
    cb.set_xticks(np.log([2000, 10000, 50000]), ["£2k", "£10k", "£50k"], fontsize=7)
    cb.set_title("node colour = price", fontsize=7)
    fig.savefig(os.path.join(FIG, f"gnn_architecture_{split}.png"), dpi=170)
    plt.close(fig)


def graph_map(split):
    v = load_viz(split)
    xy, isT = v["xy"], v["pts_is_test"]
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.scatter(*xy[~isT].T, c=v["pts_y"][~isT], cmap=CMAP, norm=NORM, s=2.5, lw=0, alpha=0.55)
    T = np.where(isT)[0]
    segs, al = [], []
    for t, row, w in zip(T, v["test_nb_pt"], v["test_att"]):
        for j, wt in zip(row, w):
            segs.append([xy[t], xy[j]])
            al.append(wt)
    al = np.array(al)
    lc = LineCollection(segs, colors=[(0.1, 0.1, 0.1, min(0.6, 0.15 + 4 * a)) for a in al], linewidths=0.5)
    ax.add_collection(lc)
    ax.scatter(*xy[T].T, c=v["pts_y"][T], cmap=CMAP, norm=NORM, s=9, edgecolors="k", lw=0.3, zorder=3)
    for i, (sid, pt) in enumerate(zip(v["show_ids"], v["show_pt"])):
        ax.scatter(*xy[pt], marker="*", s=260, c=RED, edgecolors="k", zorder=5)
        ax.annotate(f"{name(str(sid))}\ntrue {gbp(v['show_y'][i])}, pred {gbp(v['show_pred'][i])}", xy[pt],
                    xytext=(12, 10 if i % 2 == 0 else -34), textcoords="offset points", fontsize=8,
                    bbox=dict(boxstyle="round", fc="white", ec=RED, alpha=0.9), zorder=6)
    sm = plt.cm.ScalarMappable(NORM, CMAP)
    cb = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.01)
    cb.set_ticks(np.log([2000, 5000, 10000, 20000, 50000]), labels=["£2k", "£5k", "£10k", "£20k", "£50k"])
    cb.set_label("price")
    ax.set(xticks=[], yticks=[])
    n_pool = int((~isT).sum())
    ax.set_title(f"The car graph the GNN builds, {SPLIT_TXT[split]}: t-SNE of the learned keys\n"
                 f"{n_pool:,} training cars (dots) and {len(T):,} test cars (outlined), each test car linked to its 3 "
                 "most-attended training neighbours", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"gnn_graph_map_{split}.png"), dpi=160)
    plt.close(fig)


def ego_panel(ax, v, i, n=8, failure=False):
    q = str(v["show_ids"][i])
    ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    pos = np.c_[np.cos(ang) * 1.5, np.sin(ang) * 1.32]
    att = v["show_att"][i][:n]
    for (x, y), w, ny in zip(pos, att, v["show_nb_y"][i][:n]):
        ax.plot([0, x], [0, y], color=CMAP(NORM(ny)), lw=1 + 45 * w, alpha=0.85, solid_capstyle="round", zorder=1)
    for j, ((x, y), w) in enumerate(zip(pos, att)):
        adv = str(v["show_nb_ids"][i][j])
        img_at(ax, thumb(adv, 120), (x, y), 0.36, frame=CMAP(NORM(v["show_nb_y"][i][j])))
        ax.text(x, y - 0.27, f"{name(adv)}\n{gbp(v['show_nb_y'][i][j])} · a={w:.2f}", ha="center", va="top", fontsize=5.8)
    img_at(ax, thumb(q, 160), (0, 0), 0.5, frame=RED)
    col = RED if failure else "black"
    ax.text(0, 2.12, f"{'FAILURE CASE: ' if failure else ''}{name(q)}", ha="center", fontsize=8.5, weight="bold", color=col)
    ax.text(0, 1.93, f"true {gbp(v['show_y'][i])}   predicted {gbp(v['show_pred'][i])}", ha="center", fontsize=8, color=col)
    ax.set(xlim=(-1.95, 1.95), ylim=(-1.85, 2.25), aspect="equal")
    ax.axis("off")


def ego(split):
    v = load_viz(split)
    n = len(v["show_ids"])
    fig, axes = plt.subplots(2, 4, figsize=(20, 10.5))
    for i, ax in enumerate(axes.ravel()):
        if i < n:
            ego_panel(ax, v, i, failure=(i == n - 1))
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, "each panel: a test car (centre) and its 8 most-attended\ntraining neighbours; edge width = attention,"
                              "\nedge and frame colour = neighbour price\n\ncars picked by a fixed rule: one per price sextile\n"
                              "(among cars with |error| <= median) + the largest error", ha="center", va="center",
                    fontsize=10, transform=ax.transAxes)
    fig.suptitle(f"Retrieval GNN ego-graphs: what the model looked at, {SPLIT_TXT[split]}", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, f"gnn_ego_graphs_{split}.png"), dpi=140)
    plt.close(fig)
    for i in range(n):  # one slide-sized panel per car
        fig, ax = plt.subplots(figsize=(7, 7))
        ego_panel(ax, v, i, failure=(i == n - 1))
        fig.savefig(os.path.join(FIG, "ego", f"gnn_ego_{split}_{i}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)


def overview():
    t = pd.read_csv(os.path.join(ROOT, "results", "tables", "main_table.csv")).set_index("model")
    rows = []
    for split in ("by_ad", "by_model"):
        g = preds("retrieval_gnn_ensemble", split)
        rows.append((split, compute_metrics(g["y_true"].values, g["y_pred"].values)["mape"]))
    gnn = dict(rows)
    sel = [("xgboost_tabular", "XGBoost (specs only)", RED), ("xgboost_tabular_clip_pca", "XGBoost + CLIP photo PCA", RED),
           ("clip_b32_probe_mlp", "frozen CLIP probe (photo only)", GREY), ("clip_l14_finetune", "fine-tuned CLIP L/14 (photo only)", GREY),
           ("late_fusion_l14", "end-to-end fusion, CLIP L/14", GREEN), ("deep_ensemble", "deep_ensemble (main model)", GREEN),
           ("deep_ensemble_l14", "deep_ensemble, CLIP L/14", GREEN), ("retrieval_gnn_ensemble", "retrieval GNN (extra)", BLUE)]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
    for ax, split in zip(axes, ("by_ad", "by_model")):
        vals = [gnn[split] if m == "retrieval_gnn_ensemble" else t.loc[m, f"{split}/mape"] for m, _, _ in sel]
        y = np.arange(len(sel))[::-1]
        ax.barh(y, vals, color=[c for _, _, c in sel], alpha=0.9)
        for yy, val in zip(y, vals):
            ax.text(val + 0.3, yy, f"{val:.2f}%", va="center", fontsize=9)
        ax.set_yticks(y, [lab for _, lab, _ in sel])
        ax.set(xlabel="test MAPE (%), lower is better", title=SPLIT_TXT[split], xlim=(0, max(vals) * 1.15))
        ax.axvline(t.loc["xgboost_tabular", f"{split}/mape"], color=RED, ls=":", lw=1)
    fig.suptitle("Results at a glance: gradient-boosted trees vs photo-only vs deep fusion vs retrieval GNN", fontsize=13, weight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "results_overview.png"), dpi=170)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------- videos
class Retrieval:
    """One test car: map zoom -> edges to neighbours -> price readout. draw(t) for t in [0, N)."""
    N = 150

    def __init__(self, fig, v, i, split):
        self.v, self.i, self.split = v, i, split
        fig.clf()
        self.fig = fig
        xy, isT = v["xy"], v["pts_is_test"]
        self.m = fig.add_axes([0.02, 0.05, 0.5, 0.82])
        self.m.scatter(*xy[~isT].T, c=v["pts_y"][~isT], cmap=CMAP, norm=NORM, s=2, lw=0, alpha=0.5)
        self.m.set(xticks=[], yticks=[])
        for s_ in self.m.spines.values():
            s_.set_visible(True)
            s_.set_color("#BDBDBD")
        self.full = (*self.m.get_xlim(), *self.m.get_ylim())
        self.q = xy[v["show_pt"][i]]
        self.nxy = xy[v["show_nb_pt"][i]]
        r = np.abs(self.nxy - self.q).max() * 1.35 + 1.0
        self.zoom = (self.q[0] - r * 1.25, self.q[0] + r * 1.25, self.q[1] - r, self.q[1] + r)
        q = str(v["show_ids"][i])
        failure = i == len(v["show_ids"]) - 1
        title = "the largest error in the test set" if failure else "a test car" + (" of a model never seen in training"
                                                                                     if split == "by_model" else "")
        fig.text(0.02, 0.94, f"Retrieval GNN: pricing {title}", fontsize=15, weight="bold",
                 color=RED if failure else "black")
        fig.text(0.02, 0.895, "map = learned key space (t-SNE); dots = training cars coloured by price", fontsize=9.5, color="#616161")
        self.pa = fig.add_axes([0.55, 0.52, 0.2, 0.36])
        self.pa.imshow(thumb(q, 320))
        self.pa.axis("off")
        self.ta = fig.add_axes([0.76, 0.52, 0.23, 0.36])
        self.ta.axis("off")
        self.ta.text(0, 0.95, name(q), fontsize=13, weight="bold", va="top", wrap=True)
        self.ta.text(0, 0.72, specs(q).replace(" · ", "\n"), fontsize=10, va="top", linespacing=1.5)
        self.nb_ax = [fig.add_axes([0.55 + j * 0.088, 0.25, 0.08, 0.17]) for j in range(5)]
        for a in self.nb_ax:
            a.axis("off")
        self.bar = fig.add_axes([0.56, 0.07, 0.41, 0.1])
        self.bar.axis("off")
        self.dyn = []

    def clear(self):
        for d in self.dyn:
            d.remove()
        self.dyn = []

    def draw(self, t):
        v, i = self.v, self.i
        self.clear()
        # zoom
        u = np.clip((t - 15) / 35, 0, 1)
        u = u * u * (3 - 2 * u)
        lim = [a + (b - a) * u for a, b in zip(self.full, self.zoom)]
        self.m.set_xlim(lim[0], lim[1])
        self.m.set_ylim(lim[2], lim[3])
        k = len(self.nxy)
        att = v["show_att"][i]
        n_edges = int(np.ceil(k * np.clip((t - 55) / 40, 0, 1)))
        for j in range(n_edges):
            self.dyn += self.m.plot([self.q[0], self.nxy[j, 0]], [self.q[1], self.nxy[j, 1]], color="k",
                                    lw=0.5 + 30 * att[j], alpha=0.75, zorder=3)
        if n_edges:
            self.dyn.append(self.m.scatter(*self.nxy[:n_edges].T, c=v["show_nb_y"][i][:n_edges], cmap=CMAP, norm=NORM, s=40,
                                           edgecolors="k", lw=0.6, zorder=4))
        pulse = 1 + 0.35 * np.sin(t / 3.0) if t < 55 else 1
        self.dyn.append(self.m.scatter(*self.q, marker="*", s=420 * pulse, c=RED, edgecolors="k", zorder=6))
        if t < 55:
            self.dyn.append(self.m.text(self.q[0], self.q[1], "   query", fontsize=10, color=RED, weight="bold", zorder=7,
                                        va="center"))
        else:
            self.dyn.append(self.m.text(0.02, 0.03, f"{n_edges}/{k} neighbours retrieved (training cars only); "
                                                    "edge width = attention", transform=self.m.transAxes, fontsize=9,
                                        bbox=dict(fc="white", ec="none", alpha=0.85)))
        # neighbour thumbnails
        for j, a in enumerate(self.nb_ax):
            a.clear()
            a.axis("off")
            if n_edges > j:
                adv = str(v["show_nb_ids"][i][j])
                a.imshow(thumb(adv, 160))
                a.set_title(f"{name(adv, False)}\n{gbp(v['show_nb_y'][i][j])}  a={att[j]:.2f}", fontsize=7)
        if n_edges:
            self.dyn.append(self.fig.text(0.55, 0.475, "most-attended neighbours", fontsize=10, color=BLUE, weight="bold"))
        # price readout
        self.bar.clear()
        self.bar.axis("off")
        if t >= 95:
            ys = v["show_nb_y"][i]
            lo = min(ys.min(), v["show_y"][i], v["show_pred"][i]) - 0.15
            hi = max(ys.max(), v["show_y"][i], v["show_pred"][i]) + 0.15
            self.bar.set_xlim(lo, hi)
            self.bar.set_ylim(-1, 1.6)
            self.bar.axhline(0, color="#BDBDBD", lw=1)
            self.bar.scatter(ys, np.zeros_like(ys), s=20 + 2500 * att, c=ys, cmap=CMAP, norm=NORM, alpha=0.7, edgecolors="k", lw=0.3)
            wm = float((att * ys).sum() / att.sum())
            self.bar.text(lo, 1.35, "neighbour prices (size = attention)", fontsize=8.5, color="#616161")
            for x_ in np.linspace(lo, hi, 5):
                self.bar.text(x_, -0.85, gbp(x_), ha="center", fontsize=7.5, color="#757575")
            if t >= 105:
                self.bar.plot([wm, wm], [-0.5, 0.5], color=BLUE, lw=2)
                self.bar.text(wm, 0.62, f"weighted {gbp(wm)}", ha="center", fontsize=8, color=BLUE)
            if t >= 115:
                p, y = v["show_pred"][i], v["show_y"][i]
                self.bar.scatter([p], [0], marker="v", s=180, c=GREEN, zorder=5)
                self.bar.scatter([y], [0], marker="|", s=600, c="k", zorder=5, lw=2.5)
                self.bar.text(hi, 1.35, "▼ GNN prediction    | true price", ha="right", fontsize=8.5, color="#424242")
                err = 100 * abs(np.exp(p - y) - 1)
                col = RED if i == len(v["show_ids"]) - 1 else GREEN
                self.dyn.append(self.fig.text(0.76, 0.6, f"predicted  {gbp(p)}\ntrue           {gbp(y)}\nerror         {err:.1f}%",
                                              fontsize=13, weight="bold", color=col, va="top", family="DejaVu Sans Mono"))


def render_retrieval(split, gif_cars=(1, 3), fps=20):
    v = load_viz(split)
    n = len(v["show_ids"])
    fig = plt.figure(figsize=(12.8, 7.2))
    w = FFMpegWriter(fps=fps, codec="libx264", bitrate=-1, extra_args=MP4_ARGS)
    out = os.path.join(VID, f"gnn_retrieval_{split}.mp4")
    with w.saving(fig, out, dpi=100):
        for i in range(n):
            s = Retrieval(fig, v, i, split)
            for t in range(Retrieval.N):
                s.draw(t)
                w.grab_frame()
    plt.close(fig)
    for i in gif_cars:
        if i >= n:
            continue
        fig = plt.figure(figsize=(12.8, 7.2))
        s = Retrieval(fig, v, i, split)
        g = PillowWriter(fps=12)
        with g.saving(fig, os.path.join(VID, f"gnn_retrieval_{split}_car{i}.gif"), dpi=62):
            for t in range(0, Retrieval.N, 2):
                s.draw(t)
                g.grab_frame()
        plt.close(fig)


def render_training(split, sub=5):
    v = load_viz(split)
    E = v["ep_xy"]
    y, isT = v["ep_y"], v["ep_is_test"]
    from sklearn.neighbors import NearestNeighbors
    knn = []
    for e in range(len(E)):
        idx = NearestNeighbors(n_neighbors=11).fit(E[e]).kneighbors(E[e], return_distance=False)[:, 1:]
        knn.append(float(np.abs(y[idx].mean(1) - y).mean()))
    best = int(np.argmin(v["curve_sel"]))
    lim = np.abs(E[-1]).max() * 1.1

    def frames():
        for e in range(len(E) - 1):
            for s in range(sub):
                yield e, s / sub
        for _ in range(sub * 4):
            yield len(E) - 1, 0.0

    def make(writer, out, dpi, step=1):
        fig = plt.figure(figsize=(12.8, 7.2))
        ax = fig.add_axes([0.03, 0.06, 0.55, 0.8])
        cx = fig.add_axes([0.66, 0.55, 0.31, 0.3])
        kx = fig.add_axes([0.66, 0.12, 0.31, 0.3])
        ep = np.arange(1, len(E) + 1)
        with writer.saving(fig, out, dpi=dpi):
            for n_, (e, f) in enumerate(frames()):
                if n_ % step:
                    continue
                z = E[e] if f == 0 else (1 - f) * E[e] + f * E[e + 1]
                ax.clear()
                ax.scatter(*z[~isT].T, c=y[~isT], cmap=CMAP, norm=NORM, s=4, lw=0, alpha=0.7)
                ax.scatter(*z[isT].T, c=y[isT], cmap=CMAP, norm=NORM, s=14, edgecolors="k", lw=0.3)
                ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xticks=[], yticks=[])
                ax.set_title(f"epoch {e + 1}: learned key space (PCA of 2,500 training + 600 test cars; outlined = test)",
                             fontsize=10)
                for a_, vals, lab, col in [(cx, v["curve_sel"], "validation MAE (log price)", GREEN), (kx, knn, "price error of the 10 nearest\n"
                                                                                                           "neighbours in this map", BLUE)]:
                    a_.clear()
                    a_.plot(ep, vals, color="#BDBDBD")
                    a_.plot(ep[:e + 1], vals[:e + 1], color=col, lw=2)
                    a_.scatter([e + 1], [vals[e]], color=col, s=40, zorder=3)
                    a_.set(xlabel="epoch", title=lab)
                    a_.title.set_fontsize(9.5)
                cx.axvline(best + 1, color="#9E9E9E", ls=":", lw=1)
                cx.text(best + 1.3, max(v["curve_sel"]) * 0.97, "best (early stopping)", fontsize=7.5, color="#616161")
                fig.suptitle(f"Training the retrieval GNN, {SPLIT_TXT[split]}: cars rearrange so that neighbours share a price",
                             fontsize=13, weight="bold", y=0.97)
                writer.grab_frame()
        plt.close(fig)

    make(FFMpegWriter(fps=20, codec="libx264", bitrate=-1, extra_args=MP4_ARGS),
         os.path.join(VID, f"gnn_training_{split}.mp4"), 100)
    make(PillowWriter(fps=10), os.path.join(VID, f"gnn_training_{split}.gif"), 62, step=2)


def cards(split, n=10):
    test = preds("deep_ensemble", split)
    models = [("xgboost_tabular", "XGBoost (specs)", RED), ("deep_ensemble", "deep_ensemble", GREEN),
              ("retrieval_gnn_ensemble", "retrieval GNN", BLUE)]
    P_ = {m: preds(m, split) for m, _, _ in models}
    vlm = pd.read_csv(os.path.join(ROOT, "results", "vlm", f"photo_specs_{split}.csv"), dtype={"adv_id": str}).set_index("adv_id")
    pool = vlm.index[vlm["y_pred"].notna()]  # cars that also have a VLM answer
    yv = test.loc[pool, "y_true"]
    bins = pd.qcut(yv, n, labels=False)
    rng = np.random.default_rng(0)
    pick = [rng.choice(yv.index[bins == b]) for b in range(n)]

    def card(ax_img, ax_txt, adv):
        ax_img.imshow(thumb(adv, 300))
        ax_img.axis("off")
        ax_txt.axis("off")
        y = test.loc[adv, "y_true"]
        ax_txt.text(0, 1.0, name(adv), fontsize=11, weight="bold", va="top")
        ax_txt.text(0, 0.84, specs(adv), fontsize=7.5, va="top", color="#616161", wrap=True)
        ax_txt.text(0, 0.66, f"true price  {gbp(y)}", fontsize=10.5, va="top", weight="bold")
        rows = [(lab, P_[m].loc[adv, "y_pred"], c) for m, lab, c in models] + [("Qwen3-VL (photo+specs)", vlm.loc[adv, "y_pred"], PURPLE)]
        for r, (lab, p, c) in enumerate(rows):
            err = 100 * abs(np.exp(p - y) - 1)
            ax_txt.text(0, 0.49 - r * 0.13, f"{lab:<22s}{gbp(p):>8s}   {err:5.1f}%", fontsize=8.5, va="top", color=c,
                        family="DejaVu Sans Mono")

    def slide(fig, adv):
        y = test.loc[adv, "y_true"]
        fig.text(0.03, 0.92, "test car: " + ("a car model NEVER seen in training" if split == "by_model" else "seen car model"),
                 fontsize=13, color="#616161")
        a = fig.add_axes([0.02, 0.1, 0.44, 0.72])
        a.imshow(thumb(adv, 300), interpolation="lanczos")
        a.axis("off")
        fig.text(0.5, 0.86, name(adv), fontsize=24, weight="bold", va="top")
        fig.text(0.5, 0.77, specs(adv), fontsize=12.5, va="top", color="#424242")
        fig.text(0.5, 0.69, f"true price {gbp(y)}", fontsize=19, weight="bold", va="top")
        rows = [(lab, P_[m].loc[adv, "y_pred"], c) for m, lab, c in models] + [("Qwen3-VL (photo+specs)", vlm.loc[adv, "y_pred"], PURPLE)]
        b = fig.add_axes([0.66, 0.1, 0.25, 0.48])
        vals = [np.exp(p) / 1000 for _, p, _ in rows]
        yy = np.arange(len(rows))[::-1]
        b.barh(yy, vals, color=[c for _, _, c in rows], alpha=0.85, height=0.6)
        b.axvline(np.exp(y) / 1000, color="k", lw=2.5)
        b.text(np.exp(y) / 1000, len(rows) - 0.35, " true", fontsize=11, weight="bold")
        for k_, ((lab, p, c), v_) in enumerate(zip(rows, vals)):
            err = 100 * abs(np.exp(p - y) - 1)
            b.text(v_ + max(vals) * 0.02, yy[k_], f"{gbp(p)}  ({err:.0f}% off)", va="center", fontsize=11, color=c, weight="bold")
        b.set_yticks(yy, [lab for lab, _, _ in rows], fontsize=11.5)
        b.set_xlim(0, max(max(vals), np.exp(y) / 1000) * 1.55)
        b.set_xlabel("predicted price (£ thousands)", fontsize=10)

    fig = plt.figure(figsize=(20, 11))
    for k, adv in enumerate(pick):
        r, c = divmod(k, 5)
        x0, y0 = 0.01 + c * 0.198, 0.52 - r * 0.47
        card(fig.add_axes([x0, y0 + 0.2, 0.18, 0.2]), fig.add_axes([x0, y0, 0.19, 0.19]), adv)
    fig.suptitle(f"Sample test predictions, {SPLIT_TXT[split]}: one random car per price decile; "
                 "price and absolute % error per model", fontsize=14, weight="bold")
    fig.savefig(os.path.join(FIG, f"sample_predictions_{split}.png"), dpi=130)
    plt.close(fig)
    # slideshow: one car per slide, 2.5 s each
    for writer, out, dpi, fps in [(FFMpegWriter(fps=10, codec="libx264", bitrate=-1, extra_args=MP4_ARGS),
                                   os.path.join(VID, f"sample_predictions_{split}.mp4"), 100, 10),
                                  (PillowWriter(fps=2), os.path.join(VID, f"sample_predictions_{split}.gif"), 60, 2)]:
        fig = plt.figure(figsize=(12.8, 7.2))
        with writer.saving(fig, out, dpi=dpi):
            for adv in pick:
                fig.clf()
                slide(fig, adv)
                for _ in range(int(3 * fps)):
                    writer.grab_frame()
        plt.close(fig)


def photo_swap(split="by_ad", n=3):
    """Counterfactual from scripts/photo_reliance_uncertainty.py: same specs, another test car's photo (deep_ensemble, 5 seeds).
    Examples: the n largest upward and n largest downward price changes (labelled as such), plus the overall relation."""
    z = np.load(os.path.join(ROOT, "results", "logs", f"deep_ensemble_members_{split}.npz"), allow_pickle=True)
    ids = z["ids_test"].astype(str)
    orig, swap, y = z["test"].mean(0), z["swap"].mean(0), z["y_test"]
    sp = pd.read_parquet(os.path.join(ROOT, "data", "splits.parquet"))
    test = ADS.reset_index().merge(sp[["adv_id", f"split_{split}"]], on="adv_id")
    test = test[test[f"split_{split}"] == "test"].reset_index(drop=True)
    assert (test["adv_id"].to_numpy() == ids).all()
    rng = np.random.default_rng(42)  # src.utils.SEED, as in photo_reliance_uncertainty.donors
    gm = test["genmodel_id"].to_numpy()
    don = np.empty(len(gm), dtype=int)
    for i in range(len(gm)):
        while True:
            j = int(rng.integers(len(gm)))
            if gm[j] != gm[i]:
                don[i] = j
                break
    d = swap - orig
    up, down = np.argsort(-d)[:n], np.argsort(d)[:n]
    fig = plt.figure(figsize=(18, 10))
    for r, (idxs, lab) in enumerate([(up, "largest price INCREASE"), (down, "largest price DECREASE")]):
        for c, i in enumerate(idxs):
            x0, y0 = 0.02 + c * 0.24, 0.52 - r * 0.47
            for k, (adv, p, tag) in enumerate([(ids[i], orig[i], "own photo"), (ids[don[i]], swap[i], "photo of another car")]):
                a = fig.add_axes([x0 + k * 0.11, y0 + 0.08, 0.1, 0.26])
                a.imshow(thumb(adv, 220))
                a.axis("off")
                a.set_title(f"{tag}\n{name(adv, False)}", fontsize=7.5)
                fig.text(x0 + k * 0.11 + 0.05, y0 + 0.06, f"pred {gbp(p)}", ha="center", fontsize=10, weight="bold",
                         color=GREEN if k == 0 else (BLUE if d[i] > 0 else RED))
            fig.text(x0 + 0.105, y0 + 0.37, f"specs of a {name(ids[i])}, true {gbp(y[i])}", ha="center", fontsize=8.5)
            fig.text(x0 + 0.105, y0 + 0.215, "→", ha="center", fontsize=20)
        fig.text(0.01, 0.97 - r * 0.47, lab, fontsize=11, weight="bold", color=BLUE if r == 0 else RED)
    ax = fig.add_axes([0.765, 0.12, 0.22, 0.7])
    dx = y[don] - y
    ax.scatter(dx, d, s=3, alpha=0.25, color=GREEN, lw=0)
    b = np.polyfit(dx, d, 1)
    xx = np.linspace(dx.min(), dx.max(), 2)
    ax.plot(xx, np.polyval(b, xx), color="k", lw=1.5)
    ax.axhline(0, color="#BDBDBD", lw=0.8)
    ax.set(xlabel="log(price of the photo's car / own price)", ylabel="change of the prediction (log)",
           title=f"all {len(d):,} test cars: the prediction moves\ntowards the photo's car (slope {b[0]:.2f})")
    fig.suptitle(f"Photo-swap counterfactual, deep_ensemble, {SPLIT_TXT[split]}: same specs, a different car's photo",
                 fontsize=14, weight="bold")
    fig.savefig(os.path.join(FIG, f"photo_swap_{split}.png"), dpi=140)
    plt.close(fig)
    # video: own photo (3 s) -> swapped photo (3 s), real model outputs only
    fps = 10
    w = FFMpegWriter(fps=fps, codec="libx264", bitrate=-1, extra_args=MP4_ARGS)
    fig = plt.figure(figsize=(12.8, 7.2))
    with w.saving(fig, os.path.join(VID, f"photo_swap_{split}.mp4"), dpi=100):
        for i in np.r_[up, down]:
            for k, (adv, p) in enumerate([(ids[i], orig[i]), (ids[don[i]], swap[i])]):
                fig.clf()
                fig.text(0.03, 0.92, "What if the same car had another car's photo?", fontsize=18, weight="bold")
                fig.text(0.03, 0.86, f"specs (unchanged): {name(ids[i])} · {specs(ids[i])}", fontsize=11, color="#424242")
                a = fig.add_axes([0.03, 0.08, 0.5, 0.72])
                a.imshow(thumb(adv, 300), interpolation="lanczos")
                a.axis("off")
                fig.text(0.58, 0.68, "photo shown to the model:", fontsize=13, color="#616161")
                fig.text(0.58, 0.61, ("its own photo" if k == 0 else f"a {name(adv)}"), fontsize=16, weight="bold")
                fig.text(0.58, 0.45, "deep_ensemble predicts", fontsize=13, color="#616161")
                fig.text(0.58, 0.34, gbp(p), fontsize=40, weight="bold", color=GREEN if k == 0 else (BLUE if d[i] > 0 else RED))
                fig.text(0.58, 0.24, f"true price of these specs: {gbp(y[i])}", fontsize=12)
                if k == 1:
                    fig.text(0.58, 0.16, f"{100 * (np.exp(d[i]) - 1):+.0f}% from the photo alone", fontsize=14, weight="bold",
                             color=BLUE if d[i] > 0 else RED)
                for _ in range(3 * fps):
                    w.grab_frame()
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="arch,map,ego,retrieval,training,cards,overview,swap")
    ap.add_argument("--split", nargs="+", default=["by_model", "by_ad"])
    a = ap.parse_args()
    for d in (FIG, VID, os.path.join(FIG, "ego")):
        os.makedirs(d, exist_ok=True)
    todo = a.only.split(",")
    if "overview" in todo:
        overview()
        print("overview done", flush=True)
    if "swap" in todo:
        photo_swap("by_ad")
        photo_swap("by_model")
        print("swap done", flush=True)
    for split in a.split:
        for key, fn in [("arch", architecture), ("map", graph_map), ("ego", ego), ("cards", cards),
                        ("training", render_training), ("retrieval", render_retrieval)]:
            if key in todo:
                fn(split)
                print(split, key, "done", flush=True)


if __name__ == "__main__":
    main()
