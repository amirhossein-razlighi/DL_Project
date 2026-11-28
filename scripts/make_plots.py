"""Report figures and results summary. Regenerates everything from whatever data/results files exist.

    uv run python scripts/make_plots.py

Dataset figures (from data/*.parquet) -> results/figures/data_*.png
Results figures (from results/tables/main_table.csv + results/logs/photo_added_value.csv)
                                       -> results/figures/summary_*.png
Also writes report/results_summary.md (overwritten every run). Models without a results CSV are skipped.
"""
import os
import subprocess
import sys

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, RES = os.path.join(REPO, "data"), os.path.join(REPO, "results")
FIG, REPORT = os.path.join(RES, "figures"), os.path.join(REPO, "report")
TABLE_CSV = os.path.join(RES, "tables", "main_table.csv")
TABLE_MD = os.path.join(RES, "tables", "main_table.md")
PAV_CSV = os.path.join(RES, "logs", "photo_added_value.csv")
SPLITS = ["by_ad", "by_model"]
SPLIT_LABEL = {"by_ad": "by_ad (car models seen in training)", "by_model": "by_model (unseen car models)"}

# Okabe-Ito colorblind-safe palette
BLUE, ORANGE, GREEN, VERMILLION, PURPLE, GREY, SKY, YELLOW = (
    "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#7F7F7F", "#56B4E9", "#F0E442")
SPLIT_COLOR = {"train": BLUE, "val": ORANGE, "test": GREEN}

# model families in plotting order, with colors
FAMILIES = ["Tabular", "Image only", "Image + mileage/year", "Fusion (image + specs)"]
FAMILY_COLOR = dict(zip(FAMILIES, [BLUE, ORANGE, GREEN, VERMILLION]))

plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "axes.labelsize": 11, "figure.dpi": 100,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False})


def family(model):
    """Family of a model name (by naming convention, so new models are classified automatically)."""
    if "mileage_year" in model:
        return FAMILIES[2]
    if model == "tabular_mlp_frozen" or model in ("mean_baseline",) or model.startswith(
            ("ridge_tabular", "lightgbm_tabular")) or model in ("xgboost_tabular", "xgboost_tabular_id"):
        return FAMILIES[0]
    if "fusion" in model or "_pca" in model or "clip_id" in model or "clipl14_id" in model or model.startswith("ft_transformer_clip") \
            or model.startswith("deep_ensemble"):
        return FAMILIES[3]
    if model.startswith(("tabular_mlp", "ft_transformer_tabular")):
        return FAMILIES[0]
    return FAMILIES[1]  # probes, fine-tuned backbones, scratch CNN


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    path = os.path.join(FIG, name)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", os.path.relpath(path, REPO))


# ----------------------------------------------------------------------------- dataset figures
def load_data():
    need = ["ads_clean", "images", "splits"]
    paths = {n: os.path.join(DATA, f"{n}.parquet") for n in need}
    if not all(os.path.exists(p) for p in paths.values()):
        print("WARNING: data/*.parquet missing, skipping dataset figures")
        return None
    return [pd.read_parquet(paths[n]) for n in need]


def fig_price_hist(ads):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    bins = np.logspace(np.log10(ads.price.min()), np.log10(ads.price.max()), 60)
    ax[0].hist(ads.price, bins=bins, color=BLUE)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("Price (£, log axis)")
    ax[0].set_ylabel("Number of ads")
    ax[0].set_title("Price distribution")
    ax[1].hist(ads.log_price, bins=60, color=ORANGE)
    ax[1].axvline(ads.log_price.mean(), color="k", ls="--", lw=1, label=f"mean = {ads.log_price.mean():.2f}")
    ax[1].set_xlabel("log(price in £)  (the regression target)")
    ax[1].set_ylabel("Number of ads")
    ax[1].set_title("Log-price distribution")
    ax[1].legend(frameon=False)
    fig.suptitle(f"Used-car prices, {len(ads):,} cleaned ads", y=1.02)
    save(fig, "data_price_hist.png")


def fig_top_makers(ads):
    vc = ads.maker.value_counts().head(20)[::-1]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.barh(vc.index, vc.values, color=BLUE)
    for y, v in enumerate(vc.values):
        ax.text(v, y, f" {v:,}", va="center", fontsize=9)
    ax.set_xlim(0, vc.max() * 1.12)
    ax.set_xlabel("Number of ads")
    ax.set_title(f"Top 20 makers (of {ads.maker.nunique()}) by number of ads")
    save(fig, "data_top_makers.png")


def _binned_median(x, y, bins):
    g = pd.DataFrame({"x": x, "y": y}).dropna()
    g["b"] = pd.cut(g.x, bins)
    q = g.groupby("b", observed=True).agg(x=("x", "median"), med=("y", "median"),
                                          lo=("y", lambda s: s.quantile(.25)),
                                          hi=("y", lambda s: s.quantile(.75)), n=("y", "size"))
    return q[q.n >= 30]


def fig_price_vs_age(ads):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, col, label, bins in [(ax[0], "age", "Age at advert (years)", np.arange(0, 26, 1)),
                                (ax[1], "runned_miles", "Mileage (miles)",
                                 np.linspace(0, 150_000, 31))]:
        d = ads[ads[col].notna()]
        if col == "runned_miles":
            d = d[d[col] <= 150_000]
        a.hexbin(d[col], d.price, gridsize=45, yscale="log", bins="log", cmap="Blues", mincnt=1,
                 extent=(d[col].min(), d[col].max(), np.log10(d.price.min()), np.log10(d.price.max())))
        q = _binned_median(d[col], d.price, bins)
        a.fill_between(q.x, q.lo, q.hi, color=ORANGE, alpha=0.3, label="IQR (25-75%)")
        a.plot(q.x, q.med, color=VERMILLION, lw=2, label="Median")
        a.set_yscale("log")
        a.set_xlabel(label)
        if col == "runned_miles":
            a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
        a.set_ylabel("Price (£, log axis)")
        a.legend(frameon=False)
    ax[0].set_title("Price vs age")
    ax[1].set_title("Price vs mileage (up to 150k miles)")
    save(fig, "data_price_vs_age.png")


def fig_images_per_ad(images):
    n = images.groupby("adv_id").size().value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(n.index.astype(str), n.values, color=BLUE)
    for i, v in enumerate(n.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    ax.set_xlabel("Front-view images per ad")
    ax.set_ylabel("Number of ads")
    ax.set_title(f"Images per ad ({len(images):,} images)")
    save(fig, "data_images_per_ad.png")


def fig_split_sizes(ads, splits):
    d = ads[["adv_id", "genmodel_id"]].merge(splits, on="adv_id")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    w = 0.27
    for j, (ycol, title, ylabel) in enumerate([("ads", "Ads per split", "Number of ads"),
                                               ("genmodels", "Car models (genmodels) per split",
                                                "Number of distinct genmodels")]):
        for i, s in enumerate(["train", "val", "test"]):
            vals = []
            for sp in SPLITS:
                sub = d[d[f"split_{sp}"] == s]
                vals.append(len(sub) if ycol == "ads" else sub.genmodel_id.nunique())
            pos = np.arange(2) + (i - 1) * w
            ax[j].bar(pos, vals, w, color=SPLIT_COLOR[s], label=s)
            for p, v in zip(pos, vals):
                ax[j].text(p, v, f"{v:,}", ha="center", va="bottom", fontsize=8)
        ax[j].set_xticks(range(2))
        ax[j].set_xticklabels(SPLITS)
        ax[j].set_ylabel(ylabel)
        ax[j].set_title(title)
        ax[j].legend(frameon=False)
    save(fig, "data_split_sizes.png")


def fig_example_photos(ads, images):
    ids = ads.adv_id.sample(12, random_state=42).tolist()
    first = images.sort_values("image_idx").groupby("adv_id").first()
    info = ads.set_index("adv_id")
    fig, axes = plt.subplots(3, 4, figsize=(13, 8.5))
    for ax, i in zip(axes.ravel(), ids):
        p = first.loc[i, "image_path"]
        p = p if os.path.isabs(p) else os.path.join(REPO, p)
        ax.axis("off")
        if os.path.exists(p):
            ax.imshow(Image.open(p).convert("RGB"))
        r = info.loc[i]
        ax.set_title(f"{r.maker} {r.genmodel}, {int(r.reg_year)}\n£{r.price:,.0f}", fontsize=10)
    fig.suptitle("Random front-view photos (seed 42)", y=0.99)
    fig.tight_layout()
    save(fig, "data_example_photos.png")


def dataset_stats(ads, images, splits):
    d = ads[["adv_id", "genmodel_id"]].merge(splits, on="adv_id")
    s = {"n_ads": len(ads), "n_images": len(images), "n_makers": ads.maker.nunique(),
         "n_genmodels": ads.genmodel_id.nunique(), "price_min": ads.price.min(), "price_max": ads.price.max(),
         "price_median": ads.price.median(), "price_mean": ads.price.mean(),
         "images_per_ad_mean": len(images) / images.adv_id.nunique(),
         "age_median": ads.age.median(), "miles_median": ads.runned_miles.median()}
    for sp in SPLITS:
        for part in ["train", "val", "test"]:
            sub = d[d[f"split_{sp}"] == part]
            s[f"{sp}_{part}_ads"], s[f"{sp}_{part}_genmodels"] = len(sub), sub.genmodel_id.nunique()
    return s


# ----------------------------------------------------------------------------- results
def load_table():
    """Rebuild main_table.* from results/*.csv (so the plots always match the CSVs), then read the CSV."""
    try:
        subprocess.run([sys.executable, os.path.join(REPO, "scripts", "make_results_table.py")], check=True,
                       cwd=REPO, stdout=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, OSError) as e:
        print(f"WARNING: make_results_table.py failed ({e}); using existing table if present")
    if not os.path.exists(TABLE_CSV):
        print("WARNING: no main_table.csv, skipping results figures")
        return None
    return pd.read_csv(TABLE_CSV, index_col="model")


def fig_ladder(tab):
    order = [m for fam in FAMILIES for m in tab.index if family(m) == fam]  # family, then ladder order
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * len(order) + 2), sharey=True)
    ypos = np.arange(len(order))[::-1]
    for ax, sp in zip(axes, SPLITS):
        col = f"{sp}/mape"
        vals = tab.reindex(order)[col]
        for y, m in zip(ypos, order):
            v = vals[m]
            if pd.isna(v):
                continue
            ax.barh(y, v, color=FAMILY_COLOR[family(m)], height=0.7)
            ax.text(v, y, f" {v:.1f}", va="center", fontsize=9)
        if "xgboost_tabular" in tab.index and pd.notna(tab.loc["xgboost_tabular", col]):
            ref = tab.loc["xgboost_tabular", col]
            ax.axvline(ref, color="k", ls="--", lw=1.2, label=f"xgboost_tabular ({ref:.1f}%)")
            ax.legend(frameon=False, loc="lower right")
        ax.set_xlim(0, max(tab[f"{s}/mape"].max() for s in SPLITS) * 1.12)
        ax.set_xlabel("Test MAPE (%), lower is better")
        ax.set_title(SPLIT_LABEL[sp])
    axes[0].set_yticks(ypos)
    axes[0].set_yticklabels(order)
    handles = [plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLOR[f]) for f in FAMILIES]
    fig.legend(handles, FAMILIES, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.suptitle("Model ladder: test MAPE for every model", y=1.07, fontsize=14)
    fig.tight_layout()
    save(fig, "summary_ladder.png")


def load_pav():
    if not os.path.exists(PAV_CSV):
        print("WARNING: photo_added_value.csv missing, skipping that figure")
        return None
    d = pd.read_csv(PAV_CSV)
    return d if len(d) else None


def fig_photo_added_value(pav):
    pav = pav.copy()
    pav["label"] = pav.with_photo + "\nvs " + pav.without_photo
    labels = list(dict.fromkeys(pav.label))
    fig, ax = plt.subplots(figsize=(10, 1.1 * len(labels) + 2))
    h = 0.35
    for k, sp in enumerate(SPLITS):
        sub = pav[pav.split == sp].set_index("label")
        for i, lab in enumerate(labels):
            if lab not in sub.index:
                continue
            r = sub.loc[lab]
            y = (len(labels) - 1 - i) + (0.2 if k == 0 else -0.2)
            ax.errorbar(r["diff"], y, xerr=[[r["diff"] - r.ci_low], [r.ci_high - r["diff"]]], fmt="o", ms=7,
                        capsize=4, color=BLUE if sp == "by_ad" else VERMILLION,
                        label=SPLIT_LABEL[sp] if i == 0 else None)
            ax.text(r.ci_high, y, f"  {r['diff']:+.4f}", va="center", fontsize=9)
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels[::-1])
    ax.set_xlabel("Reduction in test MAE log from adding the photo (95% bootstrap CI); right of 0 = photo helps")
    ax.set_title("Does the photo add information beyond the specs?")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    save(fig, "summary_photo_added_value.png")


KEY_MODELS = ["xgboost_tabular", "ridge_tabular", "clip_b32_probe_mlp", "clip_b32_finetune",
              "clip_b32_mileage_year_mlp", "xgboost_tabular_clip_pca", "clip_b32_frozen_fusion_mlp",
              "late_fusion", "late_fusion_dinov2_s"]


def fig_seen_vs_unseen(tab):
    models = [m for m in KEY_MODELS if m in tab.index and tab.loc[m, ["by_ad/mape", "by_model/mape"]].notna().all()]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.3, 1]})
    x = np.arange(len(models))
    w = 0.38
    a_ = tab.loc[models, "by_ad/mape"]
    b_ = tab.loc[models, "by_model/mape"]
    ax[0].bar(x - w / 2, a_, w, color=BLUE, label="by_ad (seen models)")
    ax[0].bar(x + w / 2, b_, w, color=VERMILLION, label="by_model (unseen models)")
    for xi, (va, vb) in enumerate(zip(a_, b_)):
        ax[0].text(xi - w / 2, va, f"{va:.1f}", ha="center", va="bottom", fontsize=8)
        ax[0].text(xi + w / 2, vb, f"{vb:.1f}", ha="center", va="bottom", fontsize=8)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(models, rotation=35, ha="right")
    ax[0].set_ylabel("Test MAPE (%)")
    ax[0].set_title("Seen vs unseen car models")
    ax[0].legend(frameon=False)
    # slope chart
    span = max(b_.max(), a_.max()) - min(b_.min(), a_.min())
    gap, last = 0.06 * span, -np.inf  # label positions pushed apart so they never overlap
    label_y = {}
    for m in sorted(models, key=lambda m: tab.loc[m, "by_model/mape"]):
        label_y[m] = max(tab.loc[m, "by_model/mape"], last + gap)
        last = label_y[m]
    for m in models:
        c = FAMILY_COLOR[family(m)]
        ax[1].plot([0, 1], [tab.loc[m, "by_ad/mape"], tab.loc[m, "by_model/mape"]], "o-", color=c, lw=2)
        ax[1].text(1.03, label_y[m], m, va="center", fontsize=8, color=c)
    ax[1].set_xticks([0, 1])
    ax[1].set_xticklabels(["by_ad", "by_model"])
    ax[1].set_xlim(-0.2, 2.1)
    ax[1].set_ylabel("Test MAPE (%)")
    ax[1].set_title("Degradation on unseen models (slope)")
    handles = [plt.Line2D([0], [0], color=FAMILY_COLOR[f], lw=3) for f in FAMILIES]
    ax[1].legend(handles, FAMILIES, frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    save(fig, "summary_seen_vs_unseen.png")


# ----------------------------------------------------------------------------- summary markdown
def comparisons(tab, pav):
    """Auto-generated factual statements, all computed from the CSVs."""
    out = []
    ref = "xgboost_tabular"

    def best(sp, fam):
        c = f"{sp}/mape"
        cand = [m for m in tab.index if family(m) == fam and pd.notna(tab.loc[m, c])]
        return min(cand, key=lambda m: tab.loc[m, c]) if cand else None

    for fam in ["Image only", "Image + mileage/year"]:
        for sp in SPLITS:
            m = best(sp, fam)
            if m and ref in tab.index:
                out.append(f"Best {fam.lower()} model {sp}: {m} (MAPE {tab.loc[m, f'{sp}/mape']:.1f}%) vs "
                           f"{ref} ({tab.loc[ref, f'{sp}/mape']:.1f}%).")
    for sp in SPLITS:
        c = f"{sp}/mape"
        m = tab[c].idxmin() if tab[c].notna().any() else None
        if m:
            extra = "" if m == ref else f"; {ref}: {tab.loc[ref, c]:.1f}%"
            out.append(f"Lowest test MAPE {sp}: {m} ({tab.loc[m, c]:.1f}%){extra}.")
    m = best("by_ad", "Image only")
    if m and tab.loc[m, ["by_ad/mape", "by_model/mape"]].notna().all() and ref in tab.index:
        out.append(f"Degradation from by_ad to by_model (MAPE points): {m} "
                   f"{tab.loc[m, 'by_model/mape'] - tab.loc[m, 'by_ad/mape']:+.1f}, {ref} "
                   f"{tab.loc[ref, 'by_model/mape'] - tab.loc[ref, 'by_ad/mape']:+.1f}.")
    if pav is not None:
        for sp in SPLITS:
            s = pav[pav.split == sp]
            helps = s[(s.ci_low > 0)]
            hurts = s[(s.ci_high < 0)]
            if len(s):
                out.append(f"Photo added value {sp}: {len(helps)} of {len(s)} comparisons show a significant "
                           f"MAE log reduction, {len(hurts)} a significant increase (95% bootstrap CI).")
    return out[:8]


def write_summary(stats, tab, pav):
    L = ["# Results summary (generated by `scripts/make_plots.py`; do not edit by hand)", ""]
    if stats:
        s = stats
        L += ["## Dataset", "",
              f"- {s['n_ads']:,} ads, {s['n_images']:,} front-view images ({s['images_per_ad_mean']:.2f} per ad), "
              f"{s['n_makers']} makers, {s['n_genmodels']} genmodels.",
              f"- Price: min £{s['price_min']:,.0f}, median £{s['price_median']:,.0f}, mean £{s['price_mean']:,.0f}, "
              f"max £{s['price_max']:,.0f}. Median age {s['age_median']:.1f} years, median mileage "
              f"{s['miles_median']:,.0f} miles.", "",
              "| split | train ads | val ads | test ads | train genmodels | val genmodels | test genmodels |",
              "|---|---:|---:|---:|---:|---:|---:|"]
        for sp in SPLITS:
            L.append(f"| {sp} | " + " | ".join(f"{s[f'{sp}_{p}_ads']:,}" for p in ["train", "val", "test"]) + " | "
                     + " | ".join(f"{s[f'{sp}_{p}_genmodels']:,}" for p in ["train", "val", "test"]) + " |")
        L += ["", "Figures: `results/figures/data_price_hist.png`, `data_top_makers.png`, `data_price_vs_age.png`, "
              "`data_images_per_ad.png`, `data_split_sizes.png`, `data_example_photos.png`.", ""]
    if tab is not None:
        L += ["## Main results (test set)", "", "Source: `results/tables/main_table.md`. Best value per column in bold.",
              "", open(TABLE_MD).read().strip(), "",
              "Figures: `results/figures/summary_ladder.png`, `summary_seen_vs_unseen.png`.", ""]
        L += ["## Auto-generated comparisons", ""] + [f"- {c}" for c in comparisons(tab, pav)] + [""]
    if pav is not None:
        L += ["## Photo added value", "",
              "Paired difference in test MAE log, without photo minus with photo (positive = photo helps), "
              "bootstrap 95% CI over test ads. Source: `results/logs/photo_added_value.csv`.", "",
              "| split | with photo | without photo | n | MAE log without | MAE log with | diff | 95% CI | significant |",
              "|---|---|---|---:|---:|---:|---:|---|---|"]
        for _, r in pav.iterrows():
            L.append(f"| {r.split} | {r.with_photo} | {r.without_photo} | {r.n_ads:,} | {r.mae_log_without:.4f} | "
                     f"{r.mae_log_with:.4f} | {r['diff']:+.4f} | [{r.ci_low:+.4f}, {r.ci_high:+.4f}] | "
                     f"{'yes' if r.significant else 'no'} |")
        L += ["", "Figure: `results/figures/summary_photo_added_value.png`.", ""]
    os.makedirs(REPORT, exist_ok=True)
    path = os.path.join(REPORT, "results_summary.md")
    with open(path, "w") as f:
        f.write("\n".join(L))
    print("wrote", os.path.relpath(path, REPO))


def main():
    stats = None
    data = load_data()
    if data:
        ads, images, splits = data
        fig_price_hist(ads)
        fig_top_makers(ads)
        fig_price_vs_age(ads)
        fig_images_per_ad(images)
        fig_split_sizes(ads, splits)
        fig_example_photos(ads, images)
        stats = dataset_stats(ads, images, splits)
        print("\nDataset stats:")
        for k, v in stats.items():
            print(f"  {k}: {v:,.2f}" if isinstance(v, float) else f"  {k}: {v:,}")
    tab = load_table()
    pav = load_pav()
    if tab is not None:
        fig_ladder(tab)
        fig_seen_vs_unseen(tab)
    if pav is not None:
        fig_photo_added_value(pav)
    write_summary(stats, tab, pav)


if __name__ == "__main__":
    main()
