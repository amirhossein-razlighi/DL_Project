"""Zero-shot CLIP appraiser and visual-concept probes (no training of the image model).

    uv run python scripts/clip_zero_shot.py

Uses the frozen open_clip ViT-B/32 (laion2b_s34b_b79k) image embeddings already in data/emb/clip_b32.npy (L2-normalised,
same space as the text encoder) and the matching text encoder.
1. Zero-shot price: for each ad, softmax over the prompts "a photo of a car that costs about £P" (P on a log grid from
   £1,000 to £130,000) with CLIP's own logit scale; prediction = expected log P. Written as clip_b32_zero_shot_<split>.csv.
   A 2-parameter linear calibration of that score fit on TRAIN ads only is written as clip_b32_zero_shot_calibrated.
2. Concept probes: cosine similarity of each ad's photo to ~20 concept prompts; Spearman correlation with the true log price
   and with the test residuals (y_true - y_pred) of the headline deep_ensemble and of XGBoost (which shows what visual
   information each model still misses). Ridge on the 20 concept scores = an interpretable "concept bottleneck" photo model.
Outputs: results/clip_b32_zero_shot*_<split>.csv (+ val/), results/tables/clip_concepts_<split>.csv,
results/figures/extras_zero_shot_<split>.png, results/figures/extras_concepts_<split>.png.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LinearRegression, RidgeCV  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.evaluate import compute_metrics  # noqa: E402
from src.utils import SPLIT_COLS, write_predictions  # noqa: E402

PRICES = np.geomspace(1000, 130000, 24)
CONCEPTS = ["a luxury car", "a sports car", "an SUV", "a small city car", "a family hatchback", "an estate car",
            "a pickup truck", "a van", "a convertible", "an electric car", "a vintage classic car", "an old worn-out car",
            "a brand-new car", "a car with a dented or damaged body", "a dirty car", "a car with large alloy wheels",
            "a car photographed in a dealership showroom", "a car parked on a residential street", "a black car", "a red car"]
R = os.path.join(ROOT, "results")


def text_features(prompts):
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    tok = open_clip.get_tokenizer("ViT-B-32")
    with torch.no_grad():
        t = model.encode_text(tok(prompts)).float()
    return torch.nn.functional.normalize(t, dim=-1).numpy(), float(model.logit_scale.exp())


def ad_embeddings(ads):
    emb = np.load(os.path.join(ROOT, "data", "emb", "clip_b32.npy")).astype(np.float32)
    idx = pd.read_parquet(os.path.join(ROOT, "data", "emb", "clip_b32_index.parquet"))
    df = pd.DataFrame(emb)
    df["adv_id"] = idx["adv_id"].to_numpy()
    m = df.groupby("adv_id").mean()
    m = m.div(np.linalg.norm(m.to_numpy(), axis=1), axis=0)
    return m.loc[ads].to_numpy()


def main():
    ads = pd.read_parquet(os.path.join(ROOT, "data", "ads_clean.parquet"))
    splits = pd.read_parquet(os.path.join(ROOT, "data", "splits.parquet"))
    tp, scale = text_features([f"a photo of a car that costs about £{int(round(p, -2)):,}" for p in PRICES])
    tc, _ = text_features(CONCEPTS)
    os.makedirs(os.path.join(R, "tables"), exist_ok=True)
    os.makedirs(os.path.join(R, "figures"), exist_ok=True)
    summary = []
    for split, col in SPLIT_COLS.items():
        df = ads.merge(splits[["adv_id", col]], on="adv_id")
        P = {p: df[df[col] == p].reset_index(drop=True) for p in ("train", "val", "test")}
        E = {p: ad_embeddings(P[p]["adv_id"].tolist()) for p in P}
        zs, conc = {}, {}
        for p in P:
            logits = scale * E[p] @ tp.T
            w = np.exp(logits - logits.max(1, keepdims=True))
            w /= w.sum(1, keepdims=True)
            zs[p] = w @ np.log(PRICES)
            conc[p] = E[p] @ tc.T
        y = {p: P[p]["log_price"].to_numpy() for p in P}
        cal = LinearRegression().fit(zs["train"][:, None], y["train"])  # train ads only
        for name, f in [("clip_b32_zero_shot", lambda p: zs[p]), ("clip_b32_zero_shot_calibrated", lambda p: cal.predict(zs[p][:, None]))]:
            for p, is_val in [("val", True), ("test", False)]:
                write_predictions(P[p]["adv_id"], y[p], f(p), name, split, val=is_val, results_dir=R)
            m = compute_metrics(y["test"], f("test"))
            summary.append(dict(split=split, model=name, mape=m["mape"], mae_log=m["mae_log"], r2_log=m["r2_log"],
                                spearman=spearmanr(f("test"), y["test"]).correlation))
        # concept bottleneck (ridge on the 20 concept scores, alpha chosen by CV on train)
        rid = RidgeCV(alphas=np.logspace(-3, 3, 13)).fit(conc["train"], y["train"])
        mcb = compute_metrics(y["test"], rid.predict(conc["test"]))
        summary.append(dict(split=split, model="clip_concept_bottleneck_ridge (not written to results/)", mape=mcb["mape"],
                            mae_log=mcb["mae_log"], r2_log=mcb["r2_log"], spearman=spearmanr(rid.predict(conc["test"]), y["test"]).correlation))
        # concept correlations with price and with residuals on test
        res = {}
        for mname in ["deep_ensemble", "xgboost_tabular"]:
            f = os.path.join(R, f"{mname}_{split}.csv")
            if os.path.exists(f):
                d = pd.read_csv(f).set_index("adv_id").loc[P["test"]["adv_id"]]
                res[mname] = (d["y_true"] - d["y_pred"]).to_numpy()
        rows = []
        for j, c in enumerate(CONCEPTS):
            r = dict(concept=c, rho_price=spearmanr(conc["test"][:, j], y["test"]).correlation,
                     ridge_coef=rid.coef_[j])
            for mname, rr in res.items():
                r[f"rho_resid_{mname}"] = spearmanr(conc["test"][:, j], rr).correlation
            rows.append(r)
        tab = pd.DataFrame(rows).sort_values("rho_price")
        tab.to_csv(os.path.join(R, "tables", f"clip_concepts_{split}.csv"), index=False)
        # figures
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for a_, (name, pred) in zip(ax, [("zero-shot (no training)", zs["test"]), ("zero-shot + 2-param calibration", cal.predict(zs["test"][:, None]))]):
            a_.hexbin(np.exp(y["test"]), np.exp(pred), gridsize=45, xscale="log", yscale="log", bins="log", cmap="viridis")
            lo, hi = 900, 140000
            a_.plot([lo, hi], [lo, hi], "--", color="0.35", lw=1)
            m = compute_metrics(y["test"], pred)
            a_.set(title=f"CLIP B/32 {name}\nMAPE {m['mape']:.1f}%, Spearman {spearmanr(pred, y['test']).correlation:.2f}",
                   xlabel="true price (£)", ylabel="predicted price (£)")
        fig.suptitle(f"Zero-shot CLIP appraiser from the photo only ({split} test)")
        fig.tight_layout()
        fig.savefig(os.path.join(R, "figures", f"extras_zero_shot_{split}.png"), dpi=150)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(9, 6.5))
        yy = np.arange(len(tab))
        ax.barh(yy - 0.27, tab["rho_price"], 0.27, label="vs true log price", color="#4C72B0")
        for k, (mname, colr) in enumerate([("deep_ensemble", "#55A868"), ("xgboost_tabular", "#C44E52")]):
            if f"rho_resid_{mname}" in tab:
                ax.barh(yy + 0.27 * k, tab[f"rho_resid_{mname}"], 0.27, label=f"vs residual of {mname}", color=colr)
        ax.set_yticks(yy, tab["concept"])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("Spearman correlation (test ads)")
        ax.set_title(f"What CLIP sees in the photo ({split})")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(R, "figures", f"extras_concepts_{split}.png"), dpi=150)
        plt.close(fig)
        print(split, tab.round(3).to_string(index=False), sep="\n")
    s = pd.DataFrame(summary)
    s.to_csv(os.path.join(R, "tables", "clip_zero_shot_summary.csv"), index=False)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
