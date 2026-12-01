"""(1) How much does each model rely on the photo?  (2) Does the deep ensemble know when it is unsure?

    uv run python scripts/photo_reliance_uncertainty.py [--device cuda]

(1) Photo-swap counterfactual: every test ad gets the photo(s) of a random OTHER test ad of a DIFFERENT genmodel (one fixed
    donor mapping, seed 42, shared by all models); the specs stay. The increase in test MAE log measures photo reliance.
    Models: the headline deep_ensemble (re-trained here with its exact config and seeds; members kept), XGBoost + CLIP B/32
    PCA (re-fit with configs/frozen_fusion.yaml), and the end-to-end late_fusion / late_fusion_l14 checkpoints.
(2) Uncertainty from the 5 ensemble members: sigma = std of the members' log-price predictions. Split-conformal intervals,
    calibrated on the selection set (by_ad: val; by_model: the internal model-disjoint val, which matches the unseen-model
    test shift): normalised score |y - yhat| / sigma vs a constant-width baseline |y - yhat|. Coverage and width on test.
Outputs: results/tables/photo_reliance.csv, results/tables/uncertainty_<split>.csv, results/figures/extras_photo_reliance.png,
results/figures/extras_uncertainty_<split>.png, members in results/logs/deep_ensemble_members_<split>.npz.
Nothing in results/<model>_<split>.csv is overwritten.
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
from scipy.stats import spearmanr  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import run_deep_fusion as rdf  # noqa: E402
from src.baselines import tabular as T  # noqa: E402
from src.utils import SEED, SPLIT_COLS  # noqa: E402

R = os.path.join(ROOT, "results")


def donors(test_ads):
    """For each test ad, a random other test ad with a different genmodel (fixed seed)."""
    rng = np.random.default_rng(SEED)
    gm = test_ads["genmodel_id"].to_numpy()
    n = len(gm)
    out = np.empty(n, dtype=int)
    for i in range(n):
        while True:
            j = int(rng.integers(n))
            if gm[j] != gm[i]:
                out[i] = j
                break
    return out


def mae(a, b):
    return float(np.mean(np.abs(np.asarray(a) - np.asarray(b))))


def deep_ensemble(split, don, cfgs):
    """Headline deep_ensemble config, 5 seeds; returns members' predictions on sel/test, test with swapped photos."""
    data = rdf.Data(split)
    mname, label = cfgs["ensemble"][split].split(":")
    use_img, use_id = rdf.MODELS[mname]
    over = next(o for o in cfgs["experiments"][mname] if o.get("label") == label)
    cfg = dict(cfgs["base"], **over)
    # swapped-photo copy of the test image table: receiving ad i takes the donor's image rows
    I = data.I["test"]
    by_ad = {k: v["row"].to_numpy() for k, v in I.groupby("ad_row")}
    rows, ad_rows = [], []
    for i, j in enumerate(don):
        r = by_ad[j]
        rows.append(r)
        ad_rows.append(np.full(len(r), i))
    I_swap = pd.DataFrame({"row": np.concatenate(rows), "ad_row": np.concatenate(ad_rows)})
    sel = data.sel_name
    P = {"sel": [], "test": [], "swap": [], "val": []}
    for k in range(cfgs["ensemble_seeds"]):
        model, curve, best = rdf.train_one(data, cfg, use_img, use_id, SEED + k, verbose=False)
        out = rdf.evaluate(data, model, use_img, use_id, list(dict.fromkeys(["val", "test", sel])))
        P["val"].append(out["val"])
        P["test"].append(out["test"])
        P["sel"].append(out[sel])
        orig = data.I["test"]
        data.I["test"] = I_swap
        P["swap"].append(rdf.evaluate(data, model, use_img, use_id, ["test"])["test"])
        data.I["test"] = orig
        print(f"  deep_ensemble member {SEED + k}: sel_val={best:.4f} test={mae(out['test'], data.A['test']['y']):.4f} "
              f"swapped={mae(P['swap'][-1], data.A['test']['y']):.4f}", flush=True)
    P = {k: np.stack(v) for k, v in P.items()}
    np.savez(os.path.join(R, "logs", f"deep_ensemble_members_{split}.npz"), **P, y_test=data.A["test"]["y"],
             y_sel=data.A[sel]["y"], y_val=data.A["val"]["y"], ids_test=data.A["test"]["ids"])
    return P, data


def xgb_pca(split, parts, don):
    fcfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "frozen_fusion.yaml")))
    xc = fcfg["xgboost"]
    emb = np.load(os.path.join(ROOT, "data", "emb", "clip_b32.npy")).astype(np.float32)
    eid = pd.read_parquet(os.path.join(ROOT, "data", "emb", "clip_b32_index.parquet"))["adv_id"].to_numpy()
    df = pd.DataFrame(emb)
    df["adv_id"] = eid
    mean = df.groupby("adv_id").mean()
    avg = {p: mean.loc[parts[p]["adv_id"]].to_numpy(np.float32) for p in parts}
    pca = PCA(fcfg["pca_components"], random_state=SEED).fit(avg["train"])
    X0 = T.tree_features(parts)
    X = {}
    for p in parts:
        x = X0[p].copy()
        z = pca.transform(avg[p])
        for k in range(z.shape[1]):
            x[f"pc{k}"] = z[:, k]
        X[p] = x
    y = {p: parts[p]["log_price"].to_numpy() for p in parts}
    m = T.fit_xgb(X, y, dict(xc["common"], min_child_weight=xc["min_child_weight"][split]), xc["early_stopping_rounds"], n_jobs=8)
    xs = X["test"].copy()
    pcs = [c for c in xs.columns if c.startswith("pc")]
    xs[pcs] = X["test"][pcs].to_numpy()[don]
    return m.predict(X["test"]), m.predict(xs), y["test"]


def e2e(split, name, parts, don, device):
    from src.data.datasets import ImageTabularDataset
    from src.train import load_checkpoint, make_dataset, make_loader, predict, ad_level
    ck = os.path.join(ROOT, "checkpoints", f"{name}_{split}", "best.pt")
    if not os.path.exists(ck):
        return None
    model, cfg, pre = load_checkpoint(ck, device)
    col = SPLIT_COLS[split]
    ds = make_dataset(model.kind, col, "test", cfg, pre, False)
    test_ids = parts["test"]["adv_id"].to_numpy()
    first = ds.images.groupby("adv_id")["image_path"].first()
    donor_of = dict(zip(test_ids, test_ids[don]))
    out = {}
    for tag in ("orig", "swap"):
        if tag == "swap":
            ds.images = ds.images.assign(image_path=[first[donor_of[a]] for a in ds.images["adv_id"]])
        loader = make_loader(ds, dict(cfg, data=dict(cfg["data"], num_workers=6)), False, SEED)
        ids, yt, yp = predict(model, loader, device, amp=True, amp_dtype=cfg["train"]["amp_dtype"])
        s = pd.DataFrame({"adv_id": ids, "y": yt, "p": yp}).groupby("adv_id").agg(y=("y", "first"), p=("p", "mean"))
        out[tag] = s.loc[test_ids]
    return out["orig"]["p"].to_numpy(), out["swap"]["p"].to_numpy(), out["orig"]["y"].to_numpy()


def conformal(P, split):
    """Split-conformal on the selection set, evaluated on test. Returns a table and draws the figure."""
    mu_s, sd_s, ys = P["sel"].mean(0), P["sel"].std(0) + 1e-4, P["y_sel"]
    mu_t, sd_t, yt = P["test"].mean(0), P["test"].std(0) + 1e-4, P["y_test"]
    rows = []
    for level in (0.8, 0.9, 0.95):
        n = len(ys)
        qlev = min(1.0, np.ceil((n + 1) * level) / n)
        for kind in ("constant", "ensemble-normalised"):
            sc = np.abs(ys - mu_s) if kind == "constant" else np.abs(ys - mu_s) / sd_s
            q = np.quantile(sc, qlev)
            half = q * (np.ones_like(sd_t) if kind == "constant" else sd_t)
            cover = float(np.mean(np.abs(yt - mu_t) <= half))
            lo, hi = np.exp(mu_t - half), np.exp(mu_t + half)
            rows.append(dict(split=split, level=level, method=kind, coverage=cover, mean_width_log=float(np.mean(2 * half)),
                             median_width_gbp=float(np.median(hi - lo)),
                             median_rel_width=float(np.median((hi - lo) / np.exp(yt)))))
    tab = pd.DataFrame(rows)
    err = np.abs(yt - mu_t)
    rho = spearmanr(sd_t, err).correlation
    q = pd.qcut(sd_t, 10, labels=False, duplicates="drop")
    b = pd.DataFrame({"sd": sd_t, "err": err, "q": q}).groupby("q").mean()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(b["sd"], b["err"], "o-", color="#4C72B0")
    ax[0].set(xlabel="ensemble spread sigma (log price), decile mean", ylabel="mean |error| (log price)",
              title=f"Larger spread, larger error (Spearman {rho:.2f})")
    for kind, c in [("constant", "#C44E52"), ("ensemble-normalised", "#55A868")]:
        t = tab[tab.method == kind]
        ax[1].plot(t["level"], t["coverage"], "o-", color=c, label=f"{kind} (median width {100 * t['median_rel_width'].iloc[1]:.0f}% at 90%)")
    ax[1].plot([0.75, 1], [0.75, 1], "k--", lw=0.8)
    ax[1].set(xlabel="target coverage", ylabel="test coverage", title="Split-conformal intervals (test)")
    ax[1].legend(fontsize=8)
    fig.suptitle(f"Deep-ensemble uncertainty ({split}; calibration on {'val' if split == 'by_ad' else 'the model-disjoint internal val'})")
    fig.tight_layout()
    fig.savefig(os.path.join(R, "figures", f"extras_uncertainty_{split}.png"), dpi=150)
    plt.close(fig)
    tab["spearman_sigma_vs_abs_error"] = rho
    tab["mean_sigma_sel"], tab["mean_sigma_test"] = float(sd_s.mean()), float(sd_t.mean())
    return tab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    device = torch.device(a.device)
    rdf.DEVICE = device
    torch.set_num_threads(4)
    cfgs = yaml.safe_load(open(os.path.join(ROOT, "configs", "deep_fusion.yaml")))
    ads = pd.read_parquet(os.path.join(ROOT, "data", "ads_clean.parquet"))
    splits = pd.read_parquet(os.path.join(ROOT, "data", "splits.parquet"))
    for d in ("tables", "figures", "logs"):
        os.makedirs(os.path.join(R, d), exist_ok=True)
    rel = []
    for split, col in SPLIT_COLS.items():
        df = ads.merge(splits[["adv_id", col]], on="adv_id", validate="one_to_one")
        parts = {p: df[df[col] == p].reset_index(drop=True) for p in ("train", "val", "test")}
        don = donors(parts["test"])
        P, data = deep_ensemble(split, don, cfgs)
        assert (data.A["test"]["ids"] == parts["test"]["adv_id"].to_numpy()).all()
        P["y_test"], P["y_sel"] = data.A["test"]["y"], data.A[data.sel_name]["y"]
        y = P["y_test"]
        ref = pd.read_csv(os.path.join(R, f"deep_ensemble_{split}.csv")).set_index("adv_id").loc[parts["test"]["adv_id"]]
        print(f"{split}: re-trained deep_ensemble test MAE log {mae(P['test'].mean(0), y):.4f} "
              f"(committed results/deep_ensemble_{split}.csv: {mae(ref['y_pred'], ref['y_true']):.4f})", flush=True)
        rel.append(dict(split=split, model="deep_ensemble (frozen CLIP B/32 + PLR + identity, 5 seeds)",
                        mae_log=mae(P["test"].mean(0), y), mae_log_swapped=mae(P["swap"].mean(0), y)))
        po, ps, yx = xgb_pca(split, parts, don)
        rel.append(dict(split=split, model="xgboost_tabular_clip_pca", mae_log=mae(po, yx), mae_log_swapped=mae(ps, yx)))
        for name in ("late_fusion", "late_fusion_l14"):
            r = e2e(split, name, parts, don, device)
            if r is not None:
                rel.append(dict(split=split, model=f"{name} (end to end)", mae_log=mae(r[0], r[2]), mae_log_swapped=mae(r[1], r[2])))
        print(pd.DataFrame(rel).round(4).to_string(index=False), flush=True)
        conformal(P, split).to_csv(os.path.join(R, "tables", f"uncertainty_{split}.csv"), index=False)
    t = pd.DataFrame(rel)
    t["delta_mae_log"] = t["mae_log_swapped"] - t["mae_log"]
    t["relative_increase_pct"] = 100 * t["delta_mae_log"] / t["mae_log"]
    t.to_csv(os.path.join(R, "tables", "photo_reliance.csv"), index=False)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    for a_, split in zip(ax, SPLIT_COLS):
        s = t[t.split == split]
        a_.barh(s["model"], s["relative_increase_pct"], color=["#55A868" if "xgboost" not in m else "#C44E52" for m in s["model"]])
        a_.set(xlabel="increase in test MAE log when the photo is swapped (%)", title=f"Photo reliance ({split})")
    fig.tight_layout()
    fig.savefig(os.path.join(R, "figures", "extras_photo_reliance.png"), dpi=150)
    plt.close(fig)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
