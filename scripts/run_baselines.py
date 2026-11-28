"""Run all tabular baselines on both splits.

    uv run python scripts/run_baselines.py [--smoke] [--results-dir DIR]
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
import yaml  # noqa: E402

from src.baselines import tabular as T  # noqa: E402
from src.data.datasets import load_tables  # noqa: E402
from src.utils import REPO_ROOT, SEED, set_seed, write_predictions  # noqa: E402

PRETTY = {"age": "Car age", "reg_year": "Registration year", "adv_year": "Advert year", "runned_miles": "Mileage",
          "engin_size": "Engine size", "engine_power": "Engine power", "annual_tax": "Annual tax",
          "average_mpg": "Average mpg", "top_speed": "Top speed", "seat_num": "Seats", "door_num": "Doors",
          "wheelbase": "Wheelbase", "height": "Height", "width": "Width", "length": "Length",
          "bodytype": "Body type", "gearbox": "Gearbox", "fuel_type": "Fuel type", "color": "Colour"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--results-dir", default=os.path.join(REPO_ROOT, "results"))
    ap.add_argument("--config", default=os.path.join(REPO_ROOT, "configs", "baselines.yaml"))
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    R = args.results_dir
    os.makedirs(os.path.join(R, "figures"), exist_ok=True)
    os.makedirs(os.path.join(R, "logs"), exist_ok=True)
    set_seed(SEED)

    if args.smoke:
        sm = cfg["smoke"]
        alphas, xg_grid, lg_grid = sm["ridge_alphas"], T.grid(sm["xgboost"]), T.grid(sm["lightgbm"])
        rounds = 10
    else:
        alphas = cfg["ridge"]["alphas"]
        xg_grid = T.grid({k: v for k, v in cfg["xgboost"].items() if k != "early_stopping_rounds"})
        lg_grid = T.grid({k: v for k, v in cfg["lightgbm"].items() if k != "early_stopping_rounds"})
        rounds = cfg["xgboost"]["early_stopping_rounds"]

    ads, _, splits = load_tables()
    tuning, summary, shap_candidates = [], [], {}

    def save(name, split, parts, p_val, p_test, params=""):
        write_predictions(parts["val"]["adv_id"], parts["val"]["log_price"], p_val, name, split, val=True, results_dir=R)
        write_predictions(parts["test"]["adv_id"], parts["test"]["log_price"], p_test, name, split, results_dir=R)
        summary.append(dict(model=name, split=split, params=params,
                            val_mae_log=T.mae(parts["val"]["log_price"], p_val),
                            test_mae_log=T.mae(parts["test"]["log_price"], p_test)))

    def tune_booster(name, split, fit, grid_, X, y):
        """Fit each config on train (early stopping on val); keep the best by val MAE log."""
        best = None
        for c in grid_:
            m = fit(X, y, c)
            score = T.mae(y["val"], m.predict(X["val"]))
            tuning.append(dict(model=name, split=split, val_mae_log=score, n_trees=T.best_iteration(m),
                               **{k: v for k, v in c.items() if k != "n_estimators"}))
            if best is None or score < best[0]:
                best = (score, c, m)
        return best

    for split in ["by_ad", "by_model"]:
        print(f"== split {split}", flush=True)
        parts = T.load_split(ads, splits, split)
        if args.smoke:
            parts["train"] = parts["train"].sample(sm["n_train"], random_state=SEED).reset_index(drop=True)
        y = {k: v["log_price"].to_numpy() for k, v in parts.items()}

        # 1. mean baseline
        t0 = time.time()
        mu = y["train"].mean()
        save("mean_baseline", split, parts, np.full(len(y["val"]), mu), np.full(len(y["test"]), mu))
        print(f"  [{split}] mean_baseline: {time.time() - t0:.1f}s", flush=True)

        # 2. ridge on the standardized one-hot features
        t0 = time.time()
        Xr, _ = T.ridge_features(parts)
        best = None
        for a in alphas:
            m = T.fit_ridge(Xr["train"], y["train"], a)
            sc = T.mae(y["val"], m.predict(Xr["val"]))
            tuning.append(dict(model="ridge_tabular", split=split, val_mae_log=sc, alpha=a))
            if best is None or sc < best[0]:
                best = (sc, a, m)
        save("ridge_tabular", split, parts, best[2].predict(Xr["val"]), best[2].predict(Xr["test"]), f"alpha={best[1]}")
        print(f"  [{split}] ridge_tabular: {time.time() - t0:.1f}s", flush=True)

        # 3. xgboost
        t0 = time.time()
        X = T.tree_features(parts)
        sc, xcfg, xm = tune_booster("xgboost_tabular", split, lambda X_, y_, c: T.fit_xgb(X_, y_, c, rounds),
                                    xg_grid, X, y)
        save("xgboost_tabular", split, parts, xm.predict(X["val"]), xm.predict(X["test"]),
             f"{xcfg} trees={T.best_iteration(xm)}")
        print(f"  [{split}] xgboost_tabular ({len(xg_grid)} configs): {time.time() - t0:.1f}s", flush=True)
        shap_candidates.setdefault(split, []).append(("xgboost_tabular", sc, xm, X["test"]))

        # 4. lightgbm
        t0 = time.time()
        sc, lcfg, lm = tune_booster("lightgbm_tabular", split, lambda X_, y_, c: T.fit_lgb(X_, y_, c, rounds),
                                    lg_grid, X, y)
        save("lightgbm_tabular", split, parts, lm.predict(X["val"]), lm.predict(X["test"]),
             f"{lcfg} trees={T.best_iteration(lm)}")
        print(f"  [{split}] lightgbm_tabular ({len(lg_grid)} configs): {time.time() - t0:.1f}s", flush=True)
        shap_candidates[split].append(("lightgbm_tabular", sc, lm, X["test"]))

        # 5. xgboost + identity (maker, genmodel_id): reference upper bound, not a like-for-like baseline.
        # Categories come from train only; unseen test models become NaN.
        t0 = time.time()
        Xi = T.tree_features(parts, use_id=True)
        m = T.fit_xgb(Xi, y, xcfg, rounds)
        tuning.append(dict(model="xgboost_tabular_id", split=split, val_mae_log=T.mae(y["val"], m.predict(Xi["val"])),
                           n_trees=T.best_iteration(m), **{k: v for k, v in xcfg.items() if k != "n_estimators"}))
        save("xgboost_tabular_id", split, parts, m.predict(Xi["val"]), m.predict(Xi["test"]),
             f"xgboost_tabular config + maker, genmodel_id; trees={T.best_iteration(m)}")
        print(f"  [{split}] xgboost_tabular_id: {time.time() - t0:.1f}s", flush=True)

    # SHAP on by_ad for the best tree model (lowest val MAE log, no identity features)
    name, _, model, Xtest = min(shap_candidates["by_ad"], key=lambda t: t[1])
    print(f"== SHAP for {name} (by_ad)", flush=True)
    idx = np.random.RandomState(SEED).choice(len(Xtest), size=min(2000, len(Xtest)), replace=False)
    Xs = Xtest.iloc[idx]
    sv = T.contributions(model, Xs)
    names = [PRETTY[c] for c in Xs.columns]
    # colour by value: categoricals use their integer code
    codes = Xs.apply(lambda s: s.cat.codes.replace(-1, np.nan) if s.dtype.name == "category" else s).to_numpy(float)
    expl = shap.Explanation(values=sv, data=codes, feature_names=names)
    plt.figure()
    shap.plots.beeswarm(expl, max_display=20, show=False)
    plt.title(f"SHAP values for log price ({name}, by_ad test sample)")
    plt.tight_layout()
    plt.savefig(os.path.join(R, "figures", "shap_summary_by_ad.png"), dpi=150)
    plt.close()
    plt.figure()
    shap.plots.bar(expl, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(os.path.join(R, "figures", "shap_bar_by_ad.png"), dpi=150)
    plt.close()
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(sv).mean(0), "model": name})
    imp.sort_values("mean_abs_shap", ascending=False).to_csv(os.path.join(R, "logs", "shap_importance_by_ad.csv"), index=False)

    pd.DataFrame(tuning).to_csv(os.path.join(R, "logs", "baselines_tuning.csv"), index=False)
    out = pd.DataFrame(summary)
    os.makedirs(os.path.join(R, "tables"), exist_ok=True)
    out.to_csv(os.path.join(R, "tables", "baselines_summary.csv"), index=False)
    print(out[["model", "split", "val_mae_log", "test_mae_log"]].to_string(index=False))


if __name__ == "__main__":
    main()
