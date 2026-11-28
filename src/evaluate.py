"""Shared evaluation for all models (see CONTRACTS.md sections 4-5).

Usage:
    uv run python -m src.evaluate results/foo_by_ad.csv [more.csv ...] [--meta data/ads_clean.parquet] [--no-save]
"""
import argparse
import json
import os
import re

import numpy as np
import pandas as pd

PRED_COLUMNS = ["adv_id", "y_true", "y_pred"]
FILENAME_RE = re.compile(r"^(.+)_(by_ad|by_model)\.csv$")
BUCKET_LABELS = ["<5k", "5-10k", "10-20k", "20-40k", ">=40k"]
BUCKET_EDGES = [5000, 10000, 20000, 40000]  # lower bound is inclusive
TOP_MAKERS = 15


def compute_metrics(y_true_log, y_pred_log) -> dict:
    """Overall metrics from log-price arrays. mape/medape are in percent."""
    yt = np.asarray(y_true_log, dtype=float)
    yp = np.asarray(y_pred_log, dtype=float)
    err = yp - yt
    pt, pp = np.exp(yt), np.exp(yp)
    ape = np.abs(pp - pt) / pt * 100
    ss_tot = np.sum((yt - yt.mean()) ** 2)
    r2 = 1 - np.sum(err ** 2) / ss_tot if ss_tot > 0 else float("nan")
    return {
        "n": int(len(yt)),
        "mae_log": float(np.mean(np.abs(err))),
        "rmse_log": float(np.sqrt(np.mean(err ** 2))),
        "r2_log": float(r2),
        "mae_gbp": float(np.mean(np.abs(pp - pt))),
        "rmse_gbp": float(np.sqrt(np.mean((pp - pt) ** 2))),
        "mape": float(np.mean(ape)),
        "medape": float(np.median(ape)),
    }


def price_bucket(price_gbp):
    """Bucket label(s) for true price(s) in GBP. Scalar in -> str, array in -> np.ndarray of str."""
    arr = np.asarray(price_gbp, dtype=float)
    labels = np.array(BUCKET_LABELS)[np.searchsorted(BUCKET_EDGES, arr, side="right")]
    return str(labels) if arr.ndim == 0 else labels


def parse_filename(path):
    """Return (model_name, split) from a predictions CSV path."""
    m = FILENAME_RE.match(os.path.basename(str(path)))
    if m is None:
        raise ValueError(f"{path}: filename must match <model>_(by_ad|by_model).csv")
    return m.group(1), m.group(2)


def validate_predictions(df, name="predictions"):
    if list(df.columns) != PRED_COLUMNS:
        raise ValueError(f"{name}: columns must be exactly {PRED_COLUMNS}, got {list(df.columns)}")
    if len(df) == 0:
        raise ValueError(f"{name}: no rows")
    vals = df[["y_true", "y_pred"]].apply(pd.to_numeric, errors="coerce")
    if not np.isfinite(vals.to_numpy(dtype=float)).all():
        raise ValueError(f"{name}: y_true/y_pred contain NaN, inf or non-numeric values")
    if df["adv_id"].isna().any():
        raise ValueError(f"{name}: adv_id contains NaN")
    if df["adv_id"].duplicated().any():
        raise ValueError(f"{name}: adv_id is not unique ({df['adv_id'].duplicated().sum()} duplicates)")


def load_predictions(path) -> pd.DataFrame:
    """Read and validate a predictions CSV (columns adv_id, y_true, y_pred)."""
    df = pd.read_csv(path, dtype={"adv_id": str})
    validate_predictions(df, str(path))
    return df


def check_against_splits(pred_df, split_name, splits_path="data/splits.parquet"):
    """Warn if the adv_ids are not exactly the test ads of `split_name`. Returns True if OK/skipped."""
    if not os.path.exists(splits_path):
        return True
    splits = pd.read_parquet(splits_path)
    col = f"split_{split_name}"
    expected = set(splits.loc[splits[col] == "test", "adv_id"].astype(str))
    got = set(pred_df["adv_id"].astype(str))
    if got == expected:
        return True
    print(f"WARNING: adv_ids do not match test ads of {col}: "
          f"{len(got - expected)} unexpected, {len(expected - got)} missing "
          f"(got {len(got)}, expected {len(expected)})")
    return False


def _group_table(df, key):
    rows = []
    for g, sub in df.groupby(key, sort=False):
        rows.append({key: g, **compute_metrics(sub["y_true"], sub["y_pred"])})
    return pd.DataFrame(rows)


def bucket_metrics(df) -> pd.DataFrame:
    d = df.assign(bucket=price_bucket(np.exp(df["y_true"].to_numpy())))
    t = _group_table(d, "bucket")
    order = {b: i for i, b in enumerate(BUCKET_LABELS)}
    return t.sort_values("bucket", key=lambda s: s.map(order)).reset_index(drop=True)


def maker_metrics(df, meta, top=TOP_MAKERS) -> pd.DataFrame:
    """Per-maker metrics: top `top` makers by count in this file, the rest pooled as 'Other'."""
    m = meta.drop_duplicates("adv_id")
    maker = pd.Series(m["maker"].to_numpy(), index=m["adv_id"].astype(str))
    d = df.assign(maker=df["adv_id"].astype(str).map(maker).fillna("Unknown"))
    keep = d["maker"].value_counts().index[:top]
    d["maker"] = d["maker"].where(d["maker"].isin(keep), "Other")
    t = _group_table(d, "maker")
    other = t["maker"] == "Other"
    return pd.concat([t[~other].sort_values("n", ascending=False), t[other]]).reset_index(drop=True)


def _load_meta(meta):
    if isinstance(meta, pd.DataFrame):
        return meta
    path = meta if meta is not None else "data/ads_clean.parquet"
    if os.path.exists(path):
        return pd.read_parquet(path, columns=["adv_id", "maker"])
    print(f"WARNING: metadata {path} not found; skipping per-maker table")
    return None


def evaluate_file(path, meta=None, out_dir="results/metrics", save=True, splits_path="data/splits.parquet") -> dict:
    """Evaluate one predictions CSV. `meta` = DataFrame, path, or None (default data/ads_clean.parquet).

    Returns {"model", "split", "overall": dict, "by_bucket": DataFrame, "by_maker": DataFrame | None}.
    """
    model, split = parse_filename(path)
    df = load_predictions(path)
    check_against_splits(df, split, splits_path)
    overall = compute_metrics(df["y_true"], df["y_pred"])
    if overall["mape"] < 1.0 or overall["r2_log"] > 0.995:
        print(f"WARNING: {model}/{split}: MAPE={overall['mape']:.2f}% R2_log={overall['r2_log']:.4f} "
              f"is suspiciously good -- check for target leakage!")
    by_bucket = bucket_metrics(df)
    meta_df = _load_meta(meta)
    by_maker = maker_metrics(df, meta_df) if meta_df is not None else None
    if save:
        os.makedirs(out_dir, exist_ok=True)
        stem = os.path.join(out_dir, f"{model}_{split}")
        with open(stem + ".json", "w") as f:
            json.dump(overall, f, indent=2)
        by_bucket.to_csv(stem + "_by_bucket.csv", index=False)
        if by_maker is not None:
            by_maker.to_csv(stem + "_by_maker.csv", index=False)
    return {"model": model, "split": split, "overall": overall, "by_bucket": by_bucket, "by_maker": by_maker}


def _print_result(res):
    print(f"\n=== {res['model']} / {res['split']} ===")
    o = res["overall"]
    print(f"n={o['n']}  MAE=£{o['mae_gbp']:,.0f}  RMSE=£{o['rmse_gbp']:,.0f}  MAPE={o['mape']:.1f}%  "
          f"MedAPE={o['medape']:.1f}%  MAE_log={o['mae_log']:.3f}  RMSE_log={o['rmse_log']:.3f}  R2_log={o['r2_log']:.3f}")
    cols = ["n", "mae_gbp", "mape", "medape", "mae_log"]
    fmt = {"mae_gbp": "{:,.0f}".format, "mape": "{:.1f}".format, "medape": "{:.1f}".format, "mae_log": "{:.3f}".format}
    print("\nBy price bucket:")
    print(res["by_bucket"].set_index("bucket")[cols].to_string(formatters=fmt))
    if res["by_maker"] is not None:
        print("\nBy maker:")
        print(res["by_maker"].set_index("maker")[cols].to_string(formatters=fmt))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--meta", default=None, help="path to ads_clean.parquet (default data/ads_clean.parquet)")
    ap.add_argument("--out-dir", default="results/metrics")
    ap.add_argument("--no-save", action="store_true")
    a = ap.parse_args(argv)
    for p in a.csvs:
        _print_result(evaluate_file(p, meta=a.meta, out_dir=a.out_dir, save=not a.no_save))


if __name__ == "__main__":
    main()
