"""Build the main results table from results/*.csv.

Usage: uv run python -m scripts.make_results_table [--results-dir results] [--out-dir results/tables]
                                                    [--meta data/ads_clean.parquet]
(also works as: uv run python scripts/make_results_table.py)
"""
import argparse
import glob
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluate import evaluate_file  # noqa: E402

# Row order of the table; models not listed here are appended alphabetically. Edit freely.
LADDER = ["mean_baseline", "ridge_tabular", "xgboost_tabular", "lightgbm_tabular", "xgboost_tabular_id",
          "tabular_mlp_frozen", "resnet18_scratch",
          "clip_b32_probe_ridge", "clip_b32_probe_mlp", "dinov2_s_probe_ridge", "dinov2_s_probe_mlp",
          "clip_b32_finetune", "dinov2_finetune", "clip_b32_mileage_year_mlp", "dinov2_s_mileage_year_mlp",
          "clip_b32_frozen_fusion_mlp", "xgboost_tabular_clip_pca", "xgboost_tabular_dinov2_pca",
          "tabular_mlp_plr", "ft_transformer_tabular", "ft_transformer_clip", "ft_transformer_clip_id", "mlp_plr_clip_id", "mlp_plr_clipl14_id", "deep_ensemble", "deep_ensemble_l14", "late_fusion",
          "late_fusion_s1", "late_fusion_s2", "late_fusion_s3", "late_fusion_plr_b16", "late_fusion_plr_l14", "clip_b16_finetune",
          "clip_l14_finetune", "late_fusion_b16", "late_fusion_l14", "late_fusion_l14_lld", "film_fusion"]

SPLITS = ["by_ad", "by_model"]
# (metric key, header, formatter)
METRICS = [("mae_gbp", "MAE £", lambda v: f"{v:,.0f}"),
           ("mape", "MAPE %", lambda v: f"{v:.1f}"),
           ("rmse_gbp", "RMSE £", lambda v: f"{v:,.0f}"),
           ("mae_log", "MAE log", lambda v: f"{v:.3f}"),
           ("n", "n", lambda v: f"{int(v):,}")]
BEST_COLS = {"mae_gbp", "mape", "rmse_gbp", "mae_log"}  # lower is better; n is never bolded


def order_models(models):
    known = [m for m in LADDER if m in models]
    return known + sorted(set(models) - set(LADDER))


def build_table(results_dir, meta=None, metrics_dir=None):
    """Evaluate every top-level results/*.csv. Returns numeric DataFrame (index=model, cols '<split>/<metric>')."""
    metrics_dir = metrics_dir or os.path.join(results_dir, "metrics")
    rows = {}
    for path in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        try:
            res = evaluate_file(path, meta=meta, out_dir=metrics_dir)
        except ValueError as e:
            print(f"WARNING: skipping {path}: {e}")
            continue
        for key, _, _ in METRICS:
            rows.setdefault(res["model"], {})[f"{res['split']}/{key}"] = res["overall"][key]
    cols = [f"{s}/{k}" for s in SPLITS for k, _, _ in METRICS]
    df = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=cols)
    df = df.loc[order_models(list(df.index))]
    df.index.name = "model"
    return df


def _cells(df, bold):
    """Formatted string DataFrame; best (lowest) value per column wrapped via bold(str). Missing -> ''."""
    out = pd.DataFrame("", index=df.index, columns=df.columns)
    for s in SPLITS:
        for key, _, fmt in METRICS:
            col = f"{s}/{key}"
            best = df[col].min() if key in BEST_COLS and df[col].notna().any() else None
            for m, v in df[col].items():
                if pd.notna(v):
                    txt = fmt(v)
                    out.loc[m, col] = bold(txt) if best is not None and v == best else txt
    return out


def to_markdown(df):
    cells = _cells(df, lambda t: f"**{t}**")
    head = ["Model"] + [f"{s} {h}" for s in SPLITS for _, h, _ in METRICS]
    lines = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    for m, r in cells.iterrows():
        lines.append("| " + " | ".join([m] + list(r)) + " |")
    return "\n".join(lines) + "\n"


def to_latex(df):
    cells = _cells(df, lambda t: r"\textbf{" + t + "}")
    esc = lambda s: s.replace("_", r"\_").replace("%", r"\%").replace("£", r"\pounds{}")
    k = len(METRICS)
    lines = [r"\begin{tabular}{l" + "r" * (k * len(SPLITS)) + "}", r"\toprule",
             "Model & " + " & ".join(rf"\multicolumn{{{k}}}{{c}}{{{esc(s)}}}" for s in SPLITS) + r" \\",
             rf"\cmidrule(lr){{2-{k + 1}}}\cmidrule(lr){{{k + 2}-{2 * k + 1}}}",
             " & " + " & ".join(esc(h) for _ in SPLITS for _, h, _ in METRICS) + r" \\", r"\midrule"]
    for m, r in cells.iterrows():
        lines.append(" & ".join([esc(m)] + list(r)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default=None, help="default <results-dir>/tables")
    ap.add_argument("--meta", default=None)
    a = ap.parse_args(argv)
    out_dir = a.out_dir or os.path.join(a.results_dir, "tables")
    df = build_table(a.results_dir, meta=a.meta)
    if df.empty:
        print(f"No prediction CSVs found in {a.results_dir}")
        return df
    os.makedirs(out_dir, exist_ok=True)
    md = to_markdown(df)
    with open(os.path.join(out_dir, "main_table.md"), "w") as f:
        f.write(md)
    with open(os.path.join(out_dir, "main_table.tex"), "w") as f:
        f.write(to_latex(df))
    df.to_csv(os.path.join(out_dir, "main_table.csv"))
    print(md)
    return df


if __name__ == "__main__":
    main()
