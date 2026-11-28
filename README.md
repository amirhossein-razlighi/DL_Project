# car-price-mm: multimodal used-car price estimation (DVM-CAR)

**Question.** How much of a used car's price can deep models recover from its photo, and does vision add anything
beyond the tabular specs? XGBoost on specs is the reference; pretrained vision backbones, fine-tuned models and
fusion models are compared against it, on two splits (car models seen vs unseen in training).

## Dataset
DVM-CAR (Deep Visual Marketing), <https://deepvisualmarketing.github.io/>, figshare article 19586296.
License **CC BY-NC**. We use the front-view subset (`Confirmed_fronts`) joined to the ad table:
55,147 cleaned ads with a photo and a price (see `report/results_summary.md` for the generated counts).
Dataset facts, cleaning decisions and the leakage fix (identical photos across ads) are in `NOTES.md`.

## Setup
```bash
uv sync                                       # creates .venv (Python 3.12) with all deps
uv run python scripts/download_dvm.py         # tables + front-view images (~1 GB) into data/raw/ (MD5-checked)
uv run python scripts/build_splits.py         # builds data/ads_clean.parquet, images.parquet, splits.parquet
uv run python tests/test_splits.py            # checks the splits fingerprint (md5 in CONTRACTS.md) and photo-group leakage
```
Without uv: `pip install -r requirements.txt`. `build_splits.py` refuses to overwrite existing splits unless `--force`;
never regenerate them casually, because every result depends on the exact split. Machine used: Apple M1 Pro, 16 GB;
`--device mps` for the fine-tuning runs, everything else runs on CPU.

## Layout
- `data/` (gitignored): raw tables/images, parquet files, `data/emb/` embedding cache.
- `configs/`: one YAML per experiment. `src/data`, `src/baselines`, `src/models`, `src/explain`: code.
  `src/train.py`: trainer for image and fusion models. `src/evaluate.py`: metrics.
- `scripts/`: runnable entry points (below). `results/`: prediction CSVs, `tables/`, `figures/`, `logs/`, `metrics/`.
- `report/results_summary.md`: generated summary for the report. `demo/`: demo app. `tests/`.
- `NOTES.md`: decisions and results log. `CONTRACTS.md`: data and file formats.

## Conventions (details in CONTRACTS.md)
- Target is `log(price in GBP)`; metrics in log space and in GBP (MAE, RMSE, MAPE, MedAPE) via `src/evaluate.py`.
- Two splits in `data/splits.parquet`: `by_ad` (random, seen car models) and `by_model` (12% of genmodels held out
  as test, so test models are unseen). Splits are grouped by identical photo.
- Predictions: `results/<model_name>_<by_ad|by_model>.csv` with columns `adv_id, y_true, y_pred` (log price), one row
  per test ad. The results table and all figures are built from these files only.

## Reproduce every row
Run from the repo root after the data build. Times are from `NOTES.md` where recorded; "?" = not recorded there.
Rows within one command are produced together; each command runs both splits unless noted.

| model name(s) | command | hardware / time |
|---|---|---|
| mean_baseline, ridge_tabular, xgboost_tabular, lightgbm_tabular, xgboost_tabular_id | `uv run python scripts/run_baselines.py` | CPU, 8 min (all five rows, both splits) |
| (prerequisite for probes and frozen fusion) CLIP and DINOv2 embeddings | `uv run python scripts/extract_embeddings.py --backbone all` | MPS fp16, 5.4 min (CLIP) + 6.5 min (DINOv2) |
| clip_b32_probe_{ridge,mlp}, dinov2_s_probe_{ridge,mlp}, clip_b32_mileage_year_mlp, dinov2_s_mileage_year_mlp | `uv run python scripts/run_probes.py` | CPU, ? |
| clip_b32_frozen_fusion_mlp, tabular_mlp_frozen, xgboost_tabular_clip_pca, xgboost_tabular_dinov2_pca | `uv run python scripts/run_frozen_fusion.py` | CPU, ? |
| paired photo added-value table (`results/logs/photo_added_value.csv`) | `uv run python scripts/photo_added_value.py` | CPU, seconds |
| resnet18_scratch (by_ad) | `uv run python -m src.train --config configs/resnet18_scratch.yaml --split by_ad --device mps` | MPS, ~4.5 min/epoch (NOTES), up to 15 epochs |
| resnet18_scratch (by_model, if run) | `uv run python -m src.train --config configs/resnet18_scratch.yaml --split by_model --device mps` | as above |
| clip_b32_finetune (by_ad) | `uv run python -m src.train --config configs/clip_b32_finetune.yaml --split by_ad --device mps` | MPS, ? |
| clip_b32_finetune (by_model) | `uv run python -m src.train --config configs/clip_b32_finetune.yaml --split by_model --device mps` | MPS, ? |
| late_fusion (by_ad) | `uv run python -m src.train --config configs/late_fusion.yaml --split by_ad --device mps` | MPS, ? |
| late_fusion (by_model) | `uv run python -m src.train --config configs/late_fusion.yaml --split by_model --device mps` | MPS, ? |

Notes: `run_baselines.py`, `run_probes.py`, `run_frozen_fusion.py` accept `--smoke` (tiny run, temp results dir) and
`--results-dir`; `run_frozen_fusion.py` also takes `--part all|mlp|xgb`. `src.train` takes `--smoke`,
`--override key=value ...` and `--results-dir`; checkpoints go to `checkpoints/<model_name>_<split>/`. The
`dinov2_finetune.yaml` and `film_fusion.yaml` configs exist but are not in the reported set. The row name comes from
`model_name` inside the config (check it matches the table row you expect).

## Build the table and figures
```bash
uv run python scripts/make_results_table.py     # results/tables/main_table.{md,tex,csv} from results/*.csv
uv run python scripts/make_plots.py             # results/figures/data_*.png, summary_*.png and report/results_summary.md
uv run python scripts/error_analysis.py         # results/figures/error_*, helped_hurt_*; results/logs/error_*, image_helped_*
uv run python scripts/run_gradcam.py --ckpt checkpoints/clip_b32_finetune_by_ad/best.pt --split by_ad \
    --n 16 --out results/figures/gradcam_clip_b32_finetune_by_ad.png --device cpu
```
`make_plots.py` rebuilds the table itself, skips any model without results, and takes under a minute.
`error_analysis.py` takes `--models`, `--pair BASE IMAGE_MODEL`, `--splits`. Grad-CAM needs a fine-tuned checkpoint.

## Demo
```bash
uv run python demo/app.py
```
In progress (built by a teammate); see `demo/` for its own notes once merged.

## Team roles
- **A1 Data**: download, cleaning, splits, dataset figures.
- **A2 Results & Report**: results table, plots, report and slides.
- **B1 Models**: baselines, probes, trainer and fine-tuned/fusion models.
- **B2 Experiments & Demo**: ablations, error analysis, Grad-CAM, demo app.
