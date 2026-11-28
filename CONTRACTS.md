# Shared contracts (owned by the coordinator)

Everything in this file is frozen. Changes go through the coordinator; never change these silently.

## Global
- Target: `y = log(price)` (natural log, price in £).
- Seed: `42` everywhere (`random`, `numpy`, `torch`).
- Python env: uv. Run with `uv run ...`. Don't add dependencies without asking the coordinator.
- Paths are relative to the repo root. `data/` is gitignored.

## 1. `data/ads_clean.parquet` (one row per advert; built by `scripts/build_splits.py` via `src/data/clean.py`)
Only ads that have ≥1 front-view image AND a valid price after outlier removal.
| column | type | notes |
|---|---|---|
| `adv_id` | str | table `Adv_ID`, e.g. `10_1$$1` (primary key) |
| `maker` | str | |
| `genmodel` | str | |
| `genmodel_id` | str | e.g. `10_1` |
| `price` | float | £ |
| `log_price` | float | `np.log(price)` |
| numeric features | float (NaN allowed) | listed in `src/data/features.py::NUMERIC_FEATURES` |
| categorical features | str (NaN allowed) | listed in `src/data/features.py::CATEGORICAL_FEATURES` |

## 2. `data/images.parquet` (one row per image)
| column | type | notes |
|---|---|---|
| `adv_id` | str | joins to `ads_clean.adv_id`; only ads present in `ads_clean` |
| `image_path` | str | relative to repo root, e.g. `data/raw/Confirmed_fronts/confirmed_fronts/Ford/2017/...jpg` |
| `image_idx` | int | the `k` from `image_{k}` |

Image filename: `{Maker}$${Genmodel}$${RegYear}$${Color}$${Genmodel_ID}$${AdvNum}$$image_{k}.jpg`
→ `adv_id = f"{Genmodel_ID}$${AdvNum}"`.

## 3. `data/splits.parquet`
Columns: `adv_id, split_by_ad, split_by_model`; values in `{"train","val","test"}`; exactly one row per ad in `ads_clean`.
- `split_by_ad`: random 70/15/15 over adverts (seed 42). One row per ad, so all photos of an ad share a split.
- `split_by_model`: 12% of `genmodel_id`s (seed 42) go entirely to `test`; the remaining ads are split
  85/15 into train/val at random (seed 42). No `genmodel_id` in test appears in train or val.
- Built once by `scripts/build_splits.py`. It refuses to overwrite an existing file unless `--force`.

## 4. Predictions CSV
- Path: `results/<model_name>_<split>.csv`, `<split>` ∈ `{by_ad, by_model}`; `<model_name>` is lowercase
  `[a-z0-9_]+` (e.g. `xgboost_tabular`, `dinov2_s_probe_ridge`). Parse with regex `^(.+)_(by_ad|by_model)\.csv$`.
- Columns exactly: `adv_id, y_true, y_pred` (log-price). One row per **test** advert of that split.
  Multi-image models average their log-price predictions per ad.
- Optional validation predictions go to `results/val/<model_name>_<split>.csv` (same format); never in the main table.

## 5. Metrics (`src/evaluate.py`)
- Log space: `mae_log`, `rmse_log`, `r2_log`.
- £ space (`exp` of both): `mae_gbp`, `rmse_gbp`, `mape` (mean |ŷ−y|/y × 100), `medape` (median APE × 100).
- Groups: overall; per `maker` (top 15 by count, others = "Other"); per price bucket of the TRUE price:
  `<5k, 5–10k, 10–20k, 20–40k, ≥40k` (£).
- Saves `results/metrics/<model_name>_<split>.json` (overall) and `..._by_maker.csv`, `..._by_bucket.csv`.

## 6. Results table (`scripts/make_results_table.py`)
Scans `results/*.csv` (top level only), evaluates each and writes `results/tables/main_table.{md,tex,csv}`:
one row per model, columns for both splits (MAE £, MAPE, RMSE £, MAE log). Row order follows the ladder list
`LADDER` in the script; unknown models go at the end, alphabetically.
