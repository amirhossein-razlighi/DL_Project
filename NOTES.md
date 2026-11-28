# NOTES: decisions, dataset stats, results log

Source of truth for the report writer. Append new entries; don't rewrite history.

## Environment (Phase 0, 2026-11-28)
- Machine: Apple M1 Pro, 8 CPU cores, 16 GB unified memory. **No NVIDIA GPU**: use PyTorch `mps` device
  (torch 2.15, MPS available). fp16 autocast on MPS works for inference; CUDA AMP code must fall back cleanly.
- Disk: ~55 GB free before download. Front-view subset + tables use ~1.9 GB (zips + extracted).
  The full 14.6 GB image set would need ~30 GB (zip + extracted): possible but tight.
- Python 3.12 via **uv** (`pyproject.toml` + `uv.lock`). Run everything with `uv run ...`.
  `requirements.txt` is exported from the lock for teammates who don't use uv.

## Data source
Figshare article 19586296 (https://deepvisualmarketing.github.io/), downloaded by `scripts/download_dvm.py`
with MD5 checks into `data/raw/`:
| file | figshare id | size |
|---|---|---|
| tables_V2.0.zip (article version 2) | 38754867 | 198 MB |
| Confirmed_fronts.zip (front-view subset) | 34792480 | 766 MB |
| resized_DVM_v2.zip (full images, not downloaded) | 34792453 | 14.6 GB |

## Tables (data/raw/tables_V2.0/)
| table | rows | notes |
|---|---|---|
| Ad_table.csv | 268,255 | 16 cols. `Price` is a string; 1,145 rows are `"Uknown"` |
| Ad_table (extra).csv | 268,255 | **use this one**: same ads + Engine_power, Annual_Tax, Wheelbase, Height, Width, Length, Average_mpg, Top_speed. Price is float (1,145 NaN). **Column names have leading spaces** (`" Genmodel"`, `" Genmodel_ID"`): strip them |
| Image_table.csv | 1,451,784 | Image_name, Predicted_viewpoint (0/45/.../315), Quality_check |
| Basic_table.csv | 1,011 | Automaker / Genmodel ids |
| Price_table.csv | 6,333 | new-car entry price per model and year |
| Trim_table.csv | 335,562 | trims with new price, emissions, engine size |
| Sales_table.csv | 773 | UK sales per model per year 2001–2020 |

Ad table columns (extra): Maker, Genmodel, Genmodel_ID, Adv_ID, Adv_year, Adv_month, Color, Reg_year, Bodytype,
Runned_Miles, Engin_size, Gearbox, Fuel_type, Price, Engine_power, Annual_Tax, Wheelbase, Height, Width, Length,
Average_mpg, Top_speed, Seat_num, Door_num.

Parsing needed in Phase 1:
- `Runned_Miles`: string, mostly digits; 258 rows are `"1 mile"`; 1,055 missing.
- `Engin_size`: `"2.0L"` → 2.0. `Average_mpg`: `"13.7 mpg"`. `Top_speed`: `"179 mph"`. `Annual_Tax`: `" 140*"` (strip `*`).
- `Fuel_type` has near-duplicate categories (`"Hybrid  Petrol/Electric"` with double space, `"Petrol Hybrid"`, …).
- `Price`: range £100 to £9,999,999 (placeholder). 0.5% / 99.5% percentiles ≈ £550 / £139,872.
- **Leakage risk**: Price_table / Trim_table hold the *new-car* price per model/year. Very predictive and legitimate
  as a spec feature, but must be a deliberate, documented choice (decide in Phase 1).

## Image filenames and the join
Front-view files live at `data/raw/Confirmed_fronts/confirmed_fronts/<Maker>/<Year>/<name>.jpg`, name =
`{Maker}$${Genmodel}$${RegYear}$${Color}$${Genmodel_ID}$${AdvNum}$$image_{k}`.
**The 6th field is NOT the table's `Adv_ID`.** The table uses `Adv_ID = "{Genmodel_ID}$${AdvNum}"`, e.g. `10_1$$1`.
So: `adv_id = f"{genmodel_id}$${adv_num}"`.

Join check (Phase 0):
- 61,827 front images, all 7 fields parse cleanly.
- 56,249 distinct ads (1.10 images/ad on average, max 8).
- **Join rate image → ad: 100%.** Maker matches 99.997%, reg year 99.99%, colour 91.5% (table colour often missing).
- Ads with a front image: 56,249; with a price: 55,733; 717 Genmodel_IDs; 63 makers.

## Stage 1: clean data and splits (2026-11-28)
Built by `uv run python scripts/build_splits.py` (≈1 min, mostly hashing images). Cleaning funnel:
| step | ads |
|---|---|
| ads in table | 268,255 |
| with ≥1 front image (after dropping placeholder photos) | 56,200 |
| with a valid price | 55,688 |
| price within 0.5–99.5 pct (**£995 – £135,000**) | **55,147** |

Final: **55,147 ads, 60,527 images, 62 makers, 681 genmodels.**

| split | train | val | test |
|---|---|---|---|
| `split_by_ad` ads / images / genmodels | 38,603 / 42,402 / 633 | 8,272 / 9,062 / 505 | 8,272 / 9,063 / 501 |
| `split_by_model` ads / images / genmodels | 41,923 / 46,075 / 585 | 7,398 / 8,120 / 441 | 5,826 / 6,332 / **82** |

Tabular features (`src/data/features.py`), missing %:
- numeric: age 0, reg_year 0, adv_year 0, runned_miles 0.2, engin_size 1.2, engine_power 7.7, annual_tax 12.7,
  average_mpg 11.8, top_speed 12.8, seat_num 1.6, door_num 1.5, wheelbase/height/width/length 3.3
- categorical: bodytype 0.2, gearbox 0.0, fuel_type 0.1, color 8.5
- identity (opt-in only): maker, genmodel_id
- `TabularPreprocessor`: median impute + standardize, `<col>_missing` flags where train missing > 2%, one-hot
  categoricals (NaN → Unknown, <20 train ads → Other). Fit on train only. 65 dims with the by_ad train fit.

Mean-price floor (train mean of log price, a dry run that isn't saved to results/): by_ad MAPE 79.2%, MAE £10.3k;
by_model MAPE 84.7%. Evaluator works end to end on real ids.

### Leakage found and fixed: identical photos across ads
MD5 hashing showed 283 photo files shared by 652 ads. 121 of them crossed train/val/test in the first split.
- Mostly relisted cars (median price difference within a group ≈ £400), so an image model could memorize them.
- 16 files appear under different car models (e.g. one photo filed under Audi, BMW and Land Rover). These are
  placeholders, so the 140 images were dropped.
- Splits are now made over **photo groups** (union-find over shared MD5s). `tests/test_splits.py` asserts that
  no identical photo spans two splits.

## Decisions log
- 2026-11-28: Repo root = this folder (layout of `car-price-mm/`). uv for env. Front-view subset first.
- 2026-11-28: New-car price (Price_table/Trim_table) is NOT in the default features (it's a different kind of
  signal). It may be added later as one clearly labelled extra XGBoost row.
- 2026-11-28: Price outlier cutoffs are computed on all ads with images before splitting (a label-only filter,
  the same for every model).
- 2026-11-28: `adv_year` and `age` are features (time-of-sale signal). Maker/genmodel are NOT default features:
  the photo should have to find the model itself. Baselines may report a "+ identity" variant.
- 2026-11-28: Splits grouped by identical photo; placeholder photos dropped. Fingerprint in CONTRACTS.md.

## Results log
(empty)
