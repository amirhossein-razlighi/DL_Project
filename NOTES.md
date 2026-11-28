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

## Decisions log
- 2026-11-28: Repo root = this folder (layout of `car-price-mm/`). uv for env. Front-view subset first.

## Results log
(empty)
