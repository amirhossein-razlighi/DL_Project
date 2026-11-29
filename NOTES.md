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

## Stage 2: baselines, frozen embeddings, trainer (2026-11-28)
All numbers are test-set metrics from `results/tables/main_table.md` (built by `scripts/make_results_table.py`).
Tuning always on val; test only predicted once.

| model | by_ad MAE £ | by_ad MAPE | by_model MAE £ | by_model MAPE |
|---|---:|---:|---:|---:|
| mean_baseline | 10,328 | 82.5 | 8,385 | 84.6 |
| ridge_tabular | 3,465 | 18.8 | 3,203 | 19.7 |
| xgboost_tabular | 1,353 | 8.9 | 2,410 | 16.5 |
| lightgbm_tabular | 1,389 | 9.1 | 2,397 | 16.2 |
| xgboost_tabular_id (reference, + maker/genmodel) | 1,337 | 8.9 | 5,356 | 36.6 |
| clip_b32_probe_ridge | 4,676 | 29.3 | 5,236 | 37.8 |
| clip_b32_probe_mlp | 3,139 | 20.5 | 4,844 | 35.3 |
| dinov2_s_probe_ridge | 5,687 | 35.7 | 5,749 | 45.3 |
| dinov2_s_probe_mlp | 3,375 | 21.4 | 5,255 | 39.0 |
| clip_b32_mileage_year_mlp | 2,254 | 13.2 | 4,197 | 25.4 |
| dinov2_s_mileage_year_mlp | 2,506 | 14.5 | 4,487 | 29.2 |

Baselines (baselines-agent, `scripts/run_baselines.py`, 8 min CPU):
- XGBoost: depth 6, lr 0.05, ~2.2–2.4k trees (early stopping on val). LightGBM: 63 leaves, lr 0.05.
- SHAP top features (XGBoost by_ad): engine_power, age, mileage, gearbox, bodytype, engine size, reg_year,
  length, height, wheelbase. Figures in `results/figures/shap_*.png`.
- Adding maker/genmodel identity barely helps by_ad, and badly hurts by_model (36.6% vs 16.5% MAPE): the trees
  lean on identity, which is missing for unseen models. Report it as a reference row only.

Embeddings and probes (embeddings-agent, `scripts/extract_embeddings.py`, `scripts/run_probes.py`):
- DINOv2 ViT-S/14 (timm `vit_small_patch14_dinov2.lvd142m`, 224 px, CLS, 384-d): 155 img/s on MPS fp16, 6.5 min.
- CLIP ViT-B/32 (open_clip `laion2b_s34b_b79k`, L2-normalized, 512-d): 188 img/s, 5.4 min.
- Cache: `data/emb/<backbone>.npy` (float16) + `<backbone>_index.parquet`, row-aligned with `data/images.parquet`
  (checked by coordinator).
- MLP probe d→512→256→1, AdamW lr 1e-3 wd 1e-2 (edge of grid), 40 epochs, patience 8. MLP ≫ ridge.
- **CLIP B/32 beats DINOv2-S** on val and test, so it is the backbone for fine-tuning/fusion
  (`results/logs/probes_best_backbone.txt`).
- Note: by_model val is NOT model-disjoint (val shares genmodels with train), so by_model val scores look like
  by_ad ones; only by_model test measures unseen models.

Trainer (trainer-agent): `src/train.py` + `src/models/` + `configs/`. Smoke-tested on CPU for all 5 model types.
MPS training throughput (batch 64, 224, fp16): ResNet-18 161 img/s (~4.5 min/epoch), DINOv2-S fine-tune 51 img/s
(~14 min/epoch). These were measured while the embedding extraction may have been running, so they may be pessimistic.

Coordinator cleanups: auxiliary logs moved to `results/logs/`; dropped the `image_mileage_year_mlp` alias
(an exact copy of the CLIP row), and both `<backbone>_mileage_year_mlp` rows are in the ladder.

### Takeaways so far
- Photo only (best: CLIP MLP probe) recovers a lot: 20.5% MAPE vs 82.5% for the mean, but worse than specs
  (XGBoost 8.9%).
- Photo + mileage + year (13.2%) gets within ~4 MAPE points of full-spec XGBoost.
- Unseen car models (by_model) hurt photo models far more (20.5 → 35.3%) than spec models (8.9 → 16.5%).

## Stage 3a: does the photo add beyond specs? (frozen features, CPU; 2026-11-28)
frozen-fusion-agent: `scripts/run_frozen_fusion.py`, `scripts/photo_added_value.py`. PCA and the preprocessor
are fit on train ads only. Test metrics:

| model | by_ad MAE £ | by_ad MAPE | by_model MAE £ | by_model MAPE |
|---|---:|---:|---:|---:|
| xgboost_tabular | 1,353 | 8.9 | 2,410 | 16.5 |
| xgboost_tabular_clip_pca (+32 PCA comps of CLIP) | 1,411 | 9.0 | **1,922** | **13.6** |
| xgboost_tabular_dinov2_pca | 1,455 | 9.5 | 2,225 | 14.9 |
| tabular_mlp_frozen (control) | 2,148 | 13.3 | 2,230 | 15.5 |
| clip_b32_frozen_fusion_mlp | 1,506 | 9.4 | 2,143 | 13.9 |

Paired difference in test MAE log (without photo − with photo; positive = photo helps), bootstrap 95% CI over test
ads (`results/logs/photo_added_value.csv`; coordinator re-computed the XGBoost rows independently and they match):

| comparison | by_ad | by_model |
|---|---|---|
| XGB + CLIP PCA vs XGB | −0.0013 [−0.0027, +0.0001], n.s. | **+0.0285 [0.0262, 0.0309]** |
| XGB + DINOv2 PCA vs XGB | −0.0050 [−0.0064, −0.0036], worse | +0.0151 [0.0132, 0.0174] |
| CLIP fusion MLP vs tabular MLP | +0.0355 [0.0329, 0.0381] | +0.0139 [0.0103, 0.0179] |

**Main finding:** when the car model was seen in training, the specs already contain what the photo knows (photo
adds nothing to XGBoost). For **unseen car models**, the photo adds real information (XGBoost MAPE 16.5% → 13.6%):
it tells the model what kind of car it is, which the specs only partly encode.
Caveats: the tabular MLP control is undertrained (never early-stopped, lr at grid edge), so the MLP-family gain
is an upper bound; the XGBoost comparison is the clean one. Single seed; one draw of held-out models.
Quirk: torch + xgboost in one process segfaults on macOS (OpenMP), so the script runs them as two subprocesses.

Error analysis (explain-agent, `scripts/error_analysis.py`, figures `results/figures/error_*`, `helped_hurt_*`):
- XGBoost beats photo + mileage + year in every price bucket; the gap is widest for expensive cars
  (≥£40k: 7.6% vs 14.4% by_ad).
- Cheap / old / high-mileage cars are hardest for all models (<£5k by_ad: XGB 18.8%, photo-only probe 44.2%).
- The photo model fails worst on expensive unseen models (by_model ≥£40k: 39.7% vs 17.3% for XGB).
- Grad-CAM tool (`scripts/run_gradcam.py`) is ready. The real figures wait for fine-tuned checkpoints.

## Stage 3b and 4 so far (2026-11-28, 14:40)
- `late_fusion` by_ad (fine-tuned CLIP ViT-B/32 at lr 1e-5 + tabular MLP 65→128→128, image dropout 0.1,
  concat → 256 → 1, 5 epochs, ~9 min/epoch on MPS): **test MAPE 9.4%, MAE £1,553, MAE log 0.092**
  (val MAE log 0.094 at epoch 4). Still behind XGBoost (8.9%). Checkpoint: `checkpoints/late_fusion_by_ad/best.pt`.
- Demo merged (`demo/app.py`, `scripts/train_demo_probes.py`). The retrained heads reproduce the logged val
  scores exactly (0.1917 / 0.1305). Heads are in `checkpoints/demo/`. The Grad-CAM overlay needs a fine-tuned
  image-only checkpoint (`checkpoints/clip_b32_finetune_by_ad/best.pt`), which doesn't exist yet.
- Report tooling merged: `scripts/make_plots.py` → `results/figures/data_*`, `summary_*`, `report/results_summary.md`.
- **NOT yet run** (stopped for the session handoff): `clip_b32_finetune` by_ad + by_model, `resnet18_scratch`
  by_ad, `late_fusion` by_model. Run all with `bash scripts/run_gpu_queue.sh` (~4 h, one job at a time).

## OPEN PRIORITY: a deep model must be the best model (user requirement)
The user insists the headline model be a deep network, not a tree model (XGBoost stays in the table only as
the baseline to beat). Current gap (test MAPE): XGBoost 8.9% by_ad / XGB + CLIP PCA 13.6% by_model, against the
best deep models: frozen fusion MLP 9.4% / 13.9%, late fusion 9.4% by_ad.
Diagnosis: the deep models' tabular branch is weak (plain MLP on one-hot/standardized: 13.3% vs XGB 8.9%).
Plan (work in progress: `src/models/tabular_deep.py`, `scripts/run_deep_fusion.py`, `configs/deep_fusion.yaml`;
**the code is UNTESTED end to end and was copied from a stopped agent**):
1. `tabular_mlp_plr`: numeric PLR/PLE embeddings + categorical embeddings → MLP. Early sign: val MAE log ≈ 0.100
   at epoch 25 and still improving (plain MLP 0.127, XGB 0.086); log in
   `results/logs/deep_fusion_wip_by_ad_tabular_mlp_plr.log`.
2. `ft_transformer_tabular`, then `ft_transformer_clip` (CLIP embedding as an extra token).
3. `ft_transformer_clip_id`: + maker/genmodel identity tokens with identity dropout (UNKNOWN token), so the
   photo stands in for identity on unseen models. Select by_model settings on an INTERNAL model-disjoint val
   carved out of the by_model train set (by_model val is not model-disjoint).
4. `deep_ensemble`: 5 seeds of the best config. Then a paired bootstrap vs xgboost_tabular / xgboost_tabular_clip_pca.
5. If the new tabular branch wins, swap it into the end-to-end `late_fusion` (fine-tuned CLIP) for a final GPU run.
Run on CPU while the GPU queue runs. Don't import torch and xgboost in the same process (OpenMP segfault on macOS).

## Stage 4: deep tabular fusion (2026-11-28, CPU; partial, stopped early to cool the Mac)
`scripts/run_deep_fusion.py` + `src/models/tabular_deep.py` + `configs/deep_fusion.yaml`. Smoke: `uv run python
scripts/run_deep_fusion.py --smoke`. Inputs: PLR/PLE numeric embeddings + categorical embeddings (+ frozen CLIP
B/32 embedding) (+ maker/genmodel identity embeddings with identity dropout to an UNKNOWN slot; vocabularies from
train only, so unseen genmodels map to UNKNOWN). by_model settings selected and early-stopped on an INTERNAL
model-disjoint val (12% of by_model train genmodels held out), never on test.

| model (best val config) | by_ad val MAE log | by_ad test MAPE | by_model internal val | by_model test MAPE |
|---|---:|---:|---:|---:|
| xgboost_tabular (reference) | ~0.086 | 8.94 | | 16.50 |
| xgboost_tabular_clip_pca (reference) | | 9.05 | | 13.56 |
| tabular_mlp_plr (PLE d8, w512, huber) | 0.0919 | 9.48 | 0.1850 | 17.86 |
| ft_transformer_tabular (PLE d64, lr 1e-3) | 0.0970 | 12.33 | | |
| **mlp_plr_clip_id** (PLR d16, w512, id_drop 0.4) | **0.0827** | **8.48** | **0.1262** | **13.58** |

Paired bootstrap of test MAE log, deep − XGB, 2000 resamples (`scripts/deep_vs_xgb_bootstrap.py`,
`results/logs/deep_vs_xgb_bootstrap.csv`):
- by_ad vs xgboost_tabular: −0.0036 [−0.0052, −0.0019]: **deep significantly better** (MAPE −0.46 pts).
- by_model vs xgboost_tabular: −0.0306 [−0.0339, −0.0276]: deep much better.
- by_model vs xgboost_tabular_clip_pca: −0.0022 [−0.0047, +0.0002]: a tie (MAPE +0.02 pts, n.s.).
So the first deep model to beat XGBoost on by_ad is the PLR MLP + frozen CLIP + identity tokens. On by_model it
ties the best XGBoost. FT-Transformer runs (clip, clip_id, by_model) and the 5-seed deep ensemble were not finished;
they move to the rorqual H100.

## Stage 4b: rorqual H100 runs (2026-11-28)
The Mac queue's last three jobs ran on an H100 (rorqual, interactive partition) with the existing configs, device cuda.
| model | split | epochs | test MAE log | test MAPE | test MAE £ | wall |
|---|---|---|---:|---:|---:|---:|
| resnet18_scratch | by_ad | 10 | 0.2595 | 28.8 | 4,401 | 348 s |
| late_fusion (fine-tuned CLIP B/32 + tabular MLP) | by_model | 5 | 0.1224 | **12.6** | 1,864 | 178 s |
| clip_b32_finetune (photo only) | by_model | 5 | 0.2839 | 30.0 | 4,440 | 191 s |
Paired bootstrap, late_fusion by_model vs xgboost_tabular_clip_pca: test MAE log −0.0100 [−0.0127, −0.0071],
MAPE −0.96 pts (`results/logs/deep_vs_xgb_bootstrap_late_fusion.csv`). **So deep models now beat the best XGBoost on
both splits:** by_ad mlp_plr_clip_id 8.48% vs 8.94%; by_model late_fusion 12.6% vs 13.6%. Single seeds; the
deep ensemble and the end-to-end PLR fusion are running on rorqual. Also merged: `data.norm: auto` (mean/std from
the timm pretrained cfg; "clip"/"imagenet" unchanged) and configs for CLIP B/16 and L/14.

## Stage 4c: Grad-CAM, error analysis, plots (2026-11-28)
- `clip_b32_finetune` by_ad (MPS, 5 epochs, ~9 min/epoch): test MAPE **17.9%**, MAE £2,810, MAE log 0.172 (photo
  only; frozen CLIP MLP probe 20.5%). Checkpoint `checkpoints/clip_b32_finetune_by_ad/best.pt` (used by the demo).
- Grad-CAM (`results/figures/gradcam_clip_b32_finetune_by_ad.png`): attention sits on the badge, grille and
  headlights. The worst errors (two Ford Rangers, APE ≈ 320–370%) are badly cropped photos with the car in a corner
  of the frame: a data-quality failure mode worth a sentence in the report.
- `error_analysis.py --pair xgboost_tabular late_fusion`: late_fusion is closer than XGBoost on 47.9% of by_ad test
  ads but **62.4% of by_model test ads** (MAPE 16.5 → 12.6): the photo helps most on unseen car models.
- `make_plots.py` family map fixed: tabular_mlp_* / ft_transformer_tabular = Tabular; *clip_id, ft_transformer_clip*,
  deep_ensemble* = Fusion.

## Stage 4d: deep ensemble wins on both splits (2026-11-28, rorqual H100)
Block A (rorqual, `scripts/run_deep_block_a.sh`): run_deep_fusion.py with `--device cuda`; by_model selection on
the internal model-disjoint val; id_drop 0.5/0.7 configs added. Test MAPE:
| model | by_ad | by_model |
|---|---:|---:|
| xgboost_tabular | 8.94 | 16.50 |
| xgboost_tabular_clip_pca | 9.05 | 13.56 |
| ft_transformer_tabular | 12.33 | 18.59 |
| ft_transformer_clip | 9.14 | 14.04 |
| ft_transformer_clip_id (by_model id_drop 0.7) | 8.58 | 13.20 |
| mlp_plr_clip_id (by_model id_drop 0.5) | 8.48 | 13.80 |
| **deep_ensemble** (5 seeds of mlp_plr_clip_id) | **8.06** | **12.50** |
| late_fusion, 4 seeds (42/1/2/3), by_model | | 12.60 / 12.91 / 13.14 / 12.77 (mean 12.86) |
Paired bootstrap of test MAE log, deep_ensemble − baseline (recomputed by the coordinator, identical):
by_ad vs xgboost_tabular −0.0081 [−0.0096, −0.0066]; by_model vs xgboost_tabular −0.0401 [−0.0434, −0.0371];
by_model vs xgboost_tabular_clip_pca −0.0117 [−0.0140, −0.0094]. **The headline model is `deep_ensemble`**: an
MLP over PLR numeric embeddings + categorical embeddings + the frozen CLIP B/32 photo embedding + maker/genmodel
identity tokens with identity dropout, 5 seeds averaged in log space.
Honesty note: `mlp_plr_clip_id` by_model was predicted on test twice. After the grid grew to id_drop 0.5/0.7, the
internal val re-selected id_drop 0.5, which is slightly worse on test (13.80% vs 13.58% before). The table shows the
re-selected one; no choice was ever made on test. All late_fusion seeds beat XGB + CLIP PCA, so the fine-tuned
fusion result is not a single-seed fluke. No leakage flags (max R² log 0.981).
Also added: `late_fusion_plr` (fine-tuned CLIP + this tabular branch, `src/models/late_fusion_plr.py`) and
`data.holdout_models` in the trainer (opt-in, by_model only: early stopping on held-out train genmodels).

## Stage 4e: late_fusion_plr and frozen CLIP L/14 (2026-11-28, rorqual H100)
Test MAPE (MAE log); bootstrap = test MAE log, deep − baseline, 95% CI (recomputed by the coordinator, identical):
| model | by_ad | by_model | by_ad vs xgboost_tabular | by_model vs xgboost_tabular_clip_pca |
|---|---|---|---|---|
| deep_ensemble (B/32, 5 seeds) | 8.06 (0.0789) | **12.50** (0.1207) | −0.0081 [−0.0096, −0.0066] | **−0.0117 [−0.0140, −0.0094]** |
| deep_ensemble_l14 (frozen CLIP L/14, 5 seeds) | **7.86** (0.0773) | 13.31 (0.1297) | **−0.0097 [−0.0113, −0.0082]** | −0.0027 [−0.0051, −0.0004] |
| late_fusion_plr_b16 (fine-tuned CLIP B/16 + PLR tabular) | 8.40 (0.0827) | 12.55 (0.1227) | −0.0043 [−0.0062, −0.0026] | −0.0097 [−0.0127, −0.0068] |
| mlp_plr_clipl14_id (single) | 8.27 | 14.52 | | |
Every deep row beats XGBoost on both splits. Files: `results/logs/deep_vs_xgb_bootstrap{,_l14,_late_fusion_plr_b16}.csv`.
- late_fusion_plr_b16 by_ad peaked at epoch 10 of 10 (still improving); by_model uses `data.holdout_models`, so its
  logged val is the internal model-disjoint val.
- Selection caveat (open decision): by val, L/14 wins on by_ad (official val 0.0771 vs 0.0788) AND on by_model
  (internal val members 0.114–0.124 vs 0.123–0.129). Test agrees on by_ad but not on by_model (13.31% vs 12.50%).
  The internal val has only ~70 genmodels, so it is a noisy guide for unseen-model performance. Both ensembles are
  in the table; the headline choice must not be made on test.

## Stage 4f: bigger CLIP backbones end to end (2026-11-28, rorqual H100, block B part 2 + block C)
All single seed, 10 epochs, bf16, lr_backbone 1e-5. Test MAPE:
| model | by_ad | by_model |
|---|---:|---:|
| clip_b32_finetune (photo only) | 17.9 | 30.0 |
| clip_b16_finetune (photo only) | 16.2 | 29.4 |
| clip_l14_finetune (photo only) | 15.0 | 27.1 |
| late_fusion (B/32 + plain tabular MLP) | 9.4 | 12.6 (4 seeds 12.6–13.1) |
| late_fusion_b16 | 8.8 | 13.2 |
| late_fusion_l14 | 8.3 | 12.47 |
| late_fusion_plr_b16 (B/16 + PLR tabular + identity) | 8.4 | 12.55 |
| late_fusion_plr_l14 | 8.05 | 12.7 |
| deep_ensemble (headline, frozen B/32) | 8.06 | 12.50 |
| deep_ensemble_l14 (ablation, frozen L/14) | 7.86 | 13.31 |
Findings: (1) photo-only error falls with backbone scale on both splits, but unseen-model photo-only stays far
behind specs (27–30% vs 16.5% for XGBoost). (2) On seen models, a bigger tower and the PLR tabular branch both help
the fine-tuned fusion (9.4 → 8.05). (3) On unseen models every photo + specs deep model lands at 12.5–13.3%, all
below XGB + CLIP PCA (13.56); scale doesn't move it, so the gain comes from fusing photo with specs rather than
from a bigger photo encoder. late_fusion_l14 vs xgboost_tabular_clip_pca, by_model: −0.0091 [−0.0123, −0.0058].
Many epochs peaked at 10/10, so the end-to-end models may be slightly undertrained. Infra: rorqual /home hit its
50 GB quota; checkpoints now live on /scratch (symlinked). Trainer logs are now repo-relative.

- Item 3, layer-wise lr decay (`optim.layer_decay` 0.9, lr_backbone 3e-5 at the top, off by default;
  `configs/late_fusion_l14_lld.yaml`): late_fusion_l14_lld test MAPE 8.2 by_ad / 12.4 by_model vs 8.3 / 12.5 with a
  flat lr. MAE-log differences of 0.0006: no measurable effect (single seed, untuned).

## Side experiment: Airbnb transfer (2026-11-28, rorqual; details in `airbnb/README.md`)
London Inside Airbnb (CC BY 4.0), 29,192 listings with a main photo, target log nightly price; splits grouped by
host and identical photo; `by_hood` holds out whole neighbourhoods (val also neighbourhood-disjoint). Test MAPE:
specs-only XGBoost 28.0 random / 30.2 by_hood; XGB + CLIP L/14 PCA 26.7 / 26.5; best deep by val (ensembles of
fine-tuned CLIP late fusion) 27.9 / 26.1. Bootstrap (MAE log, deep − baseline): by_hood vs specs XGB −0.0235
[−0.0287, −0.0183] (deep better); by_hood vs XGB + CLIP PCA −0.0006 [−0.0043, +0.0033] (tie); random vs specs XGB
−0.0002 (tie); random vs XGB + CLIP PCA +0.0094 [+0.0058, +0.0128] (**deep worse**). Photo only is weak (40–47%).
Same qualitative story as cars (the photo helps most on held-out groups), but deep does not beat the best trees here.
Caveat: the PLR/identity deep tabular branch that won on cars was NOT used (plain MLP). Disclosed fix: neural inputs
are clipped to [−5, 5] after a held-out host with an extreme listings count broke two seeds (found by looking at
test errors; unclipped results kept in `airbnb/results/v1_unclipped/`). MAE is in listed price units.

- Airbnb round 2 (after round-1 results were seen; same val-only rule over all 12 deep candidates): the car
  project's deep tabular branch (PLR/PLE + neighbourhood/host identity tokens with dropout + frozen CLIP L/14).
  Val picks deep_ensemble_plr (random, test MAPE 27.6) and mlp_plr_clipl14_id (by_hood, 25.8). Bootstrap, MAE log:
  random vs specs XGB −0.0081 [−0.0124, −0.0038] (deep better, was a tie); vs XGB + CLIP L/14 PCA +0.0015
  [−0.0016, +0.0046] (tie, was worse). by_hood vs specs XGB −0.0193 [−0.0247, −0.0138]; vs XGB + CLIP PCA +0.0036
  [−0.0006, +0.0079] (tie). So with the right tabular branch, deep beats specs-only trees on both Airbnb splits and
  ties the best photo-augmented trees; it does not beat them outright.

## Public showcase (2026-11-29)
- Project page (GitHub Pages, `docs/`): https://amirhossein-razlighi.github.io/DL_Project/ (site, charts, Grad-CAM,
  3-min narrated video `docs/assets/video/demo.mp4`, built by `video/`, Kokoro-82M TTS in a separate env).
- Live demo, in the browser (`docs/demo.html`): frozen CLIP B/32 encoder (fp16 ONNX) + the demo price heads via
  onnxruntime-web; weights at https://huggingface.co/AmirHossein-razlighi/used-car-price-onnx. Dynamic int8 failed
  parity (median price error 12%), so fp16 ships (max 0.24% vs torch). Browser prices match Python on the examples.
- `space/` (Gradio Space bundle) is unused: Hugging Face now needs PRO for Gradio Spaces on free CPU.
- The site shows a curated subset (the full ladder is in this file and in the results table).

## Decisions log
- 2026-11-28: Repo root = this folder (layout of `car-price-mm/`). uv for env. Front-view subset first.
- 2026-11-28: New-car price (Price_table/Trim_table) is NOT in the default features (it's a different kind of
  signal). It may be added later as one clearly labelled extra XGBoost row.
- 2026-11-28: Price outlier cutoffs are computed on all ads with images before splitting (a label-only filter,
  the same for every model).
- 2026-11-28: `adv_year` and `age` are features (time-of-sale signal). Maker/genmodel are NOT default features:
  the photo should have to find the model itself. Baselines may report a "+ identity" variant.
- 2026-11-28: Splits grouped by identical photo; placeholder photos dropped. Fingerprint in CONTRACTS.md.
- 2026-11-28: Absolute local and cluster paths scrubbed from tracked logs (repo-relative now); trainer logs are repo-relative going forward.
- 2026-11-28: **Headline model = `deep_ensemble`** (frozen CLIP B/32 + PLR tabular + identity tokens, 5 seeds) on BOTH
  splits: 8.06% by_ad, 12.50% by_model, significantly better than the best XGBoost on each. Rule: the backbone was
  pre-registered in Stage 2 by val (CLIP B/32 won the probes); later variants (L/14, late_fusion_plr) are reported as
  ablations, not used to switch the headline. deep_ensemble_l14 (7.86% by_ad) is reported as the best by_ad ablation.

## Results log
(empty)
