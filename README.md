<div align="center">

<img src="docs/assets/img/banner.png" alt="Front photos of used cars next to the headline result: deep ensemble 8.06 vs XGBoost 8.94 test MAPE on seen car models, 12.50 vs 16.50 on unseen car models" width="100%">

# Car price from a photo: deep fusion vs XGBoost

**How much of a used car's price can deep models recover from its photo, and does vision add anything beyond the specs?**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](pyproject.toml)
[![Data: CC BY-NC 4.0](https://img.shields.io/badge/data-CC%20BY--NC%204.0-lightgrey.svg)](#data-and-credits)
[![Live demo](https://img.shields.io/badge/live%20demo-in%20your%20browser-brightgreen.svg)](https://amirhossein-razlighi.github.io/DL_Project/demo.html)
[![Project page](https://img.shields.io/badge/project%20page-online-blue.svg)](https://amirhossein-razlighi.github.io/DL_Project/)

</div>

Graduate Deep Learning course project (team of 4). Reference to beat: **XGBoost on the listing specs**. Challenger: a deep
model that fuses a frozen CLIP photo embedding with the specs, evaluated on car models the network has seen and on car
models it has never seen.

## TL;DR

Test MAPE in %, lower is better (`results/tables/main_table.md`).

| model | seen car models (`by_ad`) | unseen car models (`by_model`) |
|---|---:|---:|
| XGBoost on specs (baseline) | 8.94 | 16.50 |
| XGBoost + CLIP photo features | 9.05 | 13.56 |
| **Deep ensemble** (ours) | **8.06** | **12.50** |
| Retrieval graph attention network (extra, [`EXTRAS.md`](EXTRAS.md)) | 7.78 | 12.33 |

- The deep ensemble beats XGBoost on both splits. Paired bootstrap of test MAE (log price), deep minus baseline, 95 % CI:
  seen vs XGBoost **-0.0081 [-0.0096, -0.0066]**; unseen vs XGBoost -0.0401 [-0.0434, -0.0371]; unseen vs XGBoost + CLIP
  -0.0117 [-0.0140, -0.0094] (`results/logs/deep_vs_xgb_bootstrap*.csv`).
- The photo matters most for new car models: the fine-tuned fusion model is closer than XGBoost on **62.4 %** of unseen-model
  test ads (47.9 % on seen).
- Photo only (no specs), mean-price baseline 82.5 %: frozen CLIP probe 20.5 % seen / 35.3 % unseen; fine-tuned CLIP B/32
  17.9 / 30.0, B/16 16.2 / 29.4, L/14 15.0 / 27.1. Photo + mileage + year: 13.2 % seen.
- End-to-end fusion (fine-tuned CLIP image tower + tabular branch): on unseen models 12.6 to 13.1 % over 4 seeds of the B/32
  version; fine-tuned CLIP L/14 + specs reaches 8.05 % on seen models.
- Grad-CAM: the fine-tuned model looks at badge, grille and headlights; the worst errors are badly cropped photos.
- Transfer: on London Airbnb listings (held-out neighbourhoods) specs-only XGBoost 30.2 % -> deep model 25.8 % MAPE, on par
  with XGBoost + CLIP features (26.5 %). See `airbnb/README.md`.

<p align="center">
<img src="results/figures/summary_seen_vs_unseen.png" alt="Seen versus unseen car models, test error by model" width="80%">
</p>

## What we did

**Data.** DVM-CAR (UK adverts): 55,147 cleaned ads, 60,527 background-removed front-view photos, 62 makers, 681 car models,
prices from GBP 995 to 135,000, target `log(price)`.

**A leak we found and fixed.** 283 photo files are shared by 652 ads (relisted cars), so a random split would leak photos
between train and test. All splits are grouped by identical photo. Two splits: `by_ad` (random, car models seen in
training) and `by_model` (82 car models held out entirely, unseen models).

**Headline model, `deep_ensemble`.** An MLP over
- PLR (periodic) embeddings of the numeric specs,
- learned embeddings of the categorical specs,
- the frozen CLIP ViT-B/32 photo embedding,
- maker and car-model identity tokens with **identity dropout** (randomly replaced by UNKNOWN during training, so for an
  unseen model the photo stands in for the missing identity),

with 5 seeds averaged in log space. Hyper-parameters are chosen on validation only; test is predicted once.

**End-to-end variants.** Fine-tuned CLIP image towers (B/32, B/16, L/14) trained jointly with a tabular branch ("late
fusion"), plus photo-only fine-tuning for the backbone-scaling study. The full ladder (ridge, LightGBM, probes, frozen
fusion, other backbones, Airbnb) is in `results/tables/main_table.md`, `NOTES.md` and `airbnb/README.md`; this README
leads with the headline and keeps the honest framing: where a model does not beat a baseline, the tables say so.

<p align="center">
<img src="docs/assets/img/gradcam.jpg" alt="Grad-CAM heat maps on front photos, concentrated on badge, grille and headlights" width="70%">
</p>

## Extras: retrieval GNN, foundation models, explainability

Added on top of the main study, with the same rules (val-only tuning, one test prediction per final model). Details, honesty notes
and commands in [`EXTRAS.md`](EXTRAS.md); slide-ready figures, GIFs and videos in [`results/presentation/`](results/presentation/README.md).

- **Retrieval-augmented graph attention network.** Each car attends over its nearest *training* cars in a learned key space and
  reads their prices, as an appraiser would look at comparables. 5-seed ensemble: **7.78 %** seen / **12.33 %** unseen. That is
  better than `deep_ensemble` on seen models (bootstrap CI excludes zero) and level on unseen models. Shuffling the neighbours'
  prices at test time pushes the error to 67 %, so the model really uses the graph. Every prediction comes with the comparable cars
  it used, and their price spread flags uncertain predictions.
- **Foundation models as appraisers.** Zero-shot CLIP (price prompts) reaches Spearman 0.72. Qwen3-VL-8B, given the photo and the
  specs, is 48–49 % MAPE: general world knowledge is 4–6× worse than the trained model. As a recogniser, Qwen3-VL names the make
  from the photo for 88.6 % of ads. Feeding its answers to the deep model did not help (a negative result, reported).
- **Explainability and robustness.** CLIP concept probes of the residuals (XGBoost under-prices cars that *look* luxurious, the
  deep model much less), photo-swap reliance, t-SNE of the learned representation, conformal prediction intervals (0.96 coverage
  at a 0.95 target on unseen models) and data-efficiency curves (deep wins from 10 % of the data on).

<p align="center">
<img src="results/presentation/figures/gnn_architecture_by_model.png" alt="Retrieval graph attention network: a query car, its retrieved training neighbours with prices and attention, and the prediction" width="95%">
</p>
<p align="center">
<img src="results/presentation/video/gnn_retrieval_by_model_car3.gif" alt="Animation: the GNN retrieves comparable training cars for an unseen car model and reads their prices" width="80%">
</p>

## Demo

Live demo, running entirely in your browser (ONNX + onnxruntime-web, weights at <https://huggingface.co/AmirHossein-razlighi/used-car-price-onnx>): <https://amirhossein-razlighi.github.io/DL_Project/demo.html>. Project page (with charts and video): <https://amirhossein-razlighi.github.io/DL_Project/>.
To run the demo app locally:
```bash
uv run python scripts/train_demo_probes.py     # once, ~1 min on CPU; writes checkpoints/demo/
uv run python demo/app.py
```
See `demo/README.md` for details.

## Setup
```bash
uv sync                                       # creates .venv (Python 3.12) with all deps
uv run python scripts/download_dvm.py         # tables + front-view images (~1 GB) into data/raw/ (MD5-checked)
uv run python scripts/build_splits.py         # builds data/ads_clean.parquet, images.parquet, splits.parquet
uv run python tests/test_splits.py            # checks the splits fingerprint (md5 in CONTRACTS.md) and photo-group leakage
```
Without uv: `pip install -r requirements.txt`. `build_splits.py` refuses to overwrite existing splits unless `--force`;
never regenerate them casually, because every result depends on the exact split. Machine used: Apple M1 Pro, 16 GB;
`--device mps` for the fine-tuning runs, everything else runs on CPU (the deep fusion grid also ran on a GPU cluster with
`--device cuda`).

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

Deep tabular fusion models (`mlp_plr_clip_id`, `deep_ensemble`, ...) come from `scripts/run_deep_fusion.py`
(`--split by_ad|by_model`, `--only <name or deep_ensemble>`, `--device cpu|cuda`; see its docstring), configured by
`configs/deep_fusion.yaml`; the other end-to-end configs (`late_fusion_b16`, `late_fusion_l14`, `late_fusion_plr_*`,
`clip_b16_finetune`, `clip_l14_finetune`) run with `src.train` exactly like the rows above. The paired bootstrap is
`scripts/deep_vs_xgb_bootstrap.py`. The extras (retrieval GNN, CLIP / VLM appraisers, explainability, uncertainty,
presentation assets) each have their command in [`EXTRAS.md`](EXTRAS.md#reproduce).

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
uv run python docs/make_assets.py               # project-page photos, Grad-CAM jpg and README banner (docs/assets/img/)
```
`make_plots.py` rebuilds the table itself, skips any model without results, and takes under a minute.
`error_analysis.py` takes `--models`, `--pair BASE IMAGE_MODEL`, `--splits`. Grad-CAM needs a fine-tuned checkpoint.

## Conventions (details in CONTRACTS.md)
- Target is `log(price in GBP)`; metrics in log space and in GBP (MAE, RMSE, MAPE, MedAPE) via `src/evaluate.py`.
- Two splits in `data/splits.parquet`: `by_ad` (random, seen car models) and `by_model` (12% of genmodels held out
  as test, so test models are unseen). Splits are grouped by identical photo.
- Predictions: `results/<model_name>_<by_ad|by_model>.csv` with columns `adv_id, y_true, y_pred` (log price), one row
  per test ad. The results table and all figures are built from these files only.

## Repo layout
```
data/          (gitignored) raw tables/images, parquet files, data/emb/ embedding cache
configs/       one YAML per experiment
src/           data, baselines, models, explain (Grad-CAM), train.py (image and fusion trainer), evaluate.py
scripts/       runnable entry points (above)
results/       prediction CSVs, tables/, figures/, logs/, metrics/, presentation/ (slide figures, GIFs, videos)
vlm/           vision-language-model experiments (separate env, own README)
airbnb/        London Airbnb transfer experiment (own README)
demo/          Gradio demo app
docs/          project web page (GitHub Pages) and make_assets.py
report/        results_summary.md (generated)
tests/         split leakage and metric tests
NOTES.md       decisions and results log        CONTRACTS.md   data and file formats
EXTRAS.md      retrieval GNN, foundation models, explainability, uncertainty
```
Further reading: [`NOTES.md`](NOTES.md) (every decision and result, including negative ones), [`CONTRACTS.md`](CONTRACTS.md),
[`airbnb/README.md`](airbnb/README.md).

## Data and credits
Car data: DVM-CAR, Deep Visual Marketing, <https://deepvisualmarketing.github.io/> (figshare article 19586296), licensed
**CC BY-NC 4.0**: non-commercial use with attribution. We use the front-view subset (`Confirmed_fronts`) joined to the ad
table. Airbnb data: Inside Airbnb, London, <https://insideairbnb.com/get-the-data/>, **CC BY 4.0**. Vision backbones: CLIP
(open_clip). Photos on the project page are shown for this non-commercial course project, credit Deep Visual Marketing.

## Team
Team of 4, graduate Deep Learning course. Roles: data (download, cleaning, splits), results and report, models
(baselines, probes, trainer, fusion), experiments and demo (ablations, error analysis, Grad-CAM, demo app).
