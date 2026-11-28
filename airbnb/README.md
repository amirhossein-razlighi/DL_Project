# Airbnb transfer: photo + specs nightly-price regression (London)

A short generalization experiment for the report: does the car-price pipeline (front photo + specs, ladder from XGBoost to
fine-tuned CLIP late fusion) transfer to another price-prediction problem? Everything here lives under `airbnb/`; it reuses
`src/` modules by import and changes no car-project file, contract or test.

## Data
- **Source:** Inside Airbnb, London, `listings.csv.gz` of the 2026-09-17 snapshot (https://insideairbnb.com/get-the-data/),
  licensed **CC BY 4.0**. Attribution: Inside Airbnb. Photos are each listing's `picture_url` (main photo), downloaded at
  about 10 images/s with 6 workers, a generic client User-Agent and retries.
- **Units:** the file lists prices with a `$` sign. All MAE values below are in those listed price units, not converted to GBP.
- **Target:** `y = log(nightly price)`.
- **Counts** (`data/airbnb/data_stats.json`):

| step | listings |
|---|--:|
| rows in listings.csv.gz | 91,954 |
| with a valid price and a photo URL | 59,905 |
| randomly sampled for download (seed 42) | 30,000 |
| photo downloaded and decoded | 29,487 (HTTP failures 498, decode failures 15) |
| price within 0.5-99.5 pct (34 to 1923), label-only filter before splitting | **29,192** (16,692 hosts, 33 neighbourhoods) |

## Features (`airbnb/build_data.py`)
20 numeric: accommodates, bedrooms, beds, bathrooms (parsed from `bathrooms`/`bathrooms_text`), shared-bath flag, latitude,
longitude, distance to the centre (km), minimum/maximum nights, amenities count, superhost / identity-verified /
profile-pic flags, host tenure (years), host listings count, and the three `calculated_host_listings_count*` columns;
2 categorical: room type, property type. Median imputation + standardisation + one-hot for the neural models, raw values
for XGBoost.
- **Excluded on purpose:** anything derived from price or revenue (`price`, all `price_quote_*`, `estimated_revenue_l365d`,
  `estimated_occupancy_l365d`), availability, and **all review fields** (counts and scores): not used, so no review
  documentation is needed. A test (`test_no_price_derived_features`) fails if such a column enters the feature list.
- **Neighbourhood** is deliberately not a default feature (lat/lon and distance are). XGBoost with the neighbourhood is
  reported as a reference row, like the car project's `xgboost_tabular_id`.
- Columns that are empty in this snapshot (host_since, instant_bookable, host response/acceptance rates,
  host_total_listings_count, host_response_time) are not used. `test_no_empty_features` guards against this.

## Splits (`airbnb/build_splits.py`, fingerprint `a1baf8a8aa6cbebb52afd9538d4a309d`)
Unit = group of listings sharing a **host_id** or a **byte-identical photo** (union-find; the largest group has 265 listings).
- `random`: 70/15/15 over groups (seed 42): train 20,043 / val 4,545 / test 4,604.
- `by_hood` (analogue of the car `by_model`): 4 of 33 neighbourhoods go entirely to test (Camden, Greenwich, Islington,
  Sutton) and 4 entirely to val (Croydon, Hillingdon, Southwark, Westminster), the rest is train. Unlike the car split,
  **val is also neighbourhood-disjoint**, so selection is not optimistic. A host group spanning parts keeps only its members in
  the highest-priority part (test > val > train); the rest are dropped: train 14,915 / val 4,847 / test 4,190, dropped
  5,240 (from only 929 large multi-neighbourhood hosts).
- `airbnb/tests/test_leakage.py` (7 tests): one row per listing; no host_id and no photo md5 across parts in either split;
  neighbourhood-disjoint parts; split ratios; no price-derived or empty features; fingerprint.

## Models and protocol
Same ladder as the car project. Hyper-parameters and early stopping are chosen on **val only**; test is predicted once.
`xgboost_tabular` grid: depth {6, 8} x min_child_weight {1, 5} (lr 0.05, early stopping 100). Frozen CLIP B/32 and L/14
(open_clip laion2b): photo-only MLP probe, XGBoost + 32 PCA components (fit on train only), frozen fusion MLP.
`tabular_mlp` is a plain MLP (the deep tabular branch from the car project was not plugged in). End to end:
`late_fusion_b16/l14` (CLIP image tower fine-tuned + tabular MLP, lr_backbone 1e-5, bf16, up to 10 epochs, patience 3) and
the photo-only `clip_finetune_b16/l14`. `deep_ensemble_b16` = mean of 5 seeds of `late_fusion_b16` (42, 1-4);
`deep_ensemble_mix` = mean of [deep_ensemble_b16, late_fusion_l14, both frozen fusion MLPs], members fixed in advance.
"Best deep" = the neural model that uses the specs with the lowest **val** MAE log (`airbnb/final_report.py`).

## Results (test, listed price units)
| model | random MAE | random MAPE % | random MAE log | by_hood MAE | by_hood MAPE % | by_hood MAE log |
|---|--:|--:|--:|--:|--:|--:|
| mean_baseline | 114.7 | 65.4 | 0.5614 | 116.6 | 55.1 | 0.5704 |
| xgboost_tabular | 64.8 | 28.0 | 0.281 | 66.5 | 30.2 | 0.2892 |
| xgboost_tabular_hood | 65.2 | 28.2 | 0.2822 | 72.2 | 38.3 | 0.3295 |
| tabular_mlp | 69.1 | 29.3 | 0.2964 | 67.5 | 30.9 | 0.294 |
| clip_b32_probe_mlp | 92.1 | 45.6 | 0.4229 | 90.4 | 41.2 | 0.4218 |
| clip_l14_probe_mlp | 88.5 | 44.7 | 0.4062 | 87.1 | 39.4 | 0.4027 |
| xgboost_tabular_clip_b32_pca | 63.7 | 27.5 | 0.2766 | 62.6 | 27.3 | 0.272 |
| xgboost_tabular_clip_l14_pca | 62.9 | 26.7 | 0.2714 | 61.6 | 26.5 | 0.2663 |
| clip_b32_frozen_fusion_mlp | 70.0 | 30.1 | 0.3021 | 63.9 | 27.4 | 0.2773 |
| clip_l14_frozen_fusion_mlp | 68.4 | 29.4 | 0.2973 | 63.7 | 26.9 | 0.278 |
| clip_finetune_b16 | 90.7 | 46.5 | 0.4182 | 89.0 | 40.2 | 0.4106 |
| clip_finetune_l14 | 89.2 | 44.7 | 0.4129 | 86.4 | 41.0 | 0.4044 |
| late_fusion_b16 | 67.2 | 28.5 | 0.2865 | 62.4 | 26.2 | 0.2705 |
| late_fusion_l14 | 67.8 | 29.9 | 0.2895 | 62.1 | 26.7 | 0.2679 |
| deep_ensemble_b16 | 65.3 | 27.5 | 0.2801 | 61.8 | 26.1 | 0.2657 |
| deep_ensemble_mix | 65.1 | 27.9 | 0.2808 | 60.9 | 25.7 | 0.2624 |
| late_fusion_b16_s1 | 68.3 | 30.0 | 0.2917 | 64.2 | 26.9 | 0.2763 |
| late_fusion_b16_s2 | 66.4 | 27.1 | 0.2861 | 63.2 | 25.8 | 0.2733 |
| late_fusion_b16_s3 | 68.4 | 29.6 | 0.2907 | 62.9 | 26.7 | 0.273 |
| late_fusion_b16_s4 | 66.0 | 27.0 | 0.285 | 65.4 | 29.9 | 0.2796 |

Rows `late_fusion_b16_s1..s4` are the extra ensemble members. `*_probe_mlp` and `clip_finetune_*` use the photo only.

### Paired bootstrap, best deep model (chosen on val) vs XGBoost
2000 resamples of the test listings, seed 42; diff = deep minus baseline, so **negative means the deep model is better**.

| split | best deep (by val) | baseline | MAE log deep | MAE log baseline | diff MAE log [95% CI] | diff MAPE pts [95% CI] |
|---|---|---|--:|--:|--:|--:|
| random | deep_ensemble_mix | xgboost_tabular | 0.2808 | 0.2810 | -0.0002 [-0.0049, +0.0046] | -0.16 [-0.73, +0.40] |
| random | deep_ensemble_mix | xgboost_tabular_clip_l14_pca | 0.2808 | 0.2714 | +0.0094 [+0.0058, +0.0128] | +1.21 [+0.78, +1.65] |
| by_hood | deep_ensemble_b16 | xgboost_tabular | 0.2657 | 0.2892 | -0.0235 [-0.0287, -0.0183] | -4.04 [-4.76, -3.38] |
| by_hood | deep_ensemble_b16 | xgboost_tabular_clip_l14_pca | 0.2657 | 0.2663 | -0.0006 [-0.0043, +0.0033] | -0.34 [-0.79, +0.11] |

### What this shows
- **Photo only is weak here** (MAE log 0.40 to 0.42, MAPE 40 to 47%): the main photo says little about nightly price compared
  with the specs, much less than for cars (15% photo-only MAPE for the best car model).
- **Held-out neighbourhoods:** the photo helps. Deep fusion beats specs-only XGBoost clearly (MAE log -0.0235 [-0.0287, -0.0183]),
  and the strongest tree model, XGBoost + CLIP L/14 PCA, is statistically tied with the deep ensemble (-0.0006 [-0.0043, +0.0033]).
- **Random split:** the deep ensemble only ties specs-only XGBoost (-0.0002 [-0.0049, +0.0046]) and is **worse** than XGBoost +
  CLIP L/14 PCA (+0.0094 [+0.0058, +0.0128]). Fine-tuning end to end did not make a deep model win on seen neighbourhoods.
- Single seeds except the 5-seed ensembles; one draw of held-out neighbourhoods; the end-to-end fusion models overfit fast (they
  stop early, best epoch 2 to 5 of the 5 to 8 epochs run), consistent with only 20k training photos.

## An issue found and fixed (disclosure)
The first deep runs fed unclipped standardised features. The held-out neighbourhoods contain a host with `host_listings_count`
about 158 standard deviations from the mean (train max about 32), and two `late_fusion_b16` seeds extrapolated to absurd
predictions for dozens of test listings (one seed: MAPE 489% on `by_hood`). I found this by looking at the test errors of
those seeds, so the fix was motivated by test inspection; it is a preprocessing fix, not a tuned change: all neural models now clip
standardised inputs to [-5, 5] (`ClippedPreprocessor`, the same clip the car project's deep fusion uses) and every
affected model was re-run. Trees are unaffected, so the XGBoost rows did not change. The first (unclipped) predictions are kept in
`airbnb/results/v1_unclipped/`; with them, the best deep model by val gave:

| split | deep | baseline | diff MAE log [95% CI] |
|---|---|---|--:|
| random | deep_ensemble_b16 | xgboost_tabular | +0.0010 [-0.0033, +0.0055] |
| random | deep_ensemble_b16 | xgboost_tabular_clip_l14_pca | +0.0106 [+0.0070, +0.0140] |
| by_hood | deep_ensemble_mix | xgboost_tabular | -0.0143 [-0.0209, -0.0079] |
| by_hood | deep_ensemble_mix | xgboost_tabular_clip_l14_pca | +0.0087 [+0.0038, +0.0137] |

Same conclusion on `by_hood` (deep beats specs-only XGBoost, loses to XGBoost + CLIP PCA), a slightly different one on
`random`.

## Reproduce
```bash
export AIRBNB_DIR=$PWD/data/airbnb            # default; may be a symlink to scratch storage
uv run python airbnb/prepare_data.py download  # login node (internet): listings + photos (~45 min)
uv run python airbnb/prepare_data.py build     # clean table, price filter, splits, fingerprint
uv run python airbnb/tests/test_leakage.py
# GPU node:
uv run python airbnb/extract_embeddings.py --backbone clip_b32 && uv run python airbnb/extract_embeddings.py --backbone clip_l14
uv run python airbnb/run_models.py --part xgb                    # CPU
uv run python airbnb/run_models.py --part mlp                    # GPU or CPU
airbnb/run_e2e.sh                                                # image-only and late-fusion fine-tunes (B/16, L/14)
airbnb/run_e2e_seeds.sh                                          # seeds 1-4 of late_fusion_b16 (ensemble members)
airbnb/run_v2.sh                                                 # reruns of the neural models with clipped inputs
uv run python airbnb/final_report.py                             # ensembles, best-by-val, bootstrap
uv run python airbnb/make_table.py                               # results table
```
Predictions are in `airbnb/results/<model>_<split>.csv` (`adv_id, y_true, y_pred`, log price; `val/` holds validation
predictions), logs in `airbnb/results/logs/`.


---

## Round 2: the car project's deep tabular branch on Airbnb (added after the first results were seen)

**Honesty note.** This round was requested **after** the first results above were seen (there the deep models tied specs-only
XGBoost on `random` and lost to XGBoost + CLIP PCA). It is therefore a second look, not a pre-registered experiment, and
the grid below adds more candidates that compete on val. **The selection rule is unchanged**: the best deep model is the neural
model with the lowest val MAE log, now over **all** deep models of both rounds; test is predicted once per final model.
All earlier rows and files are kept unchanged.

**What was added** (`airbnb/run_deep_tabular.py`, adapted from `scripts/run_deep_fusion.py`; the car scripts are not edited;
`src/models/tabular_deep.py` is reused through a subclass with per-column identity dropout):
- PLR or PLE embeddings of the 20 numeric features (quantile-normalised, clipped to [-5, 5], NaN -> learned "missing" vector),
  embeddings of `room_type` and `property_type`, a 3x512 MLP (dropout 0.2).
- **Identity token = neighbourhood** (the analogue of genmodel), optionally **+ host_id**; vocabularies from TRAIN only; in
  training each identity is replaced by UNKNOWN with probability `id_drop` in {0.4, 0.7}. At val/test, held-out neighbourhoods
  are UNKNOWN (share 1.00 on `by_hood`, 0.00 on `random`), and test hosts are always UNKNOWN because groups never cross splits.
  So identity can only act as a training-time regulariser here, not as a feature the model can use on test hosts.
- Models: `mlp_plr` (specs only), `mlp_plr_clip_id` (frozen CLIP B/32 token), `mlp_plr_clipl14_id` (frozen CLIP L/14 token),
  `deep_ensemble_plr` (5 seeds of the val-best config per split), `late_fusion_plr_b16` (end to end: CLIP B/16 fine-tuned + this
  branch with the val-best tabular settings; early stopping on val; `random` uses the official val, `by_hood` val is already
  neighbourhood-disjoint).
- Grid (`airbnb/deep_tabular.yaml`): numeric embedding {plr, ple} x id_drop {0.4, 0.7} x host token {off, on}, 8 configs
  for each CLIP model and 2 for `mlp_plr`. The host token is included only where val prefers it.

Val-best configs (val only):

| split | model | val-best config | val MAE log | best epoch of run |
|---|---|---|--:|--:|
| random | mlp_plr | ple | 0.3098 | 8 of 18 |
| random | mlp_plr_clip_id | ple_id70_host | 0.2982 | 4 of 14 |
| random | mlp_plr_clipl14_id | ple_id70_host | 0.2915 | 4 of 14 |
| by_hood | mlp_plr | ple | 0.2981 | 8 of 18 |
| by_hood | mlp_plr_clip_id | plr_id40 | 0.2843 | 9 of 19 |
| by_hood | mlp_plr_clipl14_id | plr_id70_host | 0.2810 | 9 of 19 |

The val-best config over all three models was `mlp_plr_clipl14_id` on both splits (ple_id70_host on `random`,
plr_id70_host on `by_hood`). The host token helped on val in both.

### Test results, new rows (listed price units)
| model | random MAE | random MAPE % | random MAE log | by_hood MAE | by_hood MAPE % | by_hood MAE log |
|---|--:|--:|--:|--:|--:|--:|
| mlp_plr | 66.4 | 28.1 | 0.288 | 66.1 | 26.9 | 0.2875 |
| mlp_plr_clip_id | 64.3 | 27.1 | 0.2749 | 63.9 | 27.4 | 0.2749 |
| mlp_plr_clipl14_id | 64.0 | 27.2 | 0.2748 | 62.6 | 25.8 | 0.2699 |
| deep_ensemble_plr | 63.4 | 27.6 | 0.2729 | 62.0 | 26.0 | 0.2672 |
| late_fusion_plr_b16 | 64.0 | 26.3 | 0.2735 | 63.7 | 27.8 | 0.2742 |
| *reference rows from the first round:* | | | | | | |
| xgboost_tabular | 64.8 | 28.0 | 0.281 | 66.5 | 30.2 | 0.2892 |
| xgboost_tabular_clip_l14_pca | 62.9 | 26.7 | 0.2714 | 61.6 | 26.5 | 0.2663 |
| deep_ensemble_b16 | 65.3 | 27.5 | 0.2801 | 61.8 | 26.1 | 0.2657 |
| deep_ensemble_mix | 65.1 | 27.9 | 0.2808 | 60.9 | 25.7 | 0.2624 |

### Best deep model by val over ALL deep models (old and new), and the paired bootstrap
Val ranking, top 5 (`airbnb/results/deep_val_ranking.csv`): `random`: deep_ensemble_plr 0.2874, mlp_plr_clipl14_id 0.2915, deep_ensemble_mix 0.2943, late_fusion_b16 0.2946, deep_ensemble_b16 0.2950; `by_hood`: mlp_plr_clipl14_id 0.2810, mlp_plr_clip_id 0.2843, deep_ensemble_b16 0.2844, deep_ensemble_plr 0.2858, deep_ensemble_mix 0.2866.
The rule picks **deep_ensemble_plr** on `random` and the single model **mlp_plr_clipl14_id** on `by_hood`.
diff = deep minus baseline, so **negative means the deep model is better**; 2000 paired resamples of the test listings, seed 42.

| split | best deep (by val, ALL deep models) | baseline | MAE log deep | MAE log baseline | diff MAE log [95% CI] | diff MAPE pts [95% CI] |
|---|---|---|--:|--:|--:|--:|
| random | deep_ensemble_plr | xgboost_tabular | 0.2729 | 0.2810 | -0.0081 [-0.0124, -0.0038] | -0.39 [-0.89, +0.11] |
| random | deep_ensemble_plr | xgboost_tabular_clip_l14_pca | 0.2729 | 0.2714 | +0.0015 [-0.0016, +0.0046] | +0.99 [+0.62, +1.34] |
| random | deep_ensemble_plr | deep_ensemble_mix | 0.2729 | 0.2808 | -0.0079 [-0.0110, -0.0046] | -0.23 [-0.64, +0.19] |
| by_hood | mlp_plr_clipl14_id | xgboost_tabular | 0.2699 | 0.2892 | -0.0193 [-0.0247, -0.0138] | -4.40 [-5.10, -3.70] |
| by_hood | mlp_plr_clipl14_id | xgboost_tabular_clip_l14_pca | 0.2699 | 0.2663 | +0.0036 [-0.0006, +0.0079] | -0.69 [-1.20, -0.19] |
| by_hood | mlp_plr_clipl14_id | deep_ensemble_b16 | 0.2699 | 0.2657 | +0.0042 [-0.0001, +0.0084] | -0.36 [-0.85, +0.13] |

### What changed relative to round 1
- `random`: the val-selected deep model now **beats specs-only XGBoost** (round 1: a tie) and is **tied with XGBoost + CLIP L/14 PCA**
  on MAE log (round 1: deep was worse). MAPE on this split is still about 1 point behind that tree model.
- `by_hood`: deep still beats specs-only XGBoost clearly and is tied with XGBoost + CLIP L/14 PCA on MAE log (the interval
  includes 0; its MAPE is lower by 0.7 points with an interval that excludes 0). The val-selected model is a single
  network, and it is **not** better than the round-1 `deep_ensemble_b16` on test.
- End-to-end fine-tuning with the better tabular branch (`late_fusion_plr_b16`) is close to the frozen-feature models on
  test but is not chosen by val on either split; the frozen-feature deep branch is the most useful addition here.
- Caveats: single seeds except the 5-seed ensembles; one draw of held-out neighbourhoods; a larger grid than round 1 competing on
  the same val set, so small val differences are noise; round 2 came after round 1's results were seen.

### Reproduce round 2
```bash
export UV_PROJECT_ENVIRONMENT=<env>          # as in the commands above
airbnb/run_deep_tabular.sh                    # grid + 5-seed ensemble on both splits (needs data/airbnb/emb/*.npy)
uv run python airbnb/train_e2e_plr.py --backbone b16 --split random    # then --split by_hood (GPU)
uv run python airbnb/final_report_plr.py      # best deep by val over all deep models + bootstrap
uv run python airbnb/make_table.py
```
