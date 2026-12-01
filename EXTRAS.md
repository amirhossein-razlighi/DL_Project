# Extras: retrieval GNN, foundation models as appraisers, explainability, uncertainty

These are additions on top of the main study (`README.md`). Nothing in the main pipeline changed: the splits, `src/evaluate.py`, the
prediction format and all earlier result files are untouched. Every new model is tuned on validation only (the model-disjoint internal
validation `ival` for `by_model`) and predicts the test set once. Test MAPE in %, lower is better. `by_ad` = seen car models,
`by_model` = unseen car models.

| headline | seen (`by_ad`) | unseen (`by_model`) |
|---|---:|---:|
| XGBoost on specs (baseline) | 8.94 | 16.50 |
| XGBoost + CLIP photo features | 9.05 | 13.56 |
| `deep_ensemble` (main study) | 8.06 | 12.50 |
| **`retrieval_gnn_ensemble`** (new, 5 seeds) | **7.78** | **12.33** |
| zero-shot Qwen3-VL-8B, photo + specs (1,500 test ads) | 47.8 | 49.2 |

## 1. Retrieval-augmented graph attention network (`retrieval_gnn`)

**Idea.** A human appraiser prices a car by looking up comparable cars that have sold. We give the network the same ability. Each
ad is a node in a graph whose edges are built on the fly: a query ad attends over its k nearest *training* ads in a learned key space
and reads their prices (a TabR-style retrieval layer, i.e. one round of attention-based message passing on a learned kNN graph).

```
h_q = Encoder(specs, identity tokens, frozen CLIP photo)      # the deep-fusion encoder of the main study
k_q = W_k h_q ;  N(q) = top-k training ads by -||k_q - k_j||^2   # learned kNN graph, candidates = training ads only
a_j = softmax_j(-||k_q - k_j||^2)
m_j = W_v h_j + E_y(y_j) + T(k_q - k_j)                          # neighbour node, its PRICE, and how it differs from the query
y_hat = MLP(h_q + sum_j a_j m_j)
```

Code: `src/models/retrieval_gnn.py`, `scripts/run_retrieval_gnn.py`, config `configs/retrieval_gnn.yaml`.

**Leakage guards** (`tests/test_retrieval_gnn_leakage.py`, all pass):
- The candidate pool is the training fit set only. No validation, test or `ival` ad is ever a neighbour.
- On `by_model`, no genmodel of the test set (or of `ival`) is in the pool, so every neighbour of a test car is another car model.
- During training, each query's own ad and its whole identical-photo group are masked out of its neighbours.
- Optionally (`p_gm`), all same-genmodel neighbours are masked too, so the model learns to price from other car models, which is what
  `by_model` asks for.

**Results** (test, val-selected config, then a 5-seed ensemble of that config):

| split | chosen config (by val / ival) | single model | 5-seed ensemble | `deep_ensemble` | XGBoost |
|---|---|---:|---:|---:|---:|
| by_ad | CLIP L/14, k = 64 | 8.15 | **7.78** | 8.06 | 8.94 |
| by_model | CLIP L/14, k = 32, same-model masking 0.5, id-dropout 0.5 | 13.50 | **12.33** | 12.50 | 16.50 |

Paired bootstrap over test ads (2,000 resamples), difference in MAE(log), 95% CI (`results/logs/retrieval_gnn_bootstrap.csv`):
- by_ad, GNN ensemble − `deep_ensemble`: **−0.0021 [−0.0031, −0.0011]** (−0.28 MAPE points), significant.
- by_ad, GNN ensemble − `deep_ensemble_l14` (same CLIP L/14 photo features, no retrieval): −0.0005 [−0.0012, +0.0002] (−0.09 MAPE
  points [−0.16, −0.01]).
- by_ad, single GNN − single `mlp_plr_clipl14_id` (the same encoder with no retrieval): −0.0015 [−0.0026, −0.0004].
- by_model, GNN ensemble − `deep_ensemble`: −0.0007 [−0.0027, +0.0012], a tie.
- by_model, GNN ensemble − `deep_ensemble_l14`: **−0.0097 [−0.0113, −0.0080]**. Without retrieval, the larger CLIP L/14 features
  *hurt* on unseen models (13.31% vs 12.50%). With retrieval they help (12.33%).
- vs XGBoost: −0.0102 (by_ad) and −0.0408 (by_model). vs XGBoost + CLIP PCA on by_model: −0.0124 [−0.0147, −0.0101].

**Does it actually use the graph?** We applied test-time interventions to the trained model, with no retraining
(`scripts/retrieval_gnn_ablation.py`, figure `results/figures/extras_retrieval_ablation.png`):

| intervention | by_ad MAPE | by_model MAPE |
|---|---:|---:|
| as trained | 8.18 | 13.98 |
| neighbours' prices shuffled across the pool | 66.7 | 37.1 |
| neighbours' prices replaced by the mean | 66.1 | 36.2 |
| k random neighbours instead of the nearest | 10.26 | 14.72 |
| k = 1 / 4 / 16 at test time | 9.27 / 8.29 / 8.09 | 14.65 / 14.14 / 13.99 |

The prediction is built on the retrieved prices: removing them is catastrophic. Choosing the *right* neighbours matters a lot on seen
models (+2.1 points with random neighbours). On unseen models it matters less (+0.7), since no same-model comparables exist there.
(The retrained seed-42 model gives 13.98% on by_model against 13.50% in the tuning run. Training on a shared GPU is not bit-exact.)

<p align="center"><img src="results/figures/extras_retrieval_neighbours_by_model.png" width="95%" alt="Test cars of unseen models with the training cars they attended to"></p>

**Explainable by construction** (`scripts/plot_retrieval_neighbours.py`). Every prediction comes with the comparable training cars it
used, their prices and their attention weights. In the figure above, examples are picked by a fixed rule: one per price quartile,
plus the largest error. An unseen Maserati Ghibli retrieves a Jaguar XJ, Audi S4/A7 and BMW 7 Series at about £27k, and is predicted
at £25.6k against a true £26.9k. A Dacia Sandero Stepway retrieves Citroën C3s of the same year. The failure case is a £1,795 2006
MINI that retrieved £6–7k hatchbacks from 2003–2007. Seen-model version: `extras_retrieval_neighbours_by_ad.png`.

**Neighbour disagreement as an uncertainty signal** (`scripts/gnn_uncertainty.py`, `extras_gnn_uncertainty.png`). The
attention-weighted spread of the neighbours' prices predicts the error. Test MAE(log) rises from the lowest to the highest
dispersion quintile: 0.055 → 0.124 on by_ad and 0.109 → 0.175 on by_model (Spearman 0.25 / 0.14). Used as the scale of
split-conformal intervals (calibrated on val / `ival`, never on test), it gives about 13% narrower intervals than constant-width
ones on by_ad at the 95% level, at the same coverage (median relative width 0.40 vs 0.46, coverage 0.949 vs 0.950). On by_model both
variants slightly under-cover (0.94 at a 0.95 target), because `ival` was also used for early stopping and config selection, which
makes its errors a little optimistic.

**Honesty notes.**
- The grid was widened once after round 1 (higher learning rate, k = 16/64, CLIP L/14 nodes). Round 1 picked
  k32/lr1e-3 (by_ad, 8.01% ensemble) and same-model masking 0.5 (by_model, 12.77% ensemble). Selection always used val / `ival` only.
  The test score was seen after round 1, so the widening is a researcher degree of freedom. All rows are in
  `results/logs/retrieval_gnn_tuning.csv`.
- **Near-duplicate photos** (`scripts/near_duplicates.py`). The official splits group *byte-identical* photos. 4.9% of by_ad test
  ads still have a training photo with CLIP cosine ≥ 0.97 (0.1% at ≥ 0.99; 0.15% on by_model), e.g. a dealer relisting the same car
  with a re-encoded photo. All models do better on them. On the other 95%, the GNN ensemble is still best: MAE(log) 0.0779 vs 0.0802
  for `deep_ensemble`, 0.0785 for `deep_ensemble_l14` and 0.0883 for XGBoost. So the gain does not come from near-duplicates.

## 2. Foundation models as zero-shot appraisers

**CLIP zero-shot** (`scripts/clip_zero_shot.py`). The frozen CLIP B/32 scores each photo against 24 prompts "a photo of a car that
costs about £P". The prediction is the softmax-weighted log price. No training at all: Spearman 0.66 (by_ad) and 0.72 (by_model),
MAPE 61.8% / 57.1%. With a 2-parameter linear calibration fit on training ads: 54.5% / 46.0%. A ridge "concept bottleneck" on 20
human-readable CLIP concepts reaches 46.1% / 46.4% (`results/tables/clip_zero_shot_summary.csv`, `extras_zero_shot_*.png`).

**A vision-language model as the appraiser** (`vlm/appraise.py`, separate env, see `vlm/README.md`). Qwen3-VL-8B-Instruct is asked
for a price, from the photo alone or from the photo plus the specs as text (never the maker or model name). 1,500 random test ads per
split, every answer parsed:

| on the same 1,500 test ads | by_ad | by_model |
|---|---:|---:|
| Qwen3-VL-8B zero-shot, photo | 49.4 | 54.4 |
| Qwen3-VL-8B zero-shot, photo + specs | 47.8 | 49.2 |
| CLIP B/32 zero-shot, calibrated | 54.2 | 45.4 |
| XGBoost specs | 9.0 | 16.7 |
| XGBoost + CLIP PCA | 9.2 | 13.9 |
| `deep_ensemble` | **8.3** | **12.7** |

General world knowledge is no substitute for learning this market: the trained deep model is about 4–6× more accurate
(`extras_vlm_appraiser.png`).

**The VLM as a visual car recogniser** (`vlm/describe.py`, `scripts/vlm_recognition.py`). From the photo alone, for all 55,147 ads,
Qwen3-VL names the make correctly for **88.6%** of ads (79.3% on the by_model test, i.e. car models absent from our training data,
though not from the VLM's), the make and model for 51.6%, and its own price guess has Spearman 0.81 with the true price
(`results/tables/vlm_recognition.csv`).

**VLM outputs as extra input features** (`scripts/build_vlm_features.py`, model `mlp_plr_clip_vlm_id`). These are the CLIP text
embedding of the recognised "make model", the segment and the log of the VLM's price guess, appended to the CLIP photo embedding.
This is a **negative result**. Val-selected 5-seed ensemble `deep_ensemble_vlm`: 8.04% (by_ad, a tie with 8.06%) and 13.78%
(by_model, worse than 12.50%). The by_model config won `ival` on a lucky seed (0.1216, against 0.129–0.131 for the other four seeds).
At the single-model level the VLM features do help a little (by_model 13.46% vs 13.80%), and VLM features *instead of* the photo
embedding (`mlp_plr_vlm_id`) match it on by_model (13.44%). Our frozen CLIP + identity-dropout model already extracts what the VLM
knows. (`results/logs/vlm_features_bootstrap.csv`.) Note that the VLM brings outside knowledge of car models, so on by_model it is
not a closed-world comparison.

## 3. What the deep model learned (explainability)

**Learned representation vs raw photo embedding** (`scripts/latent_map.py`, `extras_latent_map_*.png`). t-SNE of 6,000 training ads
plus all test ads. In the frozen CLIP space, cars cluster by model and look. In the learned deep-fusion space they line up along
price. The kNN-10 price error inside the 2-D map falls from 0.229 to 0.094 (by_ad) and from 0.188 to 0.100 (by_model, test cars of
unseen models).

<p align="center"><img src="results/figures/extras_latent_map_by_model.png" width="85%" alt="t-SNE of CLIP vs learned representation"></p>

**What visual information each model misses** (`extras_concepts_*.png`, `results/tables/clip_concepts_*.csv`). We correlated 20 CLIP
concept scores of the test photos with each model's residuals on by_model:

| concept | XGBoost residual | `deep_ensemble` residual |
|---|---:|---:|
| "a luxury car" | +0.187 | +0.018 |
| "a car with large alloy wheels" | +0.139 | +0.050 |
| "a small city car" | −0.197 | −0.102 |

XGBoost systematically under-prices cars that look luxurious and over-prices small city cars. The deep model has absorbed most of
that. It is not uniform: "a vintage classic car" is −0.138 for deep against −0.046 for XGBoost.

**Photo reliance** (`scripts/photo_reliance_uncertainty.py`, `extras_photo_reliance.png`). Each test car is given the photo of a test
car of a *different* car model. Increase in test MAE(log):

| model | by_ad | by_model |
|---|---:|---:|
| `deep_ensemble` (frozen CLIP) | +112% | +60% |
| XGBoost + CLIP PCA | +115% | +57% |
| late fusion (fine-tuned CLIP B/32 / L/14) | +440% (L/14) | +150% / +226% |

The frozen-feature models use the photo about as much as XGBoost with CLIP features. The end-to-end fine-tuned models lean much
harder on the photo, which also makes them more fragile to a wrong photo. Across all by_ad test cars, the `deep_ensemble`
prediction moves towards the price of the car in the swapped photo, with slope 0.12 in log space. The largest single changes are
about ×3, e.g. the specs of a £14k Ford EcoSport shown with a Range Rover photo go from £13.1k to £40.2k
(`results/presentation/figures/photo_swap_by_ad.png`).

## 4. Data efficiency and uncertainty

**Data efficiency** (`scripts/data_efficiency.py`, `extras_data_efficiency.png`). Train on 5–100% of the training ads, fixed
hyper-parameters:
- by_ad: the deep 3-seed ensemble beats XGBoost at every size (5%: 13.0 vs 14.0; 100%: 8.12 vs 8.94).
- by_model: at 5% (about 2k ads) XGBoost is level (17.6 vs 17.7). From 10% on, deep leads, and the gap widens with data
  (100%: 12.74 vs 16.29 for XGBoost and 13.25 for XGBoost + CLIP PCA).

**Conformal intervals for `deep_ensemble`** (`results/tables/uncertainty_*.csv`, `extras_uncertainty_*.png`). Split-conformal,
calibrated on val (by_ad) / `ival` (by_model). Coverage on by_model test: 0.813 / 0.916 / 0.959 at the 0.8 / 0.9 / 0.95 targets.
A median 90% interval is about ±27% of the price on unseen models. Scaling by the 5-seed spread does *not* narrow them: the seed
spread is a weak error signal (Spearman 0.20 / 0.11). The GNN's neighbour dispersion (section 1) is the better signal.

## 5. Presentation assets

[`results/presentation/`](results/presentation/README.md) holds slide-ready material with a suggested slide order:
- the GNN architecture drawn on a real car, the learned car graph (t-SNE of the keys with retrieval edges) and ego-graphs of what
  the model attended to;
- animations (MP4 + GIF) of the GNN pricing unseen cars, and of the key space organising itself by price during training;
- sample predictions of every model on random cars per price decile, as a figure and a slideshow;
- the photo-swap counterfactual as a figure and a video.

Licence plates are blurred in every photo shown (`scripts/plate_blur.py`).

<p align="center"><img src="results/presentation/figures/gnn_ego_graphs_by_model.png" width="95%" alt="Ego-graphs of the retrieval GNN on unseen car models"></p>

## Reproduce

```bash
# retrieval GNN (one H100: about 1 h per split for the grid + 5 seeds)
uv run python scripts/run_retrieval_gnn.py --split by_ad --device cuda
uv run python scripts/run_retrieval_gnn.py --split by_model --device cuda
uv run python tests/test_retrieval_gnn_leakage.py
uv run python scripts/retrieval_gnn_ablation.py --split by_ad --device cuda      # and by_model
uv run python scripts/plot_retrieval_neighbours.py --split by_model             # and by_ad
uv run python scripts/gnn_uncertainty.py
uv run python scripts/near_duplicates.py
uv run python scripts/paired_bootstrap.py --pairs by_ad:retrieval_gnn_ensemble:deep_ensemble ... --out results/logs/retrieval_gnn_bootstrap.csv
# foundation models
uv run python scripts/clip_zero_shot.py
# VLM: separate venv, see vlm/README.md (appraise.py, describe.py), then in the project env:
uv run python scripts/vlm_recognition.py
uv run python scripts/build_vlm_features.py
uv run python scripts/run_deep_fusion.py --device cuda --split by_model --only mlp_plr_clip_vlm_id
uv run python scripts/run_deep_fusion.py --device cuda --split by_model --only deep_ensemble \
    --ens-name deep_ensemble_vlm --ens-config mlp_plr_clip_vlm_id:mlp_ple_id_d32_do3      # by_ad: mlp_plr_clip_vlm_id:mlp_id
# explainability, reliance, uncertainty, data efficiency
uv run python scripts/latent_map.py --split by_model --device cuda              # and by_ad
uv run python scripts/photo_reliance_uncertainty.py --device cuda
uv run python scripts/data_efficiency.py --device cuda
uv run python scripts/make_extras_figures.py
# presentation assets (results/presentation/)
uv run python scripts/gnn_viz_export.py --split by_model --device cuda          # and by_ad; ~40 min each on a shared H100
uv run python scripts/make_presentation_assets.py                               # CPU; needs ffmpeg for the MP4s
```
