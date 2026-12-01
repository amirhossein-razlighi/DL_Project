# Presentation assets

Slide-ready figures, GIFs and videos (1280×720 MP4, H.264). Everything is rebuilt from saved outputs by
`uv run python scripts/make_presentation_assets.py` (CPU, a few minutes). The GNN visualisation data
(`data/gnn_viz_<split>.npz`) comes from `uv run python scripts/gnn_viz_export.py --split by_model|by_ad --device cuda`, which
retrains one seed of the val-selected retrieval GNN. Sample cars are chosen by fixed rules (price-stratified with a fixed seed,
or the largest effect, as stated on each asset), never by hand. Licence plates are blurred in every photo shown
(`scripts/plate_blur.py`; display only, the models never see the blurred images).

Numbers quoted on the assets are test-set numbers of the reported models (`README.md`, `EXTRAS.md`), except the GNN
animations, which show the one retrained member that produced the visualisation data.

## Suggested slide flow

| # | slide | asset |
|---|---|---|
| 1 | the task: price a used car from its photo and specs | `video/sample_predictions_by_model.mp4` (or the `.gif`) |
| 2 | results at a glance: trees vs photo-only vs deep fusion vs GNN | `figures/results_overview.png` |
| 3 | does the photo matter? same specs, another car's photo | `video/photo_swap_by_ad.mp4`, `figures/photo_swap_by_ad.png` |
| 4 | the retrieval GNN: architecture | `figures/gnn_architecture_by_model.png` |
| 5 | how it prices a car it has never seen (animated) | `video/gnn_retrieval_by_model.mp4`, `video/gnn_retrieval_by_model_car*.gif` |
| 6 | what it looked at: ego-graphs, incl. the failure case | `figures/gnn_ego_graphs_by_model.png`, one per car in `figures/ego/` |
| 7 | the whole graph it builds | `figures/gnn_graph_map_by_model.png` |
| 8 | how the graph organises itself during training (animated) | `video/gnn_training_by_model.mp4` / `.gif` |
| 9 | does it really use the graph? test-time ablations | `../figures/extras_retrieval_ablation.png` |
| 10 | when the neighbours disagree, it is less sure | `../figures/extras_gnn_uncertainty.png` |
| 11 | learned representation vs raw CLIP | `../figures/extras_latent_map_by_model.png` |
| 12 | what XGBoost misses that the deep model sees | `../figures/extras_concepts_by_model.png` |
| 13 | foundation models as appraisers (CLIP zero-shot, Qwen3-VL) | `../figures/extras_vlm_appraiser.png`, `../figures/extras_zero_shot_by_model.png` |
| 14 | how much data does deep learning need? | `../figures/extras_data_efficiency.png` |
| 15 | photo reliance of frozen vs fine-tuned models | `../figures/extras_photo_reliance.png` |
| 16 | comparable cars for seen models | `../figures/extras_retrieval_neighbours_by_ad.png`, `figures/gnn_ego_graphs_by_ad.png` |

## Files

- `figures/results_overview.png`: test MAPE of the key models on both splits (XGBoost, XGBoost + CLIP, photo-only CLIP probe
  and fine-tuned L/14, end-to-end fusion, `deep_ensemble`, `deep_ensemble_l14`, retrieval GNN).
- `figures/gnn_architecture_<split>.png`: the retrieval GNN drawn on a real test car, with its retrieved neighbours, attention
  weights and prediction.
- `figures/gnn_graph_map_<split>.png`: t-SNE of the learned keys (the space in which neighbours are retrieved). Training cars
  are coloured by price; about 1,500 test cars are linked to their 3 most-attended neighbours; showcase cars are starred.
- `figures/gnn_ego_graphs_<split>.png`, `figures/ego/gnn_ego_<split>_<i>.png`: a test car and its 8 most-attended training
  neighbours (edge width = attention, colour = price). Cars: one per price sextile among cars with |error| ≤ median, plus the
  largest error (last panel, in red).
- `figures/sample_predictions_<split>.png`: one random car per price decile (seed 0, among the 1,500 cars that also have a
  Qwen3-VL answer), with the predictions and % errors of XGBoost, `deep_ensemble`, the retrieval GNN and Qwen3-VL.
- `figures/photo_swap_<split>.png`: same specs, another test car's photo (`deep_ensemble`), for the 3 largest increases and
  decreases, plus all test cars (the prediction moves towards the photo's car).
- `video/gnn_retrieval_<split>.mp4`: for each showcase car, zoom into the learned graph, draw the edges to its neighbours,
  show the most-attended neighbours and read out the price. `_car<i>.gif`: single cars, smaller.
- `video/gnn_training_<split>.mp4` / `.gif`: the key space of 2,500 training + 600 test cars after every epoch (PCA,
  Procrustes-aligned), with the validation curve and the kNN price error of the map.
- `video/sample_predictions_<split>.mp4` / `.gif`: slideshow of the sample predictions, 3 s per car.
- `video/photo_swap_<split>.mp4`: the photo-swap examples, own photo then the other car's photo.
