# Demo: car price from a photo

Upload a car photo (optionally mileage and registration year) and get a predicted UK used-car price plus a Grad-CAM
overlay showing what the model looked at.

## Run
```
uv sync
uv run python scripts/train_demo_probes.py          # once, ~1 min on CPU; writes checkpoints/demo/
uv run python demo/app.py [--cam-ckpt PATH] [--port 7860] [--share]
```
CPU only. Startup is a few seconds (CLIP weights come from the open_clip cache; first run downloads them);
a request takes about 0.15 s.

## Models
- **Price** (frozen CLIP ViT-B/32, open_clip `laion2b_s34b_b79k`, L2-normalised embedding, plus a small MLP head):
  - photo only: `clip_b32_probe_mlp`, test MAPE 20.5% (split by ad);
  - photo + mileage + registration year: `clip_b32_mileage_year_mlp`, test MAPE 13.2%.
  The mileage/year head is used only when **both** are given; with one of them the photo-only head is used (the UI says so).
  `scripts/train_demo_probes.py` re-trains both on the `split_by_ad` train ads (lr 1e-3, wd 1e-2, early stopping on val);
  it reproduces the logged val MAE (0.1917 and 0.1305) and test MAPE.
- **Grad-CAM**: from the fine-tuned CLIP ViT-B/32 image model, `--cam-ckpt`
  (default `checkpoints/clip_b32_finetune_by_ad/best.pt`). If it is missing, the app falls back to any other image-only
  checkpoint in `checkpoints/`, else shows no overlay (prices still work). When a real fine-tuned checkpoint is loaded,
  its own image-only price is also shown, labelled as a comparison. The heatmap explains the fine-tuned model, not the
  frozen-CLIP price heads.

## Limitations
- Data: DVM-CAR, UK adverts (mostly 2018; registration years 2000-2018; prices are 2018 pounds).
- Training photos are background-removed front views on white. Phone photos with a background, side or rear views are out
  of distribution (non-square uploads are padded with white, RGBA is composited on white).
- The "typical error" is the test MAPE of the model on held-out ads of seen car models; for unseen models it is much worse
  (35% photo only, 25% with mileage/year). Mileage is clipped to 0-300,000 and year to 2000-2018.

## Example photos (`demo/examples/`, from the test split; true price from the advert)
| file | car | mileage | true price |
|---|---|---:|---:|
| audi_a4-cabriolet_2007.jpg | Audi A4 Cabriolet 2007 | 104,000 | £3,275 |
| seat_mii_2014.jpg | SEAT Mii 2014 | 14,000 | £5,950 |
| bmw_x1_2013.jpg | BMW X1 2013 | 70,000 | £11,399 |
| audi_q3_2014.jpg | Audi Q3 2014 | 54,245 | £15,000 |
| bmw_m4_2016.jpg | BMW M4 2016 | 46,293 | £37,491 |
| maserati_granturismo_2016.jpg | Maserati Granturismo 2016 | 10,222 | £71,950 |
