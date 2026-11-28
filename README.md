# car-price-mm: multimodal used-car price estimation (DVM-CAR)

How much of a used car's price can deep models recover from its photo, and does vision add anything beyond the
tabular specs? XGBoost on specs is the baseline; pretrained vision backbones and fusion models are compared against it.

## Setup
```bash
uv sync                                       # creates .venv with Python 3.12 and all deps
uv run python scripts/download_dvm.py         # tables + front-view images (~1 GB) into data/raw/
```
Without uv: `pip install -r requirements.txt`.

## Layout
- `data/` (gitignored), `configs/` one YAML per experiment, `src/data`, `src/baselines`, `src/models`, `src/explain`,
  `src/train.py`, `src/evaluate.py`, `scripts/`, `results/`, `demo/`.
- Conventions, dataset facts and decisions: see `NOTES.md`.

Reproduction commands for every results-table row will be added here.
