# VLM experiments (separate environment)

Two uses of a vision-language model, **Qwen3-VL-8B-Instruct** (zero-shot, no fine-tuning):

1. `appraise.py`: the VLM prices the car itself, from the photo alone or from the photo + the specs as text (never the
   maker or model name). It is evaluated on 1,500 random test ads per split (seed 42) and compared with our models on the
   same ads. Output: `results/vlm/<mode>_<split>.csv`, figure `results/figures/extras_vlm_appraiser.png`.
2. `describe.py`: the VLM as a visual car recogniser. For every ad's first photo it returns
   `make | model | segment | price`, from the photo only. `scripts/build_vlm_features.py` (project env) turns these into
   frozen features for the deep model `mlp_plr_clip_vlm_id` (see `EXTRAS.md`). Output: `data/vlm/describe.parquet`.

The VLM never sees our prices, and its outputs are inputs only (no label is used to build them).

## Environment

`transformers` is not in the project's `uv.lock`, so these scripts run in their own venv. Nothing in `pyproject.toml` or
`uv.lock` changes. Put the venv and the Hugging Face cache on large scratch storage (the model is about 17 GB):

```bash
export VLM_ENV=<scratch>/venvs/vlm HF_HOME=<scratch>/hf
uv venv $VLM_ENV --python 3.12
VIRTUAL_ENV=$VLM_ENV uv pip install torch torchvision transformers accelerate pillow pandas pyarrow qwen-vl-utils huggingface_hub
$VLM_ENV/bin/hf download Qwen/Qwen3-VL-8B-Instruct          # login node (internet)
# GPU node (offline):
HF_HUB_OFFLINE=1 $VLM_ENV/bin/python vlm/appraise.py --n 1500        # about 9 ads/s on one H100
HF_HUB_OFFLINE=1 $VLM_ENV/bin/python vlm/describe.py --batch 96      # all 55k ads, resumable
```
Tested with torch 2.15 (CUDA 13.2) and transformers 5.24 on an H100.
