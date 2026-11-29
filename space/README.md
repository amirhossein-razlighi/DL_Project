# Hugging Face Space: used-car price from a photo

`scripts/build_space.py` assembles a self-contained Space folder at `space/build/` (git-ignored): the demo app
(`demo/app.py` as `app.py`), the `src/` modules it imports, the price heads (`checkpoints/demo`, ~3 MB), the fine-tuned
CLIP checkpoint used for Grad-CAM (`best.pt`, ~334 MB, stored by the Hub with LFS), the example photos,
`requirements.txt` (versions pinned from `uv.lock`, CPU torch) and a `README.md` with the Space YAML header.
No training data is needed at runtime. The bundle runs on the free CPU Basic tier (2 vCPU, 16 GB RAM).

## Build
```
uv sync
uv run python scripts/train_demo_probes.py     # only if checkpoints/demo is missing
uv run python scripts/build_space.py           # -> space/build/  (about 354 MB)
```
Needs `checkpoints/demo/` and `checkpoints/clip_b32_finetune_by_ad/{best.pt,config.yaml,preprocessor.json}`.

## Test locally
```
cd space/build
GRADIO_SERVER_PORT=7871 uv run --project ../.. python app.py
```
Then open http://127.0.0.1:7871 or call it with `gradio_client` (`/predict` takes image, mileage, year).

## Publish
Create the Space (SDK: Gradio, hardware: CPU basic, public) on huggingface.co/new-space, or:
```
hf auth login
hf repo create <user>/<space-name> --repo-type space --space-sdk gradio
hf upload <user>/<space-name> space/build . --repo-type space
```
or with the Python API:
```python
from huggingface_hub import HfApi
api = HfApi()
api.create_repo("<user>/<space-name>", repo_type="space", space_sdk="gradio", exist_ok=True)
api.upload_folder(folder_path="space/build", repo_id="<user>/<space-name>", repo_type="space")
```
The Space builds on its own: first start installs `requirements.txt` and downloads the CLIP `laion2b_s34b_b79k` weights
(~600 MB) from the Hub, so allow several minutes; later restarts use the cache. Free Spaces sleep after inactivity and
cold-start again. Rebuild and re-upload after changing `demo/app.py` or the checkpoints.

## Notes
- `gradio` is not in `requirements.txt`; Spaces installs the version named by `sdk_version` in the README header
  (taken from `uv.lock`).
- `torch==X+cpu` comes from the extra PyTorch CPU index (no CUDA libraries). `torchvision` has no `+cpu` wheel for
  that exact version, so the PyPI wheel (which has no bundled CUDA) is used.
- Dataset: DVM-CAR, CC BY-NC 4.0 (non-commercial use); the Space README states this.
