# Demo video

Narrated demo (about 3 minutes, 1920x1080, 30 fps, H.264 + AAC) for the project website.
Output: `docs/assets/video/demo.mp4`, `poster.png`, `preview.gif`.

Every number on screen is taken from `results/` (see `results/tables/main_table.csv`); the car photos,
prices, Grad-CAM tiles and the validation curve are real project data. Scenes that are not data
(architecture diagram, split schematic, demo mock-up) carry an on-screen "ILLUSTRATION", "SCHEMATIC"
or "MOCK-UP" tag.

## Rebuild

Needs `ffmpeg`, Homebrew `espeak-ng` and the Kokoro-82M weights in the Hugging Face cache. The data
links under `data/` (`ads_clean.parquet`, `images.parquet`, `splits.parquet`, `raw`) must exist.

```bash
# 1. one-off: separate TTS environment (not part of pyproject.toml / uv.lock)
uv venv video/.venv-tts --python 3.12
VIRTUAL_ENV=video/.venv-tts uv pip install kokoro "misaki[en]" soundfile
VIRTUAL_ENV=video/.venv-tts uv pip install \
  https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

# 2. narration -> video/build/audio/*.wav + cues.json (edit video/narration.md to change the script)
OMP_NUM_THREADS=2 video/.venv-tts/bin/python video/tts.py

# 3. pick the real photos / predictions -> video/build/assets
uv run python video/prep_assets.py

# 4. render (3 worker processes) and mux the audio -> docs/assets/video/demo.mp4
uv run python video/make_video.py

# 5. poster.png and preview.gif
uv run python video/extras.py
```

Quick checks while editing scenes (no full render):

```bash
uv run python video/make_video.py --still            # one frame per scene
uv run python video/make_video.py --frame s4 31      # scene s4 at t = 31 s
```

Frames are written to `video/build/frames/`.

## Layout

| file | role |
| --- | --- |
| `narration.md` | narration text, one sentence per line, `## sN` per scene |
| `tts.py` | Kokoro-82M (`af_heart`), per-sentence synthesis; records sentence start times |
| `prep_assets.py` | selects photos, prices and held-out predictions; crops the Grad-CAM tiles |
| `draw.py` | PIL drawing helpers (anti-aliased shapes, text, photo cards, easing) |
| `scenes.py` | the eight scenes; animation beats are keyed to the narration sentence times |
| `make_video.py` | parallel render to H.264 chunks, audio mux |
| `extras.py` | poster and GIF preview |

Scene durations follow the audio length, so changing the narration re-times the video automatically
(re-run steps 2 and 4). Fonts: SF Compact if installed, otherwise Arial, otherwise DejaVu.
