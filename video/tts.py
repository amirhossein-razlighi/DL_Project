"""Synthesize narration per scene with Kokoro-82M. Run with the TTS env:
    video/.venv-tts/bin/python video/tts.py
Writes video/build/audio/<scene>.wav and video/build/audio/cues.json
(sentence start/end times in seconds, relative to scene audio start)."""
import json
import os
import re
from pathlib import Path

import numpy as np
import soundfile as sf

# espeak-ng data from Homebrew (the pip wheel ships a path that does not exist on this machine)
for _k, _v in (("ESPEAK_DATA_PATH", "/opt/homebrew/share/espeak-ng-data"),
               ("PHONEMIZER_ESPEAK_LIBRARY", "/opt/homebrew/lib/libespeak-ng.dylib")):
    if Path(_v).exists():
        os.environ.setdefault(_k, _v)

HERE = Path(__file__).resolve().parent
OUT = HERE / "build" / "audio"
OUT.mkdir(parents=True, exist_ok=True)
SR = 24000
VOICE = "af_heart"
LEAD, GAP, TAIL = 0.7, 0.35, 0.9

# pronunciation fixes (display text stays plain in narration.md)
PRON = [("DVM-CAR", "D V M car"), ("MLP", "M L P"), ("XGBoost", "X G Boost"),
        ("CLIP", "clip")]


def parse():
    scenes, cur = {}, None
    for line in (HERE / "narration.md").read_text().splitlines():
        if line.startswith("## "):
            cur = line[3:].strip()
            scenes[cur] = []
        elif line.strip() and cur:
            scenes[cur].extend(s for s in re.split(r"(?<=[.?!])\s+(?=[A-Z])", line.strip()) if s)
    return scenes


def main():
    from kokoro import KPipeline
    pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M")
    cues = {}
    for sc, sents in parse().items():
        wav = [np.zeros(int(LEAD * SR), dtype=np.float32)]
        t = LEAD
        cs = []
        for s in sents:
            txt = s
            for a, b in PRON:
                txt = txt.replace(a, b)
            parts = [np.asarray(a, dtype=np.float32) for _, _, a in pipe(txt, voice=VOICE, speed=1.0)]
            a = np.concatenate(parts)
            cs.append({"text": s, "start": t, "end": t + len(a) / SR})
            wav += [a, np.zeros(int(GAP * SR), dtype=np.float32)]
            t += len(a) / SR + GAP
        wav.append(np.zeros(int((TAIL - GAP) * SR), dtype=np.float32))
        y = np.concatenate(wav)
        sf.write(OUT / f"{sc}.wav", y, SR)
        cues[sc] = {"duration": len(y) / SR, "sentences": cs}
        print(sc, round(len(y) / SR, 1), "s", flush=True)
    (OUT / "cues.json").write_text(json.dumps(cues, indent=1))


if __name__ == "__main__":
    main()
