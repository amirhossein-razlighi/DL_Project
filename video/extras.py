"""Poster PNG and short GIF preview cut from the rendered demo.mp4.
    uv run python video/extras.py"""
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "docs" / "assets" / "video"
MP4 = OUT / "demo.mp4"
cues = json.loads((HERE / "build" / "audio" / "cues.json").read_text())

starts, acc = {}, 0.0
for k, v in cues.items():
    starts[k] = acc
    acc += round(v["duration"] * 30) / 30


def ff(*a):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *a], check=True)


# poster: the title card over the mosaic
ff("-ss", f"{starts['s1'] + 4.4:.2f}", "-i", str(MP4), "-frames:v", "1", str(OUT / "poster.png"))

# preview gif: three short moments (hook, model, headline)
clips = [(starts["s1"] + 1.5, 4.5), (starts["s4"] + 9.5, 4.0), (starts["s6"] + 12.0, 5.0)]
inputs, filt = [], []
for i, (ss, d) in enumerate(clips):
    inputs += ["-ss", f"{ss:.2f}", "-t", f"{d}", "-i", str(MP4)]
    filt.append(f"[{i}:v]fps=10,scale=640:-1:flags=lanczos,setpts=PTS-STARTPTS[v{i}]")
filt.append("".join(f"[v{i}]" for i in range(len(clips))) + f"concat=n={len(clips)}:v=1:a=0,split[a][b];"
            "[a]palettegen=max_colors=96:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4")
ff(*inputs, "-filter_complex", ";".join(filt), "-loop", "0", str(OUT / "preview.gif"))
print("poster + gif written to", OUT)
