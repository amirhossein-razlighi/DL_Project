"""Render the demo video.

    uv run python video/make_video.py                 # full render -> docs/assets/video/demo.mp4
    uv run python video/make_video.py --frame s4 20   # one PNG of scene s4 at t=20 s -> video/build/frames/
    uv run python video/make_video.py --still         # one frame per scene (contact sheet check)

Needs video/build/audio (run video/tts.py first) and video/build/assets (video/prep_assets.py).
Uses at most 3 worker processes with OMP_NUM_THREADS=2."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")

import json
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from draw import BG, H, W, clamp, dim  # noqa: E402
import scenes  # noqa: E402

ROOT = HERE.parent
BUILD = HERE / "build"
FPS = 30
FADE = 0.4
FFMPEG = "ffmpeg"
CUES = json.loads((BUILD / "audio" / "cues.json").read_text())
CHUNK = 300


def scene_info():
    out = []
    for name, fn in scenes.SCENES:
        D = CUES[name]["duration"]
        nfr = int(round(D * FPS))
        out.append((name, fn, nfr, [s["start"] for s in CUES[name]["sentences"]]))
    return out


def render_frame(name, fn, nfr, S, i):
    t = i / FPS
    D = nfr / FPS
    img = fn(t, D, S)
    a = min(clamp(t / FADE), clamp((D - t) / FADE))
    if a < 1:
        img = dim(img, 1 - a)
    return img


def render_chunk(args):
    si, f0, f1 = args
    name, fn, nfr, S = scene_info()[si]
    out = BUILD / "seg" / f"{name}_{f0:05d}.mp4"
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-threads", "2", "-g", "60", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(f0, f1):
        p.stdin.write(render_frame(name, fn, nfr, S, i).tobytes())
    p.stdin.close()
    p.wait()
    return str(out)


def main():
    info = scene_info()
    if "--frame" in sys.argv:
        k = sys.argv.index("--frame")
        name, t = sys.argv[k + 1], float(sys.argv[k + 2])
        (BUILD / "frames").mkdir(parents=True, exist_ok=True)
        for si, (n, fn, nfr, S) in enumerate(info):
            if n == name:
                img = render_frame(n, fn, nfr, S, min(nfr - 1, int(t * FPS)))
                p = BUILD / "frames" / f"{n}_{t:05.1f}.png"
                img.save(p)
                print(p)
        return
    if "--still" in sys.argv:
        (BUILD / "frames").mkdir(parents=True, exist_ok=True)
        for n, fn, nfr, S in info:
            img = render_frame(n, fn, nfr, S, int(nfr * 0.8))
            img.save(BUILD / "frames" / f"still_{n}.png")
        return

    t0 = time.time()
    (BUILD / "seg").mkdir(parents=True, exist_ok=True)
    for f in (BUILD / "seg").glob("*.mp4"):
        f.unlink()
    tasks = []
    for si, (n, fn, nfr, S) in enumerate(info):
        for f0 in range(0, nfr, CHUNK):
            tasks.append((si, f0, min(nfr, f0 + CHUNK)))
    print(len(tasks), "chunks,", sum(i[2] for i in info), "frames", flush=True)
    with Pool(3) as pool:
        segs = []
        for k, s in enumerate(pool.imap(render_chunk, tasks)):
            segs.append(s)
            print(f"  {k + 1}/{len(tasks)} {Path(s).name}  {time.time() - t0:.0f}s", flush=True)
    (BUILD / "concat.txt").write_text("".join(f"file '{s}'\n" for s in segs))
    # audio: concatenate the scene wavs, padded to the exact frame count of each scene
    import wave
    import numpy as np
    wav = []
    for n, fn, nfr, S in info:
        with wave.open(str(BUILD / "audio" / f"{n}.wav")) as w:
            sr = w.getframerate()
            y = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
        need = int(round(nfr / FPS * sr))
        wav.append(np.pad(y, (0, max(0, need - len(y))))[:need])
    with wave.open(str(BUILD / "narration.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(np.concatenate(wav).astype("<i2").tobytes())
    out = ROOT / "docs" / "assets" / "video" / "demo.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(BUILD / "concat.txt"),
                    "-i", str(BUILD / "narration.wav"), "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
                    "-movflags", "+faststart", "-shortest", str(out)], check=True)
    print("wrote", out, f"({time.time() - t0:.0f}s render)")


if __name__ == "__main__":
    main()
