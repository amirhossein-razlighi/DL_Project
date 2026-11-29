"""Assemble a self-contained Hugging Face Space folder at space/build/.

    uv run python scripts/build_space.py [--out space/build] [--cam-ckpt-dir checkpoints/clip_b32_finetune_by_ad]

The bundle holds: app.py (a copy of demo/app.py), the src/ modules the demo imports (found by walking the imports),
checkpoints/demo (price heads), the fine-tuned CLIP checkpoint used for Grad-CAM, demo/examples, requirements.txt
(pinned to uv.lock, CPU torch) and README.md with the Space YAML header. It needs no training data at runtime.
"""
import argparse
import ast
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAM_FILES = ("best.pt", "config.yaml", "preprocessor.json")
# direct runtime dependencies of the demo (versions come from uv.lock); gradio is installed by Spaces from sdk_version
REQ_PACKAGES = ["torch", "torchvision", "open-clip-torch", "timm", "grad-cam", "opencv-python-headless", "numpy",
                "pillow", "pandas", "scikit-learn", "pyyaml", "tqdm"]


def lock_versions():
    """{package name: version} from uv.lock."""
    text = open(os.path.join(ROOT, "uv.lock"), encoding="utf-8").read()
    return {m.group(1): m.group(2) for m in re.finditer(r'^name = "([^"]+)"\nversion = "([^"]+)"', text, re.M)}


def src_closure(entry):
    """All repo files (relative paths) reachable from `entry` through `src.*` imports, incl. package __init__ files."""
    seen, queue = set(), [entry]

    def resolve(mod):
        p = mod.replace(".", "/")
        for c in (p + ".py", p + "/__init__.py"):
            if os.path.exists(os.path.join(ROOT, c)):
                return c
        return None

    while queue:
        f = queue.pop()
        if f in seen:
            continue
        seen.add(f)
        for n in ast.walk(ast.parse(open(os.path.join(ROOT, f), encoding="utf-8").read())):
            mods = []
            if isinstance(n, ast.Import):
                mods = [a.name for a in n.names]
            elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
                mods = [n.module] + [f"{n.module}.{a.name}" for a in n.names]
            for m in mods:
                if m.split(".")[0] != "src":
                    continue
                parts = m.split(".")
                for i in range(1, len(parts) + 1):  # the module itself and every parent package
                    r = resolve(".".join(parts[:i]))
                    if r:
                        queue.append(r)
    return sorted(seen - {entry})


def requirements(ver):
    lines = ["--extra-index-url https://download.pytorch.org/whl/cpu", ""]
    for p in REQ_PACKAGES:
        v = ver[p]
        lines.append(f"{p}=={v}+cpu" if p == "torch" else f"{p}=={v}")  # +cpu wheel: no CUDA libraries on a CPU Space
    return "\n".join(lines) + "\n"


README = """---
title: Used-car price from a photo
emoji: 🚗
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: {gradio}
python_version: "3.12"
app_file: app.py
pinned: false
license: cc-by-nc-4.0
short_description: Estimate a UK used-car price from a front photo
---

# Used-car price from a photo

Upload a photo of a car (best: a front view on a white background), optionally add its mileage and registration
year, and the app estimates the UK used-car price with a typical-error range. A Grad-CAM heatmap shows which parts
of the photo the fine-tuned image model looked at.

Code, training pipeline and report: <https://github.com/amirhossein-razlighi/DL_Project>

## Model
- **Price:** frozen CLIP ViT-B/32 (open_clip `laion2b_s34b_b79k`, L2-normalised image embedding) plus a small MLP head.
  - photo only: test MAPE 20.5% (split by ad);
  - photo + mileage + registration year: test MAPE 13.2%. This head is used only when **both** values are given.
- **Heatmap:** Grad-CAM of a CLIP ViT-B/32 image model fine-tuned end to end on the same data. It explains that
  model, not the frozen-CLIP price heads.
- CPU only; a request takes about a second on the free tier.

## Limitations
- The models were trained on background-removed **front-view** photos on a white background. Phone photos with a
  street behind the car, side or rear views are out of distribution and the estimate will be less reliable.
- Data are UK adverts (mostly 2018; registration years 2000-2018); prices are 2018 pounds. Mileage is clipped to
  0-300,000 and year to 2000-2018.
- The typical error is measured on held-out adverts of car models seen in training. For car models never seen in
  training it is much worse (35% photo only, 25% with mileage and year).
- This is a course project, not a valuation tool.

## Data credit
Trained on the DVM-CAR dataset (Deep Visual Marketing, <https://deepvisualmarketing.github.io/>), released under
CC BY-NC 4.0. Use of this demo and of the derived models is non-commercial only. The example photos are from the
dataset.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "space", "build"))
    ap.add_argument("--cam-ckpt-dir", default=os.path.join(ROOT, "checkpoints", "clip_b32_finetune_by_ad"))
    ap.add_argument("--probe-dir", default=os.path.join(ROOT, "checkpoints", "demo"))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    ver = lock_versions()

    for f in CAM_FILES:
        if not os.path.exists(os.path.join(a.cam_ckpt_dir, f)):
            sys.exit(f"missing {os.path.join(a.cam_ckpt_dir, f)}")
    probes = sorted(os.listdir(a.probe_dir))
    if not any(p.endswith(".pt") for p in probes):
        sys.exit(f"no price heads in {a.probe_dir}; run scripts/train_demo_probes.py first")

    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(out)

    shutil.copy2(os.path.join(ROOT, "demo", "app.py"), os.path.join(out, "app.py"))
    for rel in src_closure("demo/app.py"):
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(os.path.join(ROOT, rel), dst)
    for name in probes:  # price heads (small): checkpoints/demo/*
        os.makedirs(os.path.join(out, "checkpoints", "demo"), exist_ok=True)
        shutil.copy2(os.path.join(a.probe_dir, name), os.path.join(out, "checkpoints", "demo", name))
    cam_dst = os.path.join(out, "checkpoints", "clip_b32_finetune_by_ad")
    os.makedirs(cam_dst)
    for f in CAM_FILES:
        shutil.copy2(os.path.join(a.cam_ckpt_dir, f), os.path.join(cam_dst, f))  # follows symlinks
    shutil.copytree(os.path.join(ROOT, "demo", "examples"), os.path.join(out, "demo", "examples"))

    open(os.path.join(out, "requirements.txt"), "w").write(requirements(ver))
    open(os.path.join(out, "README.md"), "w", encoding="utf-8").write(README.format(gradio=ver["gradio"]))

    total = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(out) for f in fs)
    print(f"built {os.path.relpath(out, ROOT)}: {total / 1e6:.1f} MB")
    for d, _, fs in sorted(os.walk(out)):
        for f in sorted(fs):
            print(f"  {os.path.relpath(os.path.join(d, f), out)}")


if __name__ == "__main__":
    main()
