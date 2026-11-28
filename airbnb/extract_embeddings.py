"""Frozen CLIP embeddings (B/32 and L/14, open_clip laion2b) of the Airbnb main photos -> data/airbnb/emb/.
Reuses scripts/extract_embeddings.py (same backbones as the car project). Run on a GPU node."""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import extract_embeddings as ee  # noqa: E402
from airbnb.common import DATA, ROOT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--backbone", choices=["clip_b32", "clip_l14"], required=True)
a = ap.parse_args()
im = pd.read_parquet(os.path.join(DATA, "images.parquet")).reset_index(drop=True)
im["image_path"] = [os.path.join(ROOT, p) for p in im["image_path"]]
emb, ips = ee.embed(a.backbone, im, torch.device("cuda"), 128, 6, True)
out = os.path.join(DATA, "emb")
os.makedirs(out, exist_ok=True)
np.save(os.path.join(out, f"{a.backbone}.npy"), emb)
pd.DataFrame({"row": np.arange(len(im)), "adv_id": im["adv_id"]}).to_parquet(os.path.join(out, f"{a.backbone}_index.parquet"))
print(a.backbone, emb.shape)
