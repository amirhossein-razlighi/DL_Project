"""Turn the VLM's photo-only car recognition (data/vlm/describe.parquet, from vlm/describe.py) into frozen features.

    uv run python scripts/build_vlm_features.py

Per image row (aligned with data/emb/clip_b32_index.parquet), the ad-level VLM outputs are encoded as:
  - CLIP B/32 TEXT embedding of "a photo of a {make} {model}" (L2-normalised; same space as the CLIP image embedding),
  - one-hot of the VLM's segment (budget / mainstream / premium / luxury / sports; anything else = all zeros, since a
    near-constant column would explode under the per-dimension standardisation of the deep model),
  - log of the VLM's photo-only price guess (NaN -> 0) and a parsed flag.
Writes data/emb/clip_b32_vlm.npy (= [CLIP image | VLM features]) and data/emb/vlm_only.npy (= VLM features only), with the
same index as clip_b32. These are frozen inputs; no label is used. The VLM saw only the photo (zero-shot).
"""
import os
import shutil
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EMB = os.path.join(ROOT, "data", "emb")
SEG = ["budget", "mainstream", "premium", "luxury", "sports"]  # anything else (e.g. "unknown", 1 ad) = all zeros


def main():
    import open_clip
    d = pd.read_parquet(os.path.join(ROOT, "data", "vlm", "describe.parquet"))
    idx = pd.read_parquet(os.path.join(EMB, "clip_b32_index.parquet"))
    img = np.load(os.path.join(EMB, "clip_b32.npy")).astype(np.float32)
    missing = set(idx["adv_id"]) - set(d["adv_id"])
    assert not missing, f"{len(missing)} ads have no VLM description yet"
    d = d.drop_duplicates("adv_id").set_index("adv_id")
    names = (d["make"].fillna("").str.strip() + " " + d["model"].fillna("").str.strip()).str.strip()
    names = names.where(names.str.len() > 0, "car")
    uniq = sorted(set(names))
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    tok = open_clip.get_tokenizer("ViT-B-32")
    with torch.no_grad():
        te = torch.cat([model.encode_text(tok([f"a photo of a {n}" for n in uniq[i:i + 512]])).float()
                        for i in range(0, len(uniq), 512)])
    te = torch.nn.functional.normalize(te, dim=-1).numpy()
    t_of = dict(zip(uniq, te))
    seg = np.stack([(d["segment"] == s).to_numpy(np.float32) for s in SEG], 1)
    price = np.log(d["vlm_price"].to_numpy(float))
    ok = np.isfinite(price)
    ad_feat = np.concatenate([np.stack([t_of[n] for n in names]), seg, np.nan_to_num(price, nan=0.0)[:, None],
                              ok[:, None].astype(np.float32)], 1).astype(np.float32)
    pos = pd.Series(np.arange(len(d)), index=d.index)
    per_img = ad_feat[pos.loc[idx["adv_id"]].to_numpy()]
    np.save(os.path.join(EMB, "clip_b32_vlm.npy"), np.concatenate([img, per_img], 1).astype(np.float16))
    np.save(os.path.join(EMB, "vlm_only.npy"), per_img.astype(np.float16))
    for n in ("clip_b32_vlm", "vlm_only"):
        shutil.copy(os.path.join(EMB, "clip_b32_index.parquet"), os.path.join(EMB, f"{n}_index.parquet"))
    print(f"{len(d)} ads, {len(uniq)} distinct recognised names, price parsed {ok.mean():.1%}, "
          f"segments {d['segment'].value_counts().to_dict()}")
    print("clip_b32_vlm", (len(idx), img.shape[1] + per_img.shape[1]), "vlm_only", per_img.shape)


if __name__ == "__main__":
    main()
