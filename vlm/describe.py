"""VLM as a visual car recogniser: for every ad (first front photo), Qwen3-VL-8B-Instruct reads the photo ONLY and returns
make | model | market segment | rough price in GBP. These become extra inputs of a deep model (scripts/run_vlm_fusion.py).

    $VLM_PY vlm/describe.py [--batch 96] [--limit N]

Zero-shot: the VLM never sees our prices, the specs or the maker/genmodel columns. Output: data/vlm/describe.parquet with
adv_id, answer (raw), make, model, segment, vlm_price (GBP, NaN if unparsable). Resumable (skips ads already done).
"""
import argparse
import os
import re
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = "Qwen/Qwen3-VL-8B-Instruct"
OUT = os.path.join(ROOT, "data", "vlm", "describe.parquet")
PROMPT = ("Identify this car from the photo. Reply on one line in exactly this format:\n"
          "make | model | segment | price\n"
          "where segment is one of budget, mainstream, premium, luxury, sports, and price is your estimate of its typical "
          "used advert price in the UK in British pounds (a single number).")
SEGMENTS = ["budget", "mainstream", "premium", "luxury", "sports"]


def parse(ans):
    parts = [p.strip() for p in ans.strip().splitlines()[0].split("|")] if ans.strip() else []
    make = parts[0] if len(parts) > 0 else ""
    model = parts[1] if len(parts) > 1 else ""
    seg = parts[2].lower() if len(parts) > 2 else ""
    seg = next((s for s in SEGMENTS if s in seg), "unknown")
    price = np.nan
    if len(parts) > 3:
        m = re.search(r"(\d+(?:\.\d+)?)\s*(k)?", parts[3].replace(",", "").replace("£", "").lower())
        if m:
            price = float(m.group(1)) * (1000 if m.group(2) else 1)
            price = price if price >= 100 else np.nan
    return make, model, seg, price


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    im = pd.read_parquet(os.path.join(ROOT, "data", "images.parquet")).sort_values(["adv_id", "image_idx"])
    first = im.groupby("adv_id")["image_path"].first()
    ads = pd.read_parquet(os.path.join(ROOT, "data", "ads_clean.parquet"))["adv_id"].tolist()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = pd.read_parquet(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["adv_id", "answer"])
    seen = set(done["adv_id"])
    todo = [x for x in ads if x not in seen][: a.limit]
    print(f"{len(ads)} ads, {len(done)} done, {len(todo)} to do", flush=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda",
                                                            attn_implementation="sdpa").eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    proc.tokenizer.padding_side = "left"
    rows, t0 = [], time.time()
    for i in range(0, len(todo), a.batch):
        chunk = todo[i:i + a.batch]
        msgs = []
        for adv in chunk:
            img = Image.open(os.path.join(ROOT, first[adv])).convert("RGB")
            img.thumbnail((384, 384))
            msgs.append([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": PROMPT}]}])
        inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                          return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=24, do_sample=False)
        ans = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        rows += list(zip(chunk, ans))
        if (i // a.batch) % 10 == 0 or i + a.batch >= len(todo):
            new = pd.DataFrame(rows, columns=["adv_id", "answer"])
            allr = pd.concat([done[["adv_id", "answer"]], new], ignore_index=True)
            p = allr["answer"].map(parse)
            allr["make"], allr["model"], allr["segment"], allr["vlm_price"] = zip(*p) if len(p) else ([], [], [], [])
            allr.to_parquet(OUT)
            rate = len(rows) / (time.time() - t0)
            print(f"  {len(done) + len(rows)}/{len(ads)}  {rate:.1f} ads/s  e.g. {ans[-1]!r}", flush=True)


if __name__ == "__main__":
    main()
