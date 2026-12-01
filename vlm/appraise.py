"""Zero-shot VLM appraiser: a general-purpose vision-language model (Qwen3-VL-8B-Instruct) prices the car from its photo,
with or without the tabular specs given as text. No training, no fine-tuning, no examples (zero-shot).

    $VLM_PY vlm/appraise.py [--split by_ad by_model] [--mode photo photo_specs] [--n 1500]

Runs in a SEPARATE environment (see vlm/README.md), not the project's uv.lock. Evaluated on a fixed random subset of n
test ads per split (seed 42; the same subset for every mode). The specs text never contains the maker or the model name:
the VLM has to recognise the car from the photo, as our models do. Output: results/vlm/<mode>_<split>.csv with
adv_id, y_true (log price), y_pred (log price, NaN if the answer could not be parsed), answer (raw text).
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
SPLIT_COLS = {"by_ad": "split_by_ad", "by_model": "split_by_model"}
PROMPT_PHOTO = ("This photo is from a used-car advert in the United Kingdom (adverts from 2010 to 2021). "
                "Estimate the advertised price of this car in British pounds. Reply with a single number only.")
PROMPT_SPECS = ("This photo is from a used-car advert in the United Kingdom. The advert says: {specs}. "
                "Estimate the advertised price of this car in British pounds. Reply with a single number only.")


def specs_text(r):
    parts = [f"first registered {int(r.reg_year)}", f"advert year {int(r.adv_year)}"]
    if pd.notna(r.runned_miles):
        parts.append(f"{int(r.runned_miles):,} miles")
    for col, fmt in [("engin_size", "{:.1f} L engine"), ("engine_power", "{:.0f} bhp")]:
        if pd.notna(getattr(r, col)):
            parts.append(fmt.format(getattr(r, col)))
    for col in ["fuel_type", "gearbox", "bodytype"]:
        if isinstance(getattr(r, col), str):
            parts.append(getattr(r, col).lower())
    for col, word in [("door_num", "doors"), ("seat_num", "seats")]:
        if pd.notna(getattr(r, col)):
            parts.append(f"{int(getattr(r, col))} {word}")
    return ", ".join(parts)


def parse_price(text):
    t = text.replace(",", "").replace("£", " ").lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(k|thousand)?", t)
    if not m:
        return np.nan
    v = float(m.group(1)) * (1000 if m.group(2) else 1)
    return np.log(v) if v >= 100 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SPLIT_COLS), nargs="+", default=list(SPLIT_COLS))
    ap.add_argument("--mode", choices=["photo", "photo_specs"], nargs="+", default=["photo", "photo_specs"])
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    ads = pd.read_parquet(os.path.join(ROOT, "data", "ads_clean.parquet"))
    sp = pd.read_parquet(os.path.join(ROOT, "data", "splits.parquet"))
    im = pd.read_parquet(os.path.join(ROOT, "data", "images.parquet")).sort_values(["adv_id", "image_idx"])
    first = im.groupby("adv_id")["image_path"].first()
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda",
                                                            attn_implementation="sdpa").eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    proc.tokenizer.padding_side = "left"
    for split in a.split:
        test = ads.merge(sp[["adv_id", SPLIT_COLS[split]]], on="adv_id")
        test = test[test[SPLIT_COLS[split]] == "test"].sample(a.n, random_state=42).reset_index(drop=True)
        for mode in a.mode:
            run(model, proc, test.copy(), first, split, mode, a.batch)


def run(model, proc, test, first, split, mode, batch):
    answers, t0 = [], time.time()
    for i in range(0, len(test), batch):
        chunk = test.iloc[i:i + batch]
        msgs = []
        for r in chunk.itertuples():
            img = Image.open(os.path.join(ROOT, first[r.adv_id])).convert("RGB")
            img.thumbnail((448, 448))
            text = PROMPT_PHOTO if mode == "photo" else PROMPT_SPECS.format(specs=specs_text(r))
            msgs.append([{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": text}]}])
        inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, return_dict=True,
                                          return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        answers += proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {mode} {split} {min(i + batch, len(test))}/{len(test)} ({time.time() - t0:.0f}s) e.g. {answers[-1]!r}", flush=True)
    test["answer"] = [s.strip() for s in answers]
    test["y_pred"] = [parse_price(s) for s in test["answer"]]
    os.makedirs(os.path.join(ROOT, "results", "vlm"), exist_ok=True)
    out = os.path.join(ROOT, "results", "vlm", f"{mode}_{split}.csv")
    test.rename(columns={"log_price": "y_true"})[["adv_id", "y_true", "y_pred", "answer"]].to_csv(out, index=False)
    ok = test["y_pred"].notna()
    ape = 100 * np.abs(np.exp(test.loc[ok, "y_pred"] - test.loc[ok, "log_price"]) - 1)
    print(f"{mode} {split}: parsed {ok.mean():.1%}; MAPE {ape.mean():.1f}% (parsed answers); "
          f"MAE log {np.abs(test.loc[ok, 'y_pred'] - test.loc[ok, 'log_price']).mean():.4f} -> {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
